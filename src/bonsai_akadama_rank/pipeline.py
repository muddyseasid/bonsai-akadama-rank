"""End-to-end orchestration pipeline unifying all seven bonsai ranking subpackages."""

from __future__ import annotations

import hashlib
import json
import threading
from pathlib import Path
from typing import Any, Mapping, Sequence

from .aeration_ph_norm import AerationPhNormService, NormConfig
from .bonsai_ckpt_db import BonsaiCkptDbService
from .pot_shard_merge import PotShardMergeService, RankingWeights
from .root_rank_accum import CosineScheduleConfig, RootRankAccumService
from .rot_risk_gate import RotRiskConfig, RotRiskGateService
from .soil_parity_suite import SoilParitySuiteService
from .soil_release_control.contracts import AllDustBatchRejected
from .substrate_cand_slice import SpeciesQuerySpec, SubstrateMixCandidate, SubstrateSliceService

DEFAULT_SPECIES_LOGITS: dict[str, float] = {
    "black_pine": 4.2, "japanese_maple": 3.5, "shimpaku_juniper": 3.8,
    "satsuki_azalea": 3.1, "trident_maple": 3.3,
}


def load_defaults(config_path: str | Path | None = None) -> dict[str, Any]:
    """Load default thresholds from config/defaults.json when present."""
    candidate = Path(config_path) if config_path is not None else Path(__file__).resolve().parents[2] / "config" / "defaults.json"
    return json.loads(candidate.read_text(encoding="utf-8")) if candidate.is_file() else {}


class BonsaiRankPipeline:
    """Coordinates intake, risk gating, standardization, Top-K ranking, and WAL ledger."""

    def __init__(
        self,
        db_path: str | Path = ":memory:",
        mirror_path: str | Path | None = None,
        config_path: str | Path | None = None,
    ) -> None:
        cfg = load_defaults(config_path)
        slice_cfg, norm_cfg = cfg.get("slice", {}), cfg.get("normalization", {})
        rank_cfg, grad_cfg, rot_cfg = cfg.get("ranking", {}), cfg.get("gradient", {}), cfg.get("rot_risk", {})
        release_cfg = cfg.get("release", {})
        prec = int(rank_cfg.get("decimal_precision", 30))
        self._genesis_weights = RankingWeights.from_dict(rank_cfg.get("initial_weights"))
        self._release_cfg = release_cfg
        self._reject_all_dust = bool(release_cfg.get("reject_all_dust_batches", True))

        self._lock = threading.RLock()
        self._db = BonsaiCkptDbService(db_path=db_path, mirror_path=mirror_path, initial_weights=rank_cfg.get("initial_weights"))
        snap = self._db.snapshot()
        cur_rev = snap.current_revision

        self._slicer = SubstrateSliceService(int(slice_cfg.get("default_shard_count", 4)))
        self._norm = AerationPhNormService(
            NormConfig(float(norm_cfg.get("winsor_lower_quantile", 0.05)), float(norm_cfg.get("winsor_upper_quantile", 0.95)), str(norm_cfg.get("zero_variance_eps", "1e-12")), prec),
            initial_revision=cur_rev,
        )
        self._merger = PotShardMergeService(decimal_precision=prec, initial_revision=cur_rev)
        self._merger.reset_for_revision(cur_rev, self._db.retracted_key_set())
        self._accum = RootRankAccumService(
            initial_weights=RankingWeights.from_dict(snap.active_weights),
            config=CosineScheduleConfig(float(grad_cfg.get("base_lr", 0.06)), float(grad_cfg.get("min_lr", 0.005)), int(grad_cfg.get("cycle_steps", 16)), float(grad_cfg.get("max_grad_norm", 1.5)), float(grad_cfg.get("l2_reg", 0.001)), prec),
            initial_revision=cur_rev,
            initial_step=snap.active_step_index,
        )
        # Restore per-species preference books from the WAL so a restarted recovery
        # resumes with exactly the weights each species' standalone batch produced.
        for species, state in self._db.latest_species_weight_states().items():
            self._accum.ensure_session(
                species,
                RankingWeights.from_dict(state["weights"]),
                int(state["step_index"]),
            )
        self._gate = RotRiskGateService(
            RotRiskConfig(float(rot_cfg.get("max_compaction_drift", 0.35)), float(rot_cfg.get("min_air_porosity_pct", 14.0)), float(rot_cfg.get("quarantine_fines_ratio", 0.45)), float(rot_cfg.get("softmax_temperature", 1.0)), float(rot_cfg.get("quarantine_z_limit", 3.5))),
            initial_revision=cur_rev,
        )
        self._parity = SoilParitySuiteService()

    @property
    def db(self) -> BonsaiCkptDbService:
        """Expose the WAL ledger for release/evidence orchestration."""
        return self._db

    @property
    def release_config(self) -> dict[str, Any]:
        """Return the loaded release-policy configuration section."""
        return dict(self._release_cfg)

    @property
    def parity_suite(self) -> SoilParitySuiteService:
        return self._parity

    def health(self) -> dict[str, Any]:
        with self._lock:
            rev, epoch = self._db.get_head()
            return {
                "status": "ok",
                "service": "bonsai_akadama_rank",
                "current_revision": rev,
                "current_epoch": epoch,
                "active_fold_items": self._merger.active_item_count,
                "staged_gradient_items": self._accum.total_staged_count,
                "species_weight_sessions": list(self._accum.session_keys()),
                "published_boards": len(self._db.list_published_boards()),
            }

    @staticmethod
    def _compose_payload_digest(batch_digest: str, query: SpeciesQuerySpec, logits: Mapping[str, float]) -> str:
        blob = {"batch_digest": batch_digest, "query": query.to_dict(), "logits": {k: float(logits[k]) for k in sorted(logits.keys())}}
        return hashlib.sha256(json.dumps(blob, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()

    @staticmethod
    def _all_dust_batch_count(query: SpeciesQuerySpec, sliced: Any) -> int | None:
        """Detect a batch where every record of the queried species failed the dust limit.

        Returns the number of dust-rejected records when the batch is dust-only,
        otherwise ``None``.  Cross-species ``species_mismatch`` rejections are not
        counted as part of the queried species' batch.
        """
        species = query.species_group
        species_rejected = [
            r for r in sliced.rejected
            if species == "*" or r.canonical_key[0] == species
        ]
        dust_rejected = [r for r in species_rejected if r.reason == "excess_crushed_fines"]
        if not sliced.valid_records and dust_rejected and len(dust_rejected) == len(species_rejected):
            return len(dust_rejected)
        return None

    def recommend_batch(
        self,
        batch_key: str,
        candidates: Sequence[SubstrateMixCandidate],
        query: SpeciesQuerySpec,
        species_logits: Mapping[str, float] | None = None,
        expected_revision: int | None = None,
        expected_epoch: int | None = None,
    ) -> dict[str, Any]:
        """Ingest, gate, standardize, rank, update species weights, and commit WAL receipt."""
        if not batch_key or not batch_key.strip():
            raise ValueError("batch_key must be non-empty")
        with self._lock:
            cur_rev, cur_epoch = self._db.get_head()
            exp_rev = cur_rev if expected_revision is None else int(expected_revision)
            exp_epoch = cur_epoch if expected_epoch is None else int(expected_epoch)
            logits = dict(DEFAULT_SPECIES_LOGITS if species_logits is None else species_logits)
            if query.species_group not in logits and query.species_group != "*":
                logits[query.species_group] = 3.5

            sliced = self._slicer.slice_candidates(candidates, query)

            # Hard publication guard: an all-dust batch must not mutate the ledger head,
            # fold, or weight book, and therefore cannot replace a published board.
            dust_count = self._all_dust_batch_count(query, sliced)
            if self._reject_all_dust and dust_count is not None:
                raise AllDustBatchRejected(query.species_group, query.max_fines_pct, dust_count)

            payload_digest = self._compose_payload_digest(sliced.batch_digest, query, logits)

            # Each concrete species owns an isolated preference-weight/step session so
            # interleaved or concurrent recovery of several species is equivalent to
            # evaluating each species' complete batch alone.  "*" keeps the legacy root.
            session_key = query.species_group if query.species_group != "*" else None
            if session_key is not None:
                self._accum.ensure_session(session_key, self._genesis_weights, 0)
            prev_weights, prev_step = self._accum.session_weights(session_key), self._accum.session_step_index(session_key)

            verdict = self._gate.evaluate_batch(sliced.valid_records, logits, revision=cur_rev)
            norm_report = self._norm.normalize_species_batch(query.species_group, verdict.admitted_candidates, revision=cur_rev)
            scored = self._merger.score_vectors(norm_report.vectors, prev_weights, verdict.species_weights, revision=cur_rev)
            retracted = self._db.retracted_key_set()
            eligible = tuple(it for it in scored if it.canonical_key not in retracted)
            self._merger.fold_items(eligible, revision=cur_rev, retracted_keys=retracted)
            ranking = self._merger.rank_top_k(query.species_group, query.top_k, revision=cur_rev)

            self._accum.stage_micro_batch(eligible, revision=cur_rev, session_key=session_key)
            update = self._accum.commit_accumulated_step(revision=cur_rev, session_key=session_key)
            result_payload: dict[str, Any] = {
                "batch_key": batch_key,
                "species_group": query.species_group,
                "weight_scope": "species" if session_key is not None else "root",
                "ranking": ranking.to_dict(),
                "rot_gate": verdict.to_dict(),
                "weight_update": update.to_dict(),
                "slice_summary": {
                    "valid_count": len(sliced.valid_records),
                    "masked_padding_count": sliced.masked_padding_count,
                    "future_cutoff_count": sliced.future_cutoff_count,
                    "non_finite_count": sliced.non_finite_count,
                    "fines_or_sieve_count": sliced.fines_or_sieve_count,
                    "batch_digest": sliced.batch_digest,
                },
            }
            try:
                outcome = self._db.commit_revision(
                    batch_key, payload_digest, query.species_group, len(sliced.valid_records),
                    update.weights_after.to_dict(), update.step_index, ranking.ranking_digest,
                    result_payload, exp_rev, exp_epoch,
                )
            except Exception:
                self._accum.restore_session(session_key or "__root__", cur_rev, prev_weights, prev_step)
                raise

            if outcome.idempotent_replay:
                self._accum.restore_session(session_key or "__root__", cur_rev, prev_weights, prev_step)
                replayed = json.loads(outcome.receipt.result_json)
                replayed.update({"revision_id": outcome.revision_id, "epoch": outcome.epoch, "idempotent_replay": True})
                return replayed

            for svc in (self._norm, self._merger, self._accum, self._gate):
                svc.advance_revision(outcome.revision_id)
            result_payload.update({"revision_id": outcome.revision_id, "epoch": outcome.epoch, "idempotent_replay": False})
            return result_payload

    def retract_mix(self, species_group: str, mix_sku: str, lot_seq: int, reason: str = "kiln_lot_recalled", top_k: int = 5) -> dict[str, Any]:
        with self._lock:
            cur_rev, cur_epoch = self._db.get_head()
            record = self._db.record_retraction(species_group, mix_sku, lot_seq, reason)
            fold_snap = self._merger.retract_mix(record.canonical_key(), revision=cur_rev)
            self._accum.remove_staged_key(record.canonical_key(), session_key=species_group)
            updated = self._merger.rank_top_k(species_group, top_k, revision=cur_rev)
            return {
                "retraction": record.to_dict(), "revision_id": cur_rev, "epoch": cur_epoch,
                "active_fold_count": fold_snap.active_count, "updated_ranking": updated.to_dict(),
            }

    def rollback_version(self, target_revision: int) -> dict[str, Any]:
        """Roll back ledger to target_revision and atomically fence four downstream modules."""
        with self._lock:
            restored, new_epoch = self._db.rollback_to_revision(int(target_revision))
            restored_w = RankingWeights.from_dict(json.loads(restored.weights_json))
            self._norm.reset_for_revision(restored.revision_id)
            self._merger.reset_for_revision(restored.revision_id, self._db.retracted_key_set())
            self._accum.rollback_to_revision(restored.revision_id, restored_w, restored.step_index)
            # Rewind every species weight book to its last state at/before the target.
            self._accum.reset_named_sessions(restored.revision_id, self._genesis_weights)
            for species, state in self._db.species_weight_states_at(restored.revision_id).items():
                self._accum.ensure_session(species, RankingWeights.from_dict(state["weights"]), int(state["step_index"]))
                self._accum.restore_session(
                    species, restored.revision_id,
                    RankingWeights.from_dict(state["weights"]), int(state["step_index"]),
                )
            self._gate.fence_and_reset(restored.revision_id)
            return {
                "rolled_back_to": restored.revision_id,
                "new_epoch": new_epoch,
                "restored_step_index": restored.step_index,
                "restored_weights": restored_w.to_dict(),
                "species_weights": {
                    species: self._accum.session_weights(species).to_dict()
                    for species in self._accum.session_keys()
                },
                "fenced_modules": ["aeration_ph_norm", "pot_shard_merge", "root_rank_accum", "rot_risk_gate"],
            }

    def ledger_snapshot(self) -> dict[str, Any]:
        with self._lock:
            data = self._db.snapshot().to_dict()
            data["species_weights"] = {
                key: self._accum.session_weights(key).to_dict() for key in self._accum.session_keys()
            }
            data["species_step_index"] = {
                key: self._accum.session_step_index(key) for key in self._accum.session_keys()
            }
            data["published_boards"] = [b for b in self._db.list_published_boards()]
            return data

    def run_parity_audit(
        self,
        candidates: Sequence[SubstrateMixCandidate] | None = None,
        query: SpeciesQuerySpec | None = None,
        species_logits: Mapping[str, float] | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            weights = self._accum.weights
        return self._parity.run_six_mode_parity(candidates, query, species_logits, weights).to_dict()

    def run_recovery(self, manifest: Mapping[str, Any], verify_parity: bool = True) -> dict[str, Any]:
        """Run the concurrent resume/recovery + species release orchestration through this pipeline."""
        from .soil_release_control import (
            RecoveryCoordinator,
            ReleasePolicyConfig,
            ReleasePolicyService,
        )

        policy = ReleasePolicyService(ReleasePolicyConfig.from_config(self._release_cfg))
        coordinator = RecoveryCoordinator(self, policy=policy)
        return coordinator.run_recovery(manifest, verify_parity=verify_parity).to_dict()

    def plan_release(self, species_states: Sequence[Mapping[str, Any]], run_id: str = "plan") -> dict[str, Any]:
        """Evaluate the publish-vs-wait policy for raw species readiness states without mutating ledger."""
        from dataclasses import fields

        from .soil_release_control import (
            RecoveryCoordinator,
            ReleasePolicyConfig,
            ReleasePolicyService,
            SpeciesReleaseInput,
        )

        allowed = {f.name for f in fields(SpeciesReleaseInput)}
        states = [
            state if isinstance(state, SpeciesReleaseInput)
            else SpeciesReleaseInput(**{k: v for k, v in dict(state).items() if k in allowed})
            for state in species_states
        ]
        policy = ReleasePolicyService(ReleasePolicyConfig.from_config(self._release_cfg))
        coordinator = RecoveryCoordinator(self, policy=policy)
        decisions, publish_order = coordinator.plan_states(states, run_id=run_id)
        return {
            "run_id": run_id,
            "policy_config": policy.config.to_dict(),
            "decisions": [d.to_dict() for d in decisions],
            "publish_order": [dict(item) for item in publish_order],
        }

    def release_evidence(self) -> dict[str, Any]:
        """Return persisted published boards, release decisions, and per-species weights."""
        with self._lock:
            return self._db.release_evidence_snapshot()

    def close(self) -> None:
        with self._lock:
            self._db.close()
