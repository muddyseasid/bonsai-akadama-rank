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
        prec = int(rank_cfg.get("decimal_precision", 30))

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
        self._gate = RotRiskGateService(
            RotRiskConfig(float(rot_cfg.get("max_compaction_drift", 0.35)), float(rot_cfg.get("min_air_porosity_pct", 14.0)), float(rot_cfg.get("quarantine_fines_ratio", 0.45)), float(rot_cfg.get("softmax_temperature", 1.0)), float(rot_cfg.get("quarantine_z_limit", 3.5))),
            initial_revision=cur_rev,
        )
        self._parity = SoilParitySuiteService()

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
                "staged_gradient_items": self._accum.staged_count,
            }

    @staticmethod
    def _compose_payload_digest(batch_digest: str, query: SpeciesQuerySpec, logits: Mapping[str, float]) -> str:
        blob = {"batch_digest": batch_digest, "query": query.to_dict(), "logits": {k: float(logits[k]) for k in sorted(logits.keys())}}
        return hashlib.sha256(json.dumps(blob, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()

    def recommend_batch(
        self,
        batch_key: str,
        candidates: Sequence[SubstrateMixCandidate],
        query: SpeciesQuerySpec,
        species_logits: Mapping[str, float] | None = None,
        expected_revision: int | None = None,
        expected_epoch: int | None = None,
    ) -> dict[str, Any]:
        """Ingest, gate, standardize, rank, update weights, and commit WAL receipt."""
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
            payload_digest = self._compose_payload_digest(sliced.batch_digest, query, logits)
            prev_weights, prev_step = self._accum.weights, self._accum.step_index

            verdict = self._gate.evaluate_batch(sliced.valid_records, logits, revision=cur_rev)
            norm_report = self._norm.normalize_species_batch(query.species_group, verdict.admitted_candidates, revision=cur_rev)
            scored = self._merger.score_vectors(norm_report.vectors, prev_weights, verdict.species_weights, revision=cur_rev)
            retracted = self._db.retracted_key_set()
            eligible = tuple(it for it in scored if it.canonical_key not in retracted)
            self._merger.fold_items(eligible, revision=cur_rev, retracted_keys=retracted)
            ranking = self._merger.rank_top_k(query.species_group, query.top_k, revision=cur_rev)

            self._accum.stage_micro_batch(eligible, revision=cur_rev)
            update = self._accum.commit_accumulated_step(revision=cur_rev)
            result_payload: dict[str, Any] = {
                "batch_key": batch_key,
                "species_group": query.species_group,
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
                self._accum.rollback_to_revision(cur_rev, prev_weights, prev_step)
                raise

            if outcome.idempotent_replay:
                self._accum.rollback_to_revision(cur_rev, prev_weights, prev_step)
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
            self._accum.remove_staged_key(record.canonical_key())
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
            self._gate.fence_and_reset(restored.revision_id)
            return {
                "rolled_back_to": restored.revision_id,
                "new_epoch": new_epoch,
                "restored_step_index": restored.step_index,
                "restored_weights": restored_w.to_dict(),
                "fenced_modules": ["aeration_ph_norm", "pot_shard_merge", "root_rank_accum", "rot_risk_gate"],
            }

    def ledger_snapshot(self) -> dict[str, Any]:
        with self._lock:
            return self._db.snapshot().to_dict()

    def run_parity_audit(
        self,
        candidates: Sequence[SubstrateMixCandidate] | None = None,
        query: SpeciesQuerySpec | None = None,
        species_logits: Mapping[str, float] | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            weights = self._accum.weights
        return self._parity.run_six_mode_parity(candidates, query, species_logits, weights).to_dict()

    def close(self) -> None:
        with self._lock:
            self._db.close()
