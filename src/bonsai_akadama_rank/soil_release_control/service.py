"""Recovery coordinator and species-first release orchestration.

The coordinator is the answer to the interrupted-evaluation incident:

* transport chunks (any size, any order, possibly carrying the wrong species'
  coarse material) are intake-processed concurrently with the existing
  ``SubstrateSliceService`` and durable chunk checkpoints;
* records are routed strictly by their own ``species_group`` so pine coarse
  granules can never enter the azalea board; cross-declaration contamination
  is recorded as evidence;
* each species' complete canonical set is then evaluated **through the existing
  soil-mix interface** ``BonsaiRankPipeline.recommend_batch`` (the same call the
  HTTP ``POST /api/v1/soil/recommend`` dispatches), using a deterministic
  ``recovery:<run_id>:<species>`` batch key so crash/resume replays are
  idempotent;
* the result is cross-checked against the six-mode parity reference and only
  then handed to the :class:`ReleasePolicyService`;
* all-dust-only species never reach a commit and never replace a current board;
* every decision and board version is persisted in the WAL ledger and, when an
  evidence path is configured, appended as a JSONL audit trail.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import time
import tracemalloc
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING, Any, Mapping, Sequence

from bonsai_akadama_rank.pot_shard_merge import RankingWeights
from bonsai_akadama_rank.soil_parity_suite import SoilParitySuiteService
from bonsai_akadama_rank.substrate_cand_slice import (
    SpeciesQuerySpec,
    SubstrateMixCandidate,
    SubstrateSliceService,
)

from .contracts import (
    ACTION_PUBLISH_PROVISIONAL,
    ACTION_RETAIN_PUBLISHED,
    CHUNK_PROCESSED,
    PUBLISH_ACTIONS,
    RUN_COMPLETED,
    RUN_PARTIAL,
    RUN_RESUMED,
    ChunkIntakeResult,
    ContaminationEvent,
    PerfGuardReport,
    RecoveryChunkInput,
    RecoveryManifestError,
    RecoveryReport,
    SpeciesReleaseDecision,
    SpeciesReleaseInput,
    SpeciesRecoveryResult,
    candidate_chunk_digest,
    query_from_dict,
)
from .policy import ReleasePolicyService

if TYPE_CHECKING:
    from bonsai_akadama_rank.pipeline import BonsaiRankPipeline

DEFAULT_QUERY_CUTOFF_DAY = 120


class RecoveryCoordinator:
    """Concurrent chunk intake plus species-isolated, parity-verified release."""

    def __init__(
        self,
        pipeline: "BonsaiRankPipeline",
        policy: ReleasePolicyService | None = None,
        max_workers: int = 4,
        evidence_path: str | Path | None = None,
        report_path: str | Path | None = None,
    ) -> None:
        self._pipeline = pipeline
        self._db = pipeline.db
        self._slicer = SubstrateSliceService(default_shard_count=4)
        self._parity = SoilParitySuiteService()
        self._policy = policy or ReleasePolicyService()
        self._max_workers = max(1, int(max_workers))
        self._evidence_path = Path(evidence_path) if evidence_path is not None else None
        self._report_path = Path(report_path) if report_path is not None else None

    @property
    def policy(self) -> ReleasePolicyService:
        return self._policy

    # ------------------------------------------------------------------ manifest
    def _parse_manifest(self, manifest: Mapping[str, Any]) -> dict[str, Any]:
        if not isinstance(manifest, Mapping):
            raise RecoveryManifestError("manifest must be a JSON object")
        raw = dict(manifest)
        chunks_raw = raw.get("chunks")
        if not isinstance(chunks_raw, list) or not chunks_raw:
            raise RecoveryManifestError("manifest.chunks must be a non-empty list")
        chunks = tuple(RecoveryChunkInput.from_dict(item) for item in chunks_raw)

        queries: dict[str, SpeciesQuerySpec] = {}
        queries_raw = raw.get("queries") or {}
        if not isinstance(queries_raw, Mapping):
            raise RecoveryManifestError("manifest.queries must be an object keyed by species_group")
        for species, qraw in queries_raw.items():
            queries[str(species)] = query_from_dict(qraw, str(species))
        if raw.get("query") is not None:
            q = query_from_dict(raw["query"], "default")
            queries.setdefault(q.species_group, q)

        logits_raw = raw.get("species_logits")
        if logits_raw is None:
            from bonsai_akadama_rank.pipeline import DEFAULT_SPECIES_LOGITS

            logits = dict(DEFAULT_SPECIES_LOGITS)
        elif isinstance(logits_raw, Mapping):
            logits = {str(k): float(v) for k, v in logits_raw.items()}
        else:
            raise RecoveryManifestError("manifest.species_logits must be an object")

        release_inputs = raw.get("release_inputs") or {}
        if not isinstance(release_inputs, Mapping):
            raise RecoveryManifestError("manifest.release_inputs must be an object")

        chunk_blob = json.dumps(
            [c.to_dict() for c in chunks], sort_keys=True, separators=(",", ":"), ensure_ascii=False
        )
        run_id = str(raw.get("run_id") or f"recovery-{hashlib.sha256(chunk_blob.encode('utf-8')).hexdigest()[:12]}")
        return {
            "run_id": run_id,
            "chunks": chunks,
            "queries": queries,
            "logits": logits,
            "release_inputs": {str(k): dict(v) for k, v in release_inputs.items() if isinstance(v, Mapping)},
            "publish": bool(raw.get("publish", True)),
            "workers": max(1, int(raw.get("workers") or self._max_workers)),
            "evidence_path": raw.get("evidence_path") or (str(self._evidence_path) if self._evidence_path else None),
            "report_path": raw.get("report_path") or (str(self._report_path) if self._report_path else None),
        }

    def _effective_logits(self, logits: dict[str, float], species: str) -> dict[str, float]:
        """Mirror Pipeline.recommend_batch's implicit logit default for a queried species."""
        effective = dict(logits)
        if species != "*" and species not in effective:
            effective[species] = 3.5
        return effective

    # ------------------------------------------------------------- phase A: intake
    def _intake_chunk(
        self,
        chunk: RecoveryChunkInput,
        queries: Mapping[str, SpeciesQuerySpec],
        checkpoints: Mapping[str, Mapping[str, Any]],
    ) -> tuple[ChunkIntakeResult, dict[str, list[SubstrateMixCandidate]]]:
        candidates = chunk.candidates
        digest = candidate_chunk_digest(candidates)
        checkpoint = checkpoints.get(chunk.chunk_id)
        resumed = bool(
            checkpoint
            and checkpoint.get("chunk_digest") == digest
            and checkpoint.get("status") == CHUNK_PROCESSED
        )

        by_species: dict[str, list[SubstrateMixCandidate]] = {}
        for cand in candidates:
            by_species.setdefault(cand.species_group, []).append(cand)

        contamination: list[ContaminationEvent] = []
        if chunk.declared_species is not None:
            intruders: dict[str, list[SubstrateMixCandidate]] = {}
            for cand in candidates:
                if cand.species_group != chunk.declared_species:
                    intruders.setdefault(cand.species_group, []).append(cand)
            for actual_species in sorted(intruders):
                items = intruders[actual_species]
                keys = tuple(sorted({c.canonical_key() for c in items}))
                contamination.append(
                    ContaminationEvent(
                        chunk_id=chunk.chunk_id,
                        declared_species=chunk.declared_species,
                        actual_species=actual_species,
                        count=len(keys),
                        canonical_keys=keys,
                    )
                )

        valid_total = 0
        species_groups: list[str] = []
        for species in sorted(by_species):
            query = queries.get(species) or SpeciesQuerySpec(
                species_group=species, cutoff_repot_day=DEFAULT_QUERY_CUTOFF_DAY, top_k=5
            )
            sliced = self._slicer.slice_candidates(by_species[species], query)
            valid_total += len(sliced.valid_records)
            species_groups.append(species)

        result = ChunkIntakeResult(
            chunk_id=chunk.chunk_id,
            chunk_digest=digest,
            declared_species=chunk.declared_species,
            candidate_count=len(candidates),
            valid_count=valid_total,
            resumed_from_checkpoint=resumed,
            species_groups=tuple(species_groups),
            contamination=tuple(contamination),
        )
        return result, by_species

    # ------------------------------------------------------------- phase B: rank
    def _classify_dust_only(
        self,
        species: str,
        raw_records: Sequence[SubstrateMixCandidate],
        sliced: Any,
    ) -> tuple[bool, int]:
        raw_keys = {c.canonical_key() for c in raw_records if c.species_group == species}
        dust_keys = {
            r.canonical_key
            for r in sliced.rejected
            if r.reason == "excess_crushed_fines" and r.canonical_key[0] == species
        }
        dust_count = sum(1 for r in sliced.rejected if r.reason == "excess_crushed_fines" and r.canonical_key[0] == species)
        all_dust = bool(raw_keys) and not sliced.valid_records and dust_keys == raw_keys
        return all_dust, dust_count

    def _evaluate_species(
        self,
        run_id: str,
        species: str,
        raw_records: Sequence[SubstrateMixCandidate],
        query: SpeciesQuerySpec,
        logits: Mapping[str, float],
        contamination_count: int,
        verify_parity: bool,
    ) -> SpeciesRecoveryResult:
        if not raw_records:
            # A species with no recovered records must never manufacture an empty
            # ledger revision; the policy layer turns this into hold/retain evidence.
            return SpeciesRecoveryResult(
                species_group=species,
                status="NO_DATA",
                batch_key=None,
                revision_id=None,
                epoch=None,
                run_id=run_id,
                assembled_count=0,
                valid_count=0,
                dust_rejected_count=0,
                all_dust=False,
                contamination_count=contamination_count,
                parity_matched=True,
                parity_all_modes=True,
                parity_diffs={"skipped": "no_records_for_species"},
                ranking_digest=None,
                top_k_skus=(),
                weights_after=None,
                ranking=None,
                weight_update=None,
            )
        sliced = self._slicer.slice_candidates(tuple(raw_records), query) if raw_records else self._slicer.slice_candidates((), query)
        all_dust, dust_count = self._classify_dust_only(species, raw_records, sliced)
        assembled = len({c.canonical_key() for c in raw_records})

        if all_dust:
            return SpeciesRecoveryResult(
                species_group=species,
                status="DUST_HELD",
                batch_key=None,
                revision_id=None,
                epoch=None,
                run_id=run_id,
                assembled_count=assembled,
                valid_count=0,
                dust_rejected_count=dust_count,
                all_dust=True,
                contamination_count=contamination_count,
                parity_matched=True,
                parity_all_modes=True,
                parity_diffs={"skipped": "all_samples_exceed_max_fines"},
                ranking_digest=None,
                top_k_skus=(),
                weights_after=None,
                ranking=None,
                weight_update=None,
            )

        batch_key = f"recovery:{run_id}:{species}"
        effective_logits = self._effective_logits(dict(logits), species)
        try:
            result = self._pipeline.recommend_batch(
                batch_key=batch_key,
                candidates=list(sliced.valid_records),
                query=query,
                species_logits=effective_logits,
            )
        except Exception as exc:  # noqa: BLE001 - one species failure must not abort the run
            return SpeciesRecoveryResult(
                species_group=species,
                status="FAILED",
                batch_key=batch_key,
                revision_id=None,
                epoch=None,
                run_id=run_id,
                assembled_count=assembled,
                valid_count=len(sliced.valid_records),
                dust_rejected_count=dust_count,
                all_dust=False,
                contamination_count=contamination_count,
                parity_matched=False,
                parity_all_modes=False,
                parity_diffs={"error": f"{type(exc).__name__}: {exc}"},
                ranking_digest=None,
                top_k_skus=(),
                weights_after=None,
                ranking=None,
                weight_update=None,
                error=f"{type(exc).__name__}: {exc}",
            )

        ranking = result.get("ranking") or {}
        weight_update = result.get("weight_update") or {}
        weights_after = weight_update.get("weights_after")
        top_skus = tuple(item.get("mix_sku", "") for item in ranking.get("top_k_items", []))

        diffs: dict[str, Any] = {}
        parity_all_modes = True
        if verify_parity:
            audit = self._parity.run_six_mode_parity(
                candidates=list(sliced.valid_records),
                query=query,
                species_logits=effective_logits,
                weights=RankingWeights(),
            )
            parity_all_modes = bool(audit.all_modes_match)
            ref = audit.entries[0]
            actual_weights = weights_after or {}
            comparisons = {
                "ranking_digest": (ranking.get("ranking_digest"), ref.ranking_digest),
                "score_sum_dec": (ranking.get("score_sum_dec"), ref.score_sum_dec),
                "top_k_skus": (list(top_skus), list(ref.top_k_skus)),
                "weights_after": (actual_weights, ref.updated_weights),
            }
            for field, (actual, reference) in comparisons.items():
                if actual != reference:
                    diffs[field] = {"actual": actual, "reference": reference}
            if not parity_all_modes:
                diffs["six_mode_parity"] = {
                    "all_modes_match": False,
                    "entries": [e.to_dict() for e in audit.entries],
                }
        matched = not diffs

        return SpeciesRecoveryResult(
            species_group=species,
            status="EVALUATED",
            batch_key=batch_key,
            revision_id=result.get("revision_id"),
            epoch=result.get("epoch"),
            run_id=run_id,
            assembled_count=assembled,
            valid_count=len(sliced.valid_records),
            dust_rejected_count=dust_count,
            all_dust=False,
            contamination_count=contamination_count,
            parity_matched=matched,
            parity_all_modes=parity_all_modes,
            parity_diffs=diffs,
            ranking_digest=ranking.get("ranking_digest"),
            top_k_skus=top_skus,
            weights_after=weights_after,
            ranking=ranking,
            weight_update=weight_update,
        )

    # ------------------------------------------------------------- phase C: release
    def _build_state(
        self,
        species: str,
        result: SpeciesRecoveryResult,
        query: SpeciesQuerySpec,
        release_input: Mapping[str, Any],
    ) -> SpeciesReleaseInput:
        board = self._db.get_published_board(species)
        optional_ints = {}
        for key in ("expected_lot_count", "arrived_lot_count", "days_to_repot"):
            if key in release_input and release_input[key] is not None:
                optional_ints[key] = int(release_input[key])
        return SpeciesReleaseInput(
            species_group=species,
            valid_count=result.valid_count,
            raw_canonical_count=result.assembled_count,
            dust_rejected_count=result.dust_rejected_count,
            all_dust=result.all_dust,
            contamination_count=result.contamination_count,
            parity_verified=result.parity_matched,
            top_k=query.top_k,
            has_published_board=board is not None,
            published_board_version=board["board_version"] if board else None,
            **optional_ints,
        )

    def _write_evidence_lines(self, path: Path, decisions: Sequence[SpeciesReleaseDecision]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as handle:
            for decision in decisions:
                record = {"record_type": "release_decision", **decision.to_dict()}
                handle.write(json.dumps(record, sort_keys=True, ensure_ascii=False) + "\n")
            handle.flush()
            os.fsync(handle.fileno())

    def run_recovery(self, manifest: Mapping[str, Any], verify_parity: bool = True) -> RecoveryReport:
        """Execute concurrent intake, per-species full-batch evaluation, and release."""
        parsed = self._parse_manifest(manifest)
        run_id = parsed["run_id"]
        chunks: tuple[RecoveryChunkInput, ...] = parsed["chunks"]
        queries: dict[str, SpeciesQuerySpec] = parsed["queries"]
        logits: dict[str, float] = parsed["logits"]
        release_inputs: Mapping[str, Mapping[str, Any]] = parsed["release_inputs"]
        publish = bool(parsed["publish"])
        workers = parsed["workers"]

        checkpoints = self._db.get_chunk_checkpoints(run_id)

        # Phase A: deterministic-order collection of concurrent chunk intake.
        intake_by_id: dict[str, ChunkIntakeResult] = {}
        raw_by_species: dict[str, list[SubstrateMixCandidate]] = {}
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="soil-intake") as pool:
            futures = {
                pool.submit(self._intake_chunk, chunk, queries, checkpoints): chunk
                for chunk in chunks
            }
            for future in as_completed(futures):
                chunk = futures[future]
                intake_result, by_species = future.result()
                intake_by_id[chunk.chunk_id] = intake_result
                for species, items in by_species.items():
                    raw_by_species.setdefault(species, []).extend(items)

        ordered_intake = [intake_by_id[c.chunk_id] for c in chunks]
        resumed_ids = tuple(r.chunk_id for r in ordered_intake if r.resumed_from_checkpoint)
        contamination_events = tuple(
            event for intake in ordered_intake for event in intake.contamination
        )
        contamination_by_species: dict[str, int] = {}
        for event in contamination_events:
            contamination_by_species[event.actual_species] = (
                contamination_by_species.get(event.actual_species, 0) + event.count
            )

        for intake in ordered_intake:
            self._db.upsert_chunk_checkpoint(
                run_id=run_id,
                chunk_id=intake.chunk_id,
                chunk_digest=intake.chunk_digest,
                status=CHUNK_PROCESSED,
                species_groups=list(intake.species_groups),
                valid_count=intake.valid_count,
            )

        # Only species carried by recovered chunks or explicitly declared in
        # release inputs participate; query specs for absent species are config
        # defaults and must not manufacture empty evaluations.
        species_universe = sorted(set(raw_by_species) | set(release_inputs))

        # Phase B: serialized through the existing pipeline interface (its lock +
        # WAL ledger provide cross-worker safety); one authoritative full set/species.
        species_results: list[SpeciesRecoveryResult] = []
        for species in species_universe:
            query = queries.get(species) or SpeciesQuerySpec(
                species_group=species, cutoff_repot_day=DEFAULT_QUERY_CUTOFF_DAY, top_k=5
            )
            result = self._evaluate_species(
                run_id=run_id,
                species=species,
                raw_records=raw_by_species.get(species, ()),
                query=query,
                logits=logits,
                contamination_count=contamination_by_species.get(species, 0),
                verify_parity=verify_parity,
            )
            species_results.append(result)

        # Phase C: policy decisions, sequencing, durable evidence, board publication.
        preliminary: list[SpeciesReleaseDecision] = []
        states: dict[str, SpeciesReleaseInput] = {}
        for result in species_results:
            query = queries.get(result.species_group) or SpeciesQuerySpec(
                species_group=result.species_group, cutoff_repot_day=DEFAULT_QUERY_CUTOFF_DAY, top_k=5
            )
            state = self._build_state(result.species_group, result, query, release_inputs.get(result.species_group, {}))
            states[result.species_group] = state
            preliminary.append(self._policy.evaluate(state, run_id=run_id))

        sequenced_publish = self._policy.order_publish_decisions(preliminary)
        sequence_by_species = {d.species_group: d.publish_sequence for d in sequenced_publish}

        final_decisions: list[SpeciesReleaseDecision] = []
        for decision in preliminary:
            seq = sequence_by_species.get(decision.species_group)
            if seq is not None:
                from dataclasses import replace

                decision = replace(decision, publish_sequence=seq)

            board_payload: dict[str, Any] | None = None
            retained_payload: dict[str, Any] | None = None
            result = next(r for r in species_results if r.species_group == decision.species_group)

            if decision.action in PUBLISH_ACTIONS and publish and result.status == "EVALUATED" and result.parity_matched:
                existing_board = self._db.get_published_board(decision.species_group)
                if (
                    existing_board is not None
                    and existing_board.get("batch_key") == result.batch_key
                    and existing_board.get("ranking_digest") == result.ranking_digest
                ):
                    # Resume/replay of the same deterministic recovery commit: the board is
                    # already published; do not stack a duplicate board version.
                    board_payload = existing_board
                else:
                    board_payload = self._db.insert_published_board(
                        species_group=decision.species_group,
                        revision_id=int(result.revision_id or 0),
                        epoch=int(result.epoch or 0),
                        batch_key=result.batch_key or "",
                        ranking_digest=result.ranking_digest or "",
                        provisional=decision.action == ACTION_PUBLISH_PROVISIONAL,
                        action=decision.action,
                        candidate_count=result.assembled_count,
                        valid_count=result.valid_count,
                        top_k=(result.ranking or {}).get("top_k_items", []),
                        weights=result.weights_after or {},
                        evidence_digest=decision.evidence_digest,
                        evidence={
                            "run_id": run_id,
                            "decision_id": decision.decision_id,
                            "action": decision.action,
                            "rule_traces": [t.to_dict() for t in decision.rule_traces],
                            "input_snapshot": decision.input_snapshot,
                            "parity_diffs": result.parity_diffs,
                            "batch_key": result.batch_key,
                        },
                    )
                from dataclasses import replace

                decision = replace(decision, board=board_payload)
            elif decision.action in (ACTION_RETAIN_PUBLISHED,):
                current = self._db.get_published_board(decision.species_group)
                if current is not None:
                    retained_payload = current
                    from dataclasses import replace

                    decision = replace(decision, retained_board=current)

            self._db.insert_release_decision(
                decision_id=decision.decision_id,
                run_id=run_id,
                species_group=decision.species_group,
                action=decision.action,
                priority_score=decision.priority_score,
                publish_sequence=decision.publish_sequence,
                provisional=decision.provisional,
                evidence_digest=decision.evidence_digest,
                payload=decision.to_dict(),
            )
            final_decisions.append(decision)

        publish_order = tuple(
            {
                "species_group": d.species_group,
                "action": d.action,
                "publish_sequence": d.publish_sequence,
                "priority_score": d.priority_score,
                "decision_id": d.decision_id,
                "provisional": d.provisional,
                "reasons": list(d.reasons),
            }
            for d in sorted(
                (d for d in final_decisions if d.publish_sequence is not None),
                key=lambda d: d.publish_sequence or 0,
            )
        )

        failed = [
            r for r in species_results
            if r.status == "FAILED" or (r.status == "EVALUATED" and not r.parity_matched)
        ]
        if failed:
            status = RUN_PARTIAL
        elif resumed_ids:
            status = RUN_RESUMED
        else:
            status = RUN_COMPLETED

        species_set = set(species_universe)
        boards = tuple(
            b for b in self._db.list_published_boards() if b["species_group"] in species_set
        )
        all_parity = all(r.parity_matched for r in species_results)

        evidence_path = parsed["evidence_path"]
        if evidence_path:
            self._write_evidence_lines(Path(evidence_path), final_decisions)
        report_path = parsed["report_path"]
        report = RecoveryReport(
            run_id=run_id,
            status=status,
            chunk_count=len(chunks),
            processed_chunk_ids=tuple(c.chunk_id for c in chunks),
            resumed_chunk_ids=resumed_ids,
            contamination_events=contamination_events,
            species_results=tuple(species_results),
            decisions=tuple(final_decisions),
            publish_order=publish_order,
            all_parity_matched=all_parity,
            boards=boards,
            evidence_path=str(evidence_path) if evidence_path else None,
            report_path=report_path,
            generated_at_ms=int(time.time() * 1000),
        )
        if report_path:
            path = Path(report_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(path.suffix + ".tmp")
            tmp.write_text(json.dumps(report.to_dict(), indent=2, sort_keys=True, ensure_ascii=False), encoding="utf-8")
            os.replace(str(tmp), str(path))
        return report

    def plan_states(
        self,
        states: Sequence[SpeciesReleaseInput],
        run_id: str = "plan",
    ) -> tuple[tuple[SpeciesReleaseDecision, ...], tuple[dict[str, Any], ...]]:
        """Pure policy planning used by ``POST /release/plan`` (no ledger mutation)."""
        decisions = [self._policy.evaluate(state, run_id=run_id) for state in states]
        sequenced = self._policy.order_publish_decisions(decisions)
        seq_map = {d.species_group: d.publish_sequence for d in sequenced}
        from dataclasses import replace

        final = tuple(
            replace(d, publish_sequence=seq_map.get(d.species_group)) if d.species_group in seq_map else d
            for d in decisions
        )
        order = tuple(
            {
                "species_group": d.species_group,
                "action": d.action,
                "publish_sequence": d.publish_sequence,
                "priority_score": d.priority_score,
                "reasons": list(d.reasons),
            }
            for d in sorted((d for d in final if d.publish_sequence is not None), key=lambda d: d.publish_sequence or 0)
        )
        return final, order


# --------------------------------------------------------------------------- scenario data
def build_pine_coarse_records(count: int = 16, seed: int = 2611) -> tuple[SubstrateMixCandidate, ...]:
    """Deterministic coarse-grain conifer mixes (high aeration, large granules)."""
    rng = random.Random(seed)
    records: list[SubstrateMixCandidate] = []
    for i in range(count):
        records.append(
            SubstrateMixCandidate(
                species_group="black_pine",
                mix_sku=f"PINE-COARSE-AKD-{i:02d}",
                lot_seq=500 + i,
                repot_day=8 + (i % 20),
                granule_mm=round(rng.uniform(3.2, 6.4), 2) if i % 3 else round(rng.uniform(2.2, 3.0), 2),
                air_porosity_pct=round(rng.uniform(32.0, 48.0), 2),
                water_retention_pct=round(rng.uniform(22.0, 34.0), 2),
                substrate_ph=round(rng.uniform(5.6, 6.4), 2),
                cec_meq=round(rng.uniform(10.0, 20.0), 2),
                fines_dust_pct=round(rng.uniform(0.8, 3.6), 2),
                target_relevance=round(rng.uniform(0.45, 0.95), 4),
                source_shard="pine-quarry-north" if i % 2 else "pine-quarry-south",
            )
        )
    return tuple(records)


def build_azalea_fine_records(count: int = 16, seed: int = 2612) -> tuple[SubstrateMixCandidate, ...]:
    """Deterministic fine-grain acidic satsuki azalea mixes (moisture retention)."""
    rng = random.Random(seed)
    records: list[SubstrateMixCandidate] = []
    for i in range(count):
        records.append(
            SubstrateMixCandidate(
                species_group="satsuki_azalea",
                mix_sku=f"AZA-FINE-KAN-{i:02d}",
                lot_seq=700 + i,
                repot_day=6 + (i % 22),
                granule_mm=round(rng.uniform(1.1, 2.8), 2),
                air_porosity_pct=round(rng.uniform(24.0, 36.0), 2),
                water_retention_pct=round(rng.uniform(40.0, 54.0), 2),
                substrate_ph=round(rng.uniform(4.7, 5.7), 2),
                cec_meq=round(rng.uniform(16.0, 28.0), 2),
                fines_dust_pct=round(rng.uniform(1.2, 4.8), 2),
                target_relevance=round(rng.uniform(0.4, 0.92), 4),
                source_shard="aza-greenhouse-east" if i % 2 else "aza-greenhouse-west",
            )
        )
    return tuple(records)


def incident_queries() -> dict[str, dict[str, Any]]:
    return {
        "black_pine": SpeciesQuerySpec(
            species_group="black_pine", cutoff_repot_day=120, ideal_air_pct=40.0,
            ideal_water_pct=28.0, ideal_ph=6.0, min_granule_mm=1.5, max_fines_pct=8.0, top_k=5,
        ).to_dict(),
        "satsuki_azalea": SpeciesQuerySpec(
            species_group="satsuki_azalea", cutoff_repot_day=120, ideal_air_pct=30.0,
            ideal_water_pct=48.0, ideal_ph=5.2, min_granule_mm=1.0, max_fines_pct=8.0, top_k=5,
        ).to_dict(),
    }


def incident_logits() -> dict[str, float]:
    return {"black_pine": 4.2, "satsuki_azalea": 3.1, "japanese_maple": 3.5, "shimpaku_juniper": 3.8}


def build_incident_manifest(run_id: str = "incident-2611-recovery") -> dict[str, Any]:
    """The interrupted-batch incident: arbitrary chunking plus pine→azalea contamination."""
    pine = build_pine_coarse_records(16)
    azalea = build_azalea_fine_records(16)

    chunks = [
        {  # deliberately not first in arrival order
            "chunk_id": "pine-chunk-01",
            "candidates": [c.to_dict() for c in pine[0:8]],
        },
        {
            "chunk_id": "mixed-recovery-shard",
            "declared_species": "satsuki_azalea",
            "candidates": [c.to_dict() for c in azalea[5:11]] + [c.to_dict() for c in pine[14:16]],
        },
        {
            "chunk_id": "aza-chunk-01",
            "declared_species": "satsuki_azalea",
            "candidates": [c.to_dict() for c in azalea[0:5]],
        },
        {
            "chunk_id": "pine-chunk-02",
            "candidates": [c.to_dict() for c in pine[8:14]],
        },
        {
            "chunk_id": "aza-chunk-02",
            "declared_species": "satsuki_azalea",
            "candidates": [c.to_dict() for c in azalea[11:16]],
        },
    ]
    return {
        "run_id": run_id,
        "chunks": chunks,
        "queries": incident_queries(),
        "species_logits": incident_logits(),
        "release_inputs": {
            "black_pine": {"days_to_repot": 4, "expected_lot_count": 24, "arrived_lot_count": 16},
            "satsuki_azalea": {"days_to_repot": 21, "expected_lot_count": 16, "arrived_lot_count": 16},
        },
        "publish": True,
        "workers": 4,
    }


def build_dust_guard_manifest(run_id: str = "incident-2611-dust-guard") -> dict[str, Any]:
    """A recovery batch where every azalea sample is dust-exceeding."""
    rng = random.Random(2613)
    dusty: list[dict[str, Any]] = []
    for i in range(6):
        dusty.append(
            SubstrateMixCandidate(
                species_group="satsuki_azalea",
                mix_sku=f"AZA-DUST-{i:02d}",
                lot_seq=800 + i,
                repot_day=10 + i,
                granule_mm=round(rng.uniform(1.2, 2.6), 2),
                air_porosity_pct=round(rng.uniform(26.0, 34.0), 2),
                water_retention_pct=round(rng.uniform(42.0, 52.0), 2),
                substrate_ph=round(rng.uniform(4.8, 5.6), 2),
                cec_meq=round(rng.uniform(17.0, 26.0), 2),
                fines_dust_pct=round(rng.uniform(11.5, 16.0), 2),
                target_relevance=0.6,
                source_shard="aza-dusty-quarry",
            ).to_dict()
        )
    return {
        "run_id": run_id,
        "chunks": [
            {"chunk_id": "dust-azalea-01", "declared_species": "satsuki_azalea", "candidates": dusty}
        ],
        "queries": {"satsuki_azalea": incident_queries()["satsuki_azalea"]},
        "species_logits": incident_logits(),
        "release_inputs": {"satsuki_azalea": {"days_to_repot": 2, "expected_lot_count": 6, "arrived_lot_count": 6}},
        "publish": True,
        "workers": 1,
    }


def run_incident_walkthrough(
    pipeline: "BonsaiRankPipeline | None" = None,
    evidence_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Run the full story: contaminated recovery publish, then an all-dust guard replay."""
    from bonsai_akadama_rank.pipeline import BonsaiRankPipeline

    owns_pipeline = pipeline is None
    active_pipeline = pipeline or BonsaiRankPipeline(db_path=":memory:")
    evidence_path = str(Path(evidence_dir) / "release_evidence.jsonl") if evidence_dir else None
    try:
        coordinator = RecoveryCoordinator(active_pipeline, evidence_path=evidence_path)
        main_report = coordinator.run_recovery(build_incident_manifest())
        dust_report = coordinator.run_recovery(build_dust_guard_manifest())
        return {
            "command": "recover-incident",
            "main": main_report.to_dict(),
            "dust_guard": dust_report.to_dict(),
            "boards": [b for b in active_pipeline.db.list_published_boards()],
            "evidence_path": evidence_path,
        }
    finally:
        if owns_pipeline:
            active_pipeline.close()


# --------------------------------------------------------------------------- perf guard
def build_scale_manifest(total_items: int = 1000, species_count: int = 3, chunk_size: int = 64) -> dict[str, Any]:
    """Build a bounded-memory 1000-mix multi-species recovery manifest."""
    species = ("black_pine", "satsuki_azalea", "japanese_maple")[: max(1, species_count)]
    rng = random.Random(2611000 + total_items)
    candidates: list[SubstrateMixCandidate] = []
    per_species = {sp: 0 for sp in species}
    for i in range(total_items):
        sp = species[i % len(species)]
        idx = per_species[sp]
        per_species[sp] += 1
        candidates.append(
            SubstrateMixCandidate(
                species_group=sp,
                mix_sku=f"SCALE-{sp[:3].upper()}-{idx:04d}",
                lot_seq=10000 + i,
                repot_day=1 + (i % 60),
                granule_mm=round(1.4 + rng.uniform(0.0, 4.2), 3),
                air_porosity_pct=round(24.0 + rng.uniform(0.0, 22.0), 3),
                water_retention_pct=round(28.0 + rng.uniform(0.0, 24.0), 3),
                substrate_ph=round(5.2 + rng.uniform(0.0, 1.6), 3),
                cec_meq=round(12.0 + rng.uniform(0.0, 18.0), 3),
                fines_dust_pct=round(1.0 + rng.uniform(0.0, 5.5), 3),
                target_relevance=round(0.2 + rng.uniform(0.0, 0.78), 4),
                source_shard=f"scale-shard-{i % 8}",
            )
        )
    chunks = []
    for start in range(0, len(candidates), chunk_size):
        part = candidates[start : start + chunk_size]
        chunks.append({"chunk_id": f"scale-chunk-{start // chunk_size:03d}", "candidates": [c.to_dict() for c in part]})
    queries = {
        sp: SpeciesQuerySpec(species_group=sp, cutoff_repot_day=120, top_k=5).to_dict()
        for sp in species
    }
    return {
        "run_id": f"scale-{total_items}",
        "chunks": chunks,
        "queries": queries,
        "species_logits": {sp: 3.5 for sp in species},
        "publish": True,
        "workers": 4,
    }


def run_performance_guard(
    performance_cfg: Mapping[str, Any] | None = None,
    release_cfg: Mapping[str, Any] | None = None,
) -> PerfGuardReport:
    """Check the 1000-item latency/peak-memory line for bench and recovery paths."""
    if performance_cfg is None:
        from bonsai_akadama_rank.pipeline import load_defaults

        performance_cfg = load_defaults().get("performance", {})
    cfg = dict(performance_cfg)
    items = int(cfg.get("guard_items", 1000))
    batches = int(cfg.get("guard_batches", 12))

    bench_report = SoilParitySuiteService().run_benchmark(total_items=items, batch_count=batches)
    bench = bench_report.to_dict()

    from bonsai_akadama_rank.pipeline import BonsaiRankPipeline

    pipeline = BonsaiRankPipeline(db_path=":memory:")
    was_tracing = tracemalloc.is_tracing()
    if not was_tracing:
        tracemalloc.start()
    tracemalloc.reset_peak()
    t0 = perf_counter()
    try:
        manifest = build_scale_manifest(total_items=items)
        coordinator = RecoveryCoordinator(
            pipeline, policy=ReleasePolicyService(release_cfg), max_workers=int(cfg.get("concurrency_workers", 4))
        )
        report = coordinator.run_recovery(manifest, verify_parity=False)
    finally:
        recovery_elapsed_ms = max(0.001, (perf_counter() - t0) * 1000.0)
        _, peak_bytes = tracemalloc.get_traced_memory()
        if not was_tracing:
            tracemalloc.stop()
        pipeline.close()

    recovery = {
        "elapsed_ms": round(recovery_elapsed_ms, 3),
        "peak_memory_kib": round(peak_bytes / 1024.0, 2),
        "memory_per_item_bytes": round(peak_bytes / float(items), 2),
        "run_status": report.status,
        "species_count": len(report.species_results),
        "decision_count": len(report.decisions),
    }
    budgets = {
        "max_p95_batch_ms": float(cfg.get("max_p95_batch_ms", 250.0)),
        "max_elapsed_ms": float(cfg.get("max_elapsed_ms", 5000.0)),
        "max_peak_memory_kib": float(cfg.get("max_peak_memory_kib", 65536.0)),
        "max_memory_per_item_bytes": float(cfg.get("max_memory_per_item_bytes", 65536.0)),
        "recovery_max_elapsed_ms": float(cfg.get("recovery_max_elapsed_ms", 20000.0)),
        "recovery_max_peak_memory_kib": float(cfg.get("recovery_max_peak_memory_kib", 131072.0)),
    }
    violations: list[str] = []
    if bench["p95_batch_ms"] > budgets["max_p95_batch_ms"]:
        violations.append(f"bench p95 {bench['p95_batch_ms']}ms > {budgets['max_p95_batch_ms']}ms")
    if bench["elapsed_ms"] > budgets["max_elapsed_ms"]:
        violations.append(f"bench elapsed {bench['elapsed_ms']}ms > {budgets['max_elapsed_ms']}ms")
    if bench["peak_memory_kib"] > budgets["max_peak_memory_kib"]:
        violations.append(f"bench peak {bench['peak_memory_kib']}KiB > {budgets['max_peak_memory_kib']}KiB")
    if bench["memory_per_item_bytes"] > budgets["max_memory_per_item_bytes"]:
        violations.append(
            f"bench per-item {bench['memory_per_item_bytes']}B > {budgets['max_memory_per_item_bytes']}B"
        )
    if recovery["elapsed_ms"] > budgets["recovery_max_elapsed_ms"]:
        violations.append(f"recovery elapsed {recovery['elapsed_ms']}ms > {budgets['recovery_max_elapsed_ms']}ms")
    if recovery["peak_memory_kib"] > budgets["recovery_max_peak_memory_kib"]:
        violations.append(
            f"recovery peak {recovery['peak_memory_kib']}KiB > {budgets['recovery_max_peak_memory_kib']}KiB"
        )
    return PerfGuardReport(
        items=items,
        batches=batches,
        bench=bench,
        recovery=recovery,
        budgets=budgets,
        violations=tuple(violations),
        passed=not violations,
    )
