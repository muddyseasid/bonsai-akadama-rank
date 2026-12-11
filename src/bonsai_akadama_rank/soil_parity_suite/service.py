"""Six-mode parity verifier, rollback fault replay, and O(N) memory benchmark."""

from __future__ import annotations

import math
import random
import time
import tracemalloc
from decimal import Decimal
from typing import Mapping, Sequence

from bonsai_akadama_rank.aeration_ph_norm import AerationPhNormService, StaleNormRevisionError
from bonsai_akadama_rank.bonsai_ckpt_db import (
    BonsaiCkptDbService,
    IdempotencyConflictError,
    OptimisticConcurrencyError,
)
from bonsai_akadama_rank.pot_shard_merge import (
    PotShardMergeService,
    RankingWeights,
    StaleMergeRevisionError,
)
from bonsai_akadama_rank.root_rank_accum import RootRankAccumService, StaleGradientRevisionError
from bonsai_akadama_rank.rot_risk_gate import RotRiskGateService, StalePolicyRevisionError
from bonsai_akadama_rank.substrate_cand_slice import (
    SpeciesQuerySpec,
    SubstrateMixCandidate,
    SubstrateSliceService,
)

from .contracts import BenchmarkReport, FaultReplayReport, ModeParityEntry, ParityAuditReport


class SoilParitySuiteService:
    """Validates six-mode batch invariance, rollback safety, and memory bounds."""

    def build_sample_dataset(
        self,
        species_group: str = "black_pine",
        count: int = 12,
        seed: int = 1525,
    ) -> tuple[SubstrateMixCandidate, ...]:
        rng = random.Random(seed)
        shards = ("nursery-east", "nursery-west", "nursery-north", "nursery-south")
        skus = (
            "AKD-3MM-PUM30-LAV20", "AKD-4MM-PUM40-LAV10", "AKD-2MM-KAN25-PUM25",
            "AKD-5MM-LAV40-PUM15", "AKD-3MM-PUM20-LAV30", "AKD-4MM-KIR30-LAV20",
        )
        return tuple(
            SubstrateMixCandidate(
                species_group=species_group,
                mix_sku=f"{skus[i % len(skus)]}-{i:02d}",
                lot_seq=100 + i,
                repot_day=10 + (i % 25),
                granule_mm=round(2.0 + rng.uniform(0.2, 3.8), 3),
                air_porosity_pct=round(26.0 + rng.uniform(1.0, 18.0), 3),
                water_retention_pct=round(30.0 + rng.uniform(1.0, 16.0), 3),
                substrate_ph=round(5.4 + rng.uniform(0.0, 1.4), 3),
                cec_meq=round(14.0 + rng.uniform(0.5, 11.0), 3),
                fines_dust_pct=round(1.0 + rng.uniform(0.1, 4.5), 3),
                target_relevance=round(0.2 + rng.uniform(0.0, 0.78), 4),
                source_shard=shards[i % len(shards)],
            )
            for i in range(count)
        )

    @staticmethod
    def _inject_padded_noise(
        items: Sequence[SubstrateMixCandidate],
        query: SpeciesQuerySpec,
    ) -> list[SubstrateMixCandidate]:
        out: list[SubstrateMixCandidate] = []
        for idx, item in enumerate(items):
            out.append(item)
            if idx % 3 == 0:
                out.append(SubstrateMixCandidate(query.species_group, f"PAD-{idx}", 9000 + idx, query.cutoff_repot_day - 1, 3.0, 30.0, 35.0, 6.0, 15.0, is_padding=True))
                out.append(SubstrateMixCandidate(query.species_group, f"NAN-{idx}", 9500 + idx, query.cutoff_repot_day - 1, 3.0, float("nan"), 35.0, 6.0, 15.0))
                out.append(SubstrateMixCandidate(query.species_group, f"FUT-{idx}", 9800 + idx, query.cutoff_repot_day + 20, 3.5, 34.0, 36.0, 6.1, 16.0))
        return out

    def _execute_mode(
        self,
        mode: str,
        candidates: Sequence[SubstrateMixCandidate],
        query: SpeciesQuerySpec,
        logits: Mapping[str, float],
        weights: RankingWeights,
    ) -> ModeParityEntry:
        slicer = SubstrateSliceService(4)
        gate, norm = RotRiskGateService(initial_revision=0), AerationPhNormService(initial_revision=0)
        merger, accum = PotShardMergeService(initial_revision=0), RootRankAccumService(initial_weights=weights, initial_revision=0)

        working = list(candidates)
        if mode == "shuffled":
            random.Random(2026).shuffle(working)
        elif mode == "padded":
            working = self._inject_padded_noise(working, query)

        if mode in ("single", "micro"):
            step = 1 if mode == "single" else 3
            sliced = slicer.merge_slices([slicer.slice_candidates(p, query) for p in slicer.partition_micro_batches(working, step)], query)
        else:
            sliced = slicer.slice_candidates(working, query)

        verdict = gate.evaluate_batch(sliced.valid_records, logits, revision=0)
        norm_rep = norm.normalize_species_batch(query.species_group, verdict.admitted_candidates, revision=0)

        if mode == "sharded":
            buckets: dict[int, list] = {}
            for vec in norm_rep.vectors:
                buckets.setdefault(slicer.canonical_shard_id(vec.canonical_key, 4), []).append(vec)
            groups = []
            for sid in sorted(buckets.keys()):
                part = merger.score_vectors(buckets[sid], weights, verdict.species_weights, revision=0)
                groups.append(part)
                accum.stage_micro_batch(part, revision=0)
            merger.merge_partial_shards(groups, revision=0)
        elif mode in ("single", "micro"):
            step = 1 if mode == "single" else 3
            for idx in range(0, len(norm_rep.vectors), step):
                part = merger.score_vectors(norm_rep.vectors[idx : idx + step], weights, verdict.species_weights, revision=0)
                merger.fold_items(part, revision=0)
                accum.stage_micro_batch(part, revision=0)
        else:
            scored = merger.score_vectors(norm_rep.vectors, weights, verdict.species_weights, revision=0)
            merger.fold_items(scored, revision=0)
            accum.stage_micro_batch(scored, revision=0)

        ranking = merger.rank_top_k(query.species_group, query.top_k, revision=0)
        update = accum.commit_accumulated_step(revision=0)
        return ModeParityEntry(
            mode=mode,
            ranking_digest=ranking.ranking_digest,
            score_sum_dec=ranking.score_sum_dec,
            top_k_skus=tuple(it.mix_sku for it in ranking.top_k_items),
            updated_weights=update.weights_after.to_dict(),
            grad_norm=update.clipped_grad_norm,
            matches_reference=True,
        )

    def run_six_mode_parity(
        self,
        candidates: Sequence[SubstrateMixCandidate] | None = None,
        query: SpeciesQuerySpec | None = None,
        species_logits: Mapping[str, float] | None = None,
        weights: RankingWeights | None = None,
    ) -> ParityAuditReport:
        active_q = query or SpeciesQuerySpec(species_group="black_pine", cutoff_repot_day=60, top_k=5)
        data = tuple(candidates) if candidates is not None else self.build_sample_dataset(active_q.species_group, 12)
        logits = dict(species_logits) if species_logits is not None else {"black_pine": 4.2, "japanese_maple": 3.1, "satsuki_azalea": 2.7}
        init_w = weights or RankingWeights()

        modes = ("full", "single", "micro", "shuffled", "sharded", "padded")
        raw = [self._execute_mode(m, data, active_q, logits, init_w) for m in modes]
        ref, ref_sum = raw[0], Decimal(raw[0].score_sum_dec)
        max_s, max_w, verified = Decimal("0"), 0.0, []
        for e in raw:
            max_s = max(max_s, abs(Decimal(e.score_sum_dec) - ref_sum))
            max_w = max(max_w, max(abs(e.updated_weights[k] - ref.updated_weights[k]) for k in ref.updated_weights))
            ok = (e.ranking_digest == ref.ranking_digest and e.score_sum_dec == ref.score_sum_dec and e.top_k_skus == ref.top_k_skus and e.updated_weights == ref.updated_weights)
            verified.append(ModeParityEntry(e.mode, e.ranking_digest, e.score_sum_dec, e.top_k_skus, e.updated_weights, e.grad_norm, ok))
        return ParityAuditReport(active_q.species_group, ref.mode, all(x.matches_reference for x in verified), str(max_s), max_w, tuple(verified))

    def run_fault_replay(self) -> FaultReplayReport:
        """Verify parity, retraction, idempotency, conflict, and rollback fencing."""
        parity = self.run_six_mode_parity()
        query = SpeciesQuerySpec(species_group="black_pine", cutoff_repot_day=60, top_k=5)
        data = self.build_sample_dataset("black_pine", 10)
        logits = {"black_pine": 5.0, "satsuki_azalea": 2.0}
        db, slicer = BonsaiCkptDbService(":memory:"), SubstrateSliceService(4)
        gate, norm = RotRiskGateService(initial_revision=0), AerationPhNormService(initial_revision=0)
        merger, accum = PotShardMergeService(initial_revision=0), RootRankAccumService(initial_revision=0)
        try:
            def _ingest(chunk: Sequence[SubstrateMixCandidate], bkey: str, rev: int, ep: int):
                sl = slicer.slice_candidates(chunk, query)
                vd = gate.evaluate_batch(sl.valid_records, logits, revision=rev)
                nr = norm.normalize_species_batch("black_pine", vd.admitted_candidates, revision=rev)
                sc = merger.score_vectors(nr.vectors, accum.weights, vd.species_weights, revision=rev)
                merger.fold_items(sc, revision=rev)
                rk = merger.rank_top_k("black_pine", 5, revision=rev)
                accum.stage_micro_batch(sc, revision=rev)
                up = accum.commit_accumulated_step(revision=rev)
                oc = db.commit_revision(bkey, sl.batch_digest, "black_pine", len(sl.valid_records), up.weights_after.to_dict(), up.step_index, rk.ranking_digest, rk.to_dict(), rev, ep)
                for svc in (gate, norm, merger, accum):
                    svc.advance_revision(oc.revision_id)
                return (sl, sc, rk, up, oc)

            sl1, _, rk1, up1, o1 = _ingest(data[:6], "batch-spring-01", 0, 0)
            replay = db.commit_revision("batch-spring-01", sl1.batch_digest, "black_pine", 6, up1.weights_after.to_dict(), up1.step_index, rk1.ranking_digest, rk1.to_dict(), 0, 0)
            idempotent_ok = replay.idempotent_replay and replay.revision_id == o1.revision_id

            conflict_detected = False
            try:
                db.commit_revision("batch-spring-01", "divergent", "black_pine", 1, up1.weights_after.to_dict(), 1, "x", {}, o1.revision_id, o1.epoch)
            except IdempotencyConflictError:
                conflict_detected = True

            top = rk1.top_k_items[0]
            db.record_retraction(top.species_group, top.mix_sku, top.lot_seq, "recalled")
            merger.retract_mix(top.canonical_key, revision=o1.revision_id)
            retraction_removed = all(it.canonical_key != top.canonical_key for it in merger.rank_top_k("black_pine", 5, revision=o1.revision_id).top_k_items)

            _, sc2, _, _, o2 = _ingest(data[6:], "batch-spring-02", o1.revision_id, o1.epoch)
            accum.stage_micro_batch(sc2[:1], revision=o2.revision_id)

            restored, new_epoch = db.rollback_to_revision(1)
            norm.reset_for_revision(restored.revision_id)
            merger.reset_for_revision(restored.revision_id, db.retracted_key_set())
            accum.rollback_to_revision(restored.revision_id, RankingWeights.from_dict(up1.weights_after.to_dict()), restored.step_index)
            gate.fence_and_reset(restored.revision_id)

            stale_fenced = False
            try:
                db.commit_revision("stale", "abc", "black_pine", 1, up1.weights_after.to_dict(), 2, "x", {}, 1, o1.epoch)
            except OptimisticConcurrencyError:
                stale_fenced = new_epoch > o2.epoch

            fenced_n = 0
            for call, exc in (
                (lambda: norm.normalize_species_batch("black_pine", data[:2], revision=2), StaleNormRevisionError),
                (lambda: merger.rank_top_k("black_pine", 3, revision=2), StaleMergeRevisionError),
                (lambda: accum.stage_micro_batch(sc2[:1], revision=2), StaleGradientRevisionError),
                (lambda: gate.evaluate_batch(data[:2], logits, revision=2), StalePolicyRevisionError),
            ):
                try:
                    call()
                except exc:
                    fenced_n += 1
            ds_reset = fenced_n == 4 and not norm.cached_species_keys and merger.active_item_count == 0 and accum.staged_count == 0 and not gate.has_baseline
        finally:
            db.close()

        all_ok = parity.all_modes_match and retraction_removed and idempotent_ok and conflict_detected and stale_fenced and ds_reset
        return FaultReplayReport(parity.all_modes_match, retraction_removed, idempotent_ok, conflict_detected, stale_fenced, ds_reset, fenced_n, all_ok)

    def run_benchmark(self, total_items: int = 400, batch_count: int = 8) -> BenchmarkReport:
        """Measure O(N) bounded memory via tracemalloc alongside throughput and P95 latency."""
        items_n = max(10, int(total_items))
        batches_n = max(1, min(items_n, int(batch_count)))
        bsize = max(1, math.ceil(items_n / batches_n))
        query = SpeciesQuerySpec(species_group="black_pine", cutoff_repot_day=120, top_k=5)
        dataset = self.build_sample_dataset("black_pine", items_n, seed=1525)
        logits = {"black_pine": 3.8, "japanese_maple": 2.9}
        slicer, gate, norm = SubstrateSliceService(4), RotRiskGateService(initial_revision=0), AerationPhNormService(initial_revision=0)
        merger, accum = PotShardMergeService(initial_revision=0), RootRankAccumService(initial_revision=0)

        was_tracing = tracemalloc.is_tracing()
        if not was_tracing:
            tracemalloc.start()
        tracemalloc.reset_peak()
        latencies: list[float] = []
        t0 = time.perf_counter()
        chunks = slicer.partition_micro_batches(dataset, bsize)
        for chunk in chunks:
            b0 = time.perf_counter()
            sl = slicer.slice_candidates(chunk, query)
            vd = gate.evaluate_batch(sl.valid_records, logits, revision=0)
            nr = norm.normalize_species_batch("black_pine", vd.admitted_candidates, revision=0)
            sc = merger.score_vectors(nr.vectors, accum.weights, vd.species_weights, revision=0)
            merger.fold_items(sc, revision=0)
            merger.rank_top_k("black_pine", 5, revision=0)
            accum.stage_micro_batch(sc, revision=0)
            latencies.append((time.perf_counter() - b0) * 1000.0)
        accum.commit_accumulated_step(revision=0)
        elapsed_ms = max(0.001, (time.perf_counter() - t0) * 1000.0)
        _, peak_bytes = tracemalloc.get_traced_memory()
        if not was_tracing:
            tracemalloc.stop()

        slat = sorted(latencies)
        p95 = slat[max(0, min(len(slat) - 1, int(math.ceil(0.95 * len(slat))) - 1))]
        return BenchmarkReport(items_n, len(chunks), bsize, elapsed_ms, items_n / (elapsed_ms / 1000.0), p95, peak_bytes / 1024.0, peak_bytes / float(items_n))
