"""Unit tests for compensated Decimal shard merge, tie-breaking Top-K, and retraction."""

from __future__ import annotations

import unittest
from decimal import Decimal

from bonsai_akadama_rank.aeration_ph_norm.contracts import NormalizedMixVector
from bonsai_akadama_rank.pot_shard_merge import (
    PotShardMergeService,
    RankingWeights,
    StaleMergeRevisionError,
)


def _vec(
    sku: str,
    lot: int,
    z_air: float = 0.5,
    z_water: float = 0.3,
    z_ph: float = -0.2,
    z_cec: float = 0.4,
    granule: float = 3.0,
    rel: float = 0.7,
) -> NormalizedMixVector:
    return NormalizedMixVector(
        canonical_key=("black_pine", sku, lot),
        species_group="black_pine",
        mix_sku=sku,
        lot_seq=lot,
        z_air=z_air,
        z_water=z_water,
        z_ph=z_ph,
        z_cec=z_cec,
        granule_mm=granule,
        target_relevance=rel,
        source_shard="nursery-a",
        raw_air_porosity_pct=34.0,
        raw_substrate_ph=6.1,
    )


class TestPotShardMerge(unittest.TestCase):
    """Verify compensated Decimal precision, deterministic ties, shard merge, and retraction."""

    def setUp(self) -> None:
        self.svc = PotShardMergeService(decimal_precision=30, initial_revision=0)
        self.weights = RankingWeights()

    def test_compensated_decimal_sum_preserves_tiny_residuals(self) -> None:
        vals = [Decimal("1e12"), Decimal("0.000000000001"), Decimal("-1e12"), Decimal("0.000000000002")]
        total = self.svc.compensated_decimal_sum(vals)
        self.assertEqual(total, Decimal("0.000000000003"))

    def test_deterministic_tie_breaking_uses_canonical_key(self) -> None:
        vecs = [
            _vec("AKD-Z", 3, z_air=1.0),
            _vec("AKD-A", 2, z_air=1.0),
            _vec("AKD-A", 1, z_air=1.0),
        ]
        scored = self.svc.score_vectors(vecs, self.weights, {"black_pine": 1.0}, revision=0)
        self.svc.fold_items(scored, revision=0)
        rank = self.svc.rank_top_k("black_pine", top_k=3, revision=0)
        ordered = [(it.mix_sku, it.lot_seq) for it in rank.top_k_items]
        self.assertEqual(ordered, [("AKD-A", 1), ("AKD-A", 2), ("AKD-Z", 3)])

    def test_single_micro_and_sharded_folds_produce_identical_digest(self) -> None:
        vecs = [_vec(f"AKD-{i}", i, z_air=0.2 * i, z_water=0.1 * i) for i in range(6)]
        scored = self.svc.score_vectors(vecs, self.weights, {"black_pine": 0.6}, revision=0)

        m_full = PotShardMergeService(initial_revision=0)
        m_full.fold_items(scored, revision=0)
        r_full = m_full.rank_top_k("black_pine", 4, revision=0)

        m_single = PotShardMergeService(initial_revision=0)
        for item in reversed(scored):
            m_single.fold_items([item], revision=0)
        r_single = m_single.rank_top_k("black_pine", 4, revision=0)

        m_sharded = PotShardMergeService(initial_revision=0)
        m_sharded.merge_partial_shards([scored[0::2], scored[1::2]], revision=0)
        r_sharded = m_sharded.rank_top_k("black_pine", 4, revision=0)

        self.assertEqual(r_full.ranking_digest, r_single.ranking_digest)
        self.assertEqual(r_full.ranking_digest, r_sharded.ranking_digest)
        self.assertEqual(r_full.score_sum_dec, r_sharded.score_sum_dec)

    def test_late_mix_retraction_removes_item_and_blocks_reingest(self) -> None:
        vecs = [_vec("AKD-TOP", 1, z_air=2.5), _vec("AKD-SECOND", 2, z_air=0.4)]
        scored = self.svc.score_vectors(vecs, self.weights, {"black_pine": 1.0}, revision=0)
        self.svc.fold_items(scored, revision=0)
        self.svc.retract_mix(("black_pine", "AKD-TOP", 1), revision=0)
        self.svc.fold_items(scored, revision=0)
        rank = self.svc.rank_top_k("black_pine", 3, revision=0)
        self.assertEqual([it.mix_sku for it in rank.top_k_items], ["AKD-SECOND"])

    def test_empty_species_ranking_returns_zero_sums(self) -> None:
        rank = self.svc.rank_top_k("japanese_maple", top_k=3, revision=0)
        self.assertEqual(rank.total_candidates, 0)
        self.assertEqual(rank.score_sum_dec, "0.000000000000")

    def test_revision_reset_clears_fold_and_fences_stale_calls(self) -> None:
        scored = self.svc.score_vectors([_vec("AKD-1", 1)], self.weights, revision=0)
        self.svc.fold_items(scored, revision=0)
        self.assertEqual(self.svc.active_item_count, 1)
        self.svc.reset_for_revision(3)
        self.assertEqual(self.svc.active_item_count, 0)
        with self.assertRaises(StaleMergeRevisionError):
            self.svc.rank_top_k("black_pine", 3, revision=2)


if __name__ == "__main__":
    unittest.main()
