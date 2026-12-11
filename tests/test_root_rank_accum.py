"""Unit tests for cosine-annealed listwise ranking gradient accumulation."""

from __future__ import annotations

import unittest

from bonsai_akadama_rank.pot_shard_merge import RankingWeights, ScoredSubstrateItem
from bonsai_akadama_rank.root_rank_accum import (
    CosineScheduleConfig,
    RootRankAccumService,
    StaleGradientRevisionError,
)


def _scored(sku: str, lot: int, score: str, rel: float, feat: tuple[float, ...]) -> ScoredSubstrateItem:
    return ScoredSubstrateItem(
        canonical_key=("black_pine", sku, lot),
        species_group="black_pine",
        mix_sku=sku,
        lot_seq=lot,
        score_dec=score,
        score=float(score),
        species_weight=0.8,
        target_relevance=rel,
        z_features=feat,  # type: ignore[arg-type]
    )


class TestRootRankAccum(unittest.TestCase):
    """Verify micro-batch gradient parity, cosine schedule, L2 clipping, and rollback wipe."""

    def setUp(self) -> None:
        self.items = [
            _scored("AKD-1", 1, "0.650000000000", 0.9, (1.2, 0.5, -0.3, 0.8, 3.5)),
            _scored("AKD-2", 2, "0.250000000000", 0.4, (-0.4, 0.2, 0.6, -0.2, 2.5)),
            _scored("AKD-3", 3, "0.450000000000", 0.7, (0.3, -0.7, 0.1, 0.4, 3.0)),
            _scored("AKD-4", 4, "-0.100000000000", 0.2, (-1.1, 0.9, 0.8, -0.9, 2.2)),
        ]

    def test_single_micro_and_full_staging_yield_identical_weight_update(self) -> None:
        full_svc = RootRankAccumService(initial_revision=0)
        full_svc.stage_micro_batch(self.items, revision=0)
        full_upd = full_svc.commit_accumulated_step(revision=0)

        micro_svc = RootRankAccumService(initial_revision=0)
        for item in reversed(self.items):
            micro_svc.stage_micro_batch([item], revision=0)
        micro_upd = micro_svc.commit_accumulated_step(revision=0)

        self.assertEqual(full_upd.weights_after, micro_upd.weights_after)
        self.assertEqual(full_upd.grad_vector, micro_upd.grad_vector)
        self.assertEqual(full_upd.update_digest, micro_upd.update_digest)

    def test_cosine_annealing_schedule_decays_monotonically_within_cycle(self) -> None:
        cfg = CosineScheduleConfig(base_lr=0.1, min_lr=0.01, cycle_steps=8)
        svc = RootRankAccumService(config=cfg)
        lrs = [svc.cosine_learning_rate(s) for s in range(8)]
        self.assertAlmostEqual(lrs[0], 0.1, places=6)
        self.assertTrue(all(lrs[i] >= lrs[i + 1] for i in range(7)))
        self.assertGreaterEqual(lrs[-1], 0.01)

    def test_l2_norm_clipping_caps_exploding_gradients(self) -> None:
        cfg = CosineScheduleConfig(max_grad_norm=0.25)
        svc = RootRankAccumService(config=cfg)
        svc.stage_micro_batch(self.items, revision=0)
        upd = svc.commit_accumulated_step(revision=0, grad_scale=50.0)
        self.assertTrue(upd.was_clipped)
        self.assertLessEqual(upd.clipped_grad_norm, 0.250001)
        self.assertGreater(upd.raw_grad_norm, 0.25)

    def test_rollback_wipes_staged_buffer_and_restores_weights(self) -> None:
        svc = RootRankAccumService(initial_revision=1)
        svc.stage_micro_batch(self.items[:2], revision=1)
        self.assertEqual(svc.staged_count, 2)
        baseline = RankingWeights(w_air=0.5, w_water=0.2, w_ph=-0.1, w_cec=0.1, w_granule=0.1, bias=0.0)
        svc.rollback_to_revision(0, baseline, restored_step_index=0)
        self.assertEqual(svc.staged_count, 0)
        self.assertEqual(svc.weights, baseline)
        self.assertEqual(svc.step_index, 0)

    def test_stale_revision_staging_and_commit_rejected(self) -> None:
        svc = RootRankAccumService(initial_revision=2)
        with self.assertRaises(StaleGradientRevisionError):
            svc.stage_micro_batch(self.items[:1], revision=1)
        with self.assertRaises(StaleGradientRevisionError):
            svc.commit_accumulated_step(revision=1)

    def test_empty_staged_commit_is_safe_noop(self) -> None:
        svc = RootRankAccumService(initial_revision=0)
        upd = svc.commit_accumulated_step(revision=0)
        self.assertEqual(upd.sample_count, 0)
        self.assertEqual(upd.weights_after, upd.weights_before)
        self.assertEqual(svc.step_index, 0)


if __name__ == "__main__":
    unittest.main()
