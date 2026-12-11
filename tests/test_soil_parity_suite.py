"""Unit tests for six-mode parity audit, fault-replay suite, and O(N) benchmark."""

from __future__ import annotations

import unittest

from bonsai_akadama_rank.soil_parity_suite import SoilParitySuiteService
from bonsai_akadama_rank.substrate_cand_slice import SpeciesQuerySpec


class TestSoilParitySuite(unittest.TestCase):
    """Verify six-mode ranking invariance, fault replay, and bounded-memory benchmark."""

    def setUp(self) -> None:
        self.suite = SoilParitySuiteService()

    def test_six_mode_parity_matches_bit_for_bit(self) -> None:
        report = self.suite.run_six_mode_parity()
        self.assertTrue(report.all_modes_match)
        self.assertEqual(len(report.entries), 6)
        self.assertEqual(report.max_score_diff_dec, "0")
        self.assertEqual(report.max_weight_diff, 0.0)
        modes = {e.mode for e in report.entries}
        self.assertEqual(modes, {"full", "single", "micro", "shuffled", "sharded", "padded"})

    def test_six_mode_parity_holds_for_acidic_satsuki_azalea_query(self) -> None:
        query = SpeciesQuerySpec(
            species_group="satsuki_azalea",
            cutoff_repot_day=55,
            ideal_ph=5.2,
            top_k=4,
        )
        dataset = self.suite.build_sample_dataset("satsuki_azalea", count=14, seed=2025)
        report = self.suite.run_six_mode_parity(
            candidates=dataset,
            query=query,
            species_logits={"satsuki_azalea": 6.0, "black_pine": 2.0},
        )
        self.assertTrue(report.all_modes_match)
        self.assertEqual(len(report.entries[0].top_k_skus), 4)

    def test_fault_replay_verifies_retraction_idempotency_and_rollback_fencing(self) -> None:
        replay = self.suite.run_fault_replay()
        self.assertTrue(replay.parity_passed)
        self.assertTrue(replay.retraction_removed_sku)
        self.assertTrue(replay.idempotent_replay_ok)
        self.assertTrue(replay.conflict_detected)
        self.assertTrue(replay.rollback_fenced_stale_worker)
        self.assertTrue(replay.downstream_states_reset)
        self.assertEqual(replay.fenced_module_count, 4)
        self.assertTrue(replay.all_passed)

    def test_benchmark_reports_positive_throughput_and_bounded_memory(self) -> None:
        bench = self.suite.run_benchmark(total_items=120, batch_count=4)
        self.assertEqual(bench.total_items, 120)
        self.assertEqual(bench.batch_count, 4)
        self.assertGreater(bench.throughput_items_per_sec, 0.0)
        self.assertGreater(bench.p95_batch_ms, 0.0)
        self.assertGreater(bench.peak_memory_kib, 0.0)
        self.assertLess(bench.memory_per_item_bytes, 65536.0)

    def test_benchmark_scales_linearly_without_runaway_memory_growth(self) -> None:
        small = self.suite.run_benchmark(total_items=60, batch_count=3)
        medium = self.suite.run_benchmark(total_items=180, batch_count=6)
        self.assertLess(medium.peak_memory_kib, max(small.peak_memory_kib * 8.0, 2048.0))

    def test_sample_dataset_builder_is_deterministic_across_calls(self) -> None:
        a = self.suite.build_sample_dataset("japanese_maple", count=8, seed=99)
        b = self.suite.build_sample_dataset("japanese_maple", count=8, seed=99)
        self.assertEqual(a, b)


if __name__ == "__main__":
    unittest.main()
