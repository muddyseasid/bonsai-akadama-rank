"""Unit tests for root-rot compaction drift monitor and shifted species softmax."""

from __future__ import annotations

import math
import unittest

from bonsai_akadama_rank.rot_risk_gate import (
    RotRiskConfig,
    RotRiskGateService,
    StalePolicyRevisionError,
)
from bonsai_akadama_rank.substrate_cand_slice import SubstrateMixCandidate


def _lot(sku: str, lot: int, air: float, shard: str) -> SubstrateMixCandidate:
    return SubstrateMixCandidate(
        species_group="black_pine",
        mix_sku=sku,
        lot_seq=lot,
        repot_day=20,
        granule_mm=3.5,
        air_porosity_pct=air,
        water_retention_pct=36.0,
        substrate_ph=6.2,
        cec_meq=17.0,
        fines_dust_pct=2.0,
        source_shard=shard,
    )


class TestRotRiskGate(unittest.TestCase):
    """Verify overflow-safe softmax, compacted shard quarantine, drift, and fencing."""

    def setUp(self) -> None:
        self.svc = RotRiskGateService(
            config=RotRiskConfig(min_air_porosity_pct=15.0, max_compaction_drift=0.25),
            initial_revision=0,
        )

    def test_shifted_softmax_handles_extreme_positive_and_negative_logits(self) -> None:
        high = self.svc.shifted_species_weights({"black_pine": 1500.0, "japanese_maple": 1499.0})
        low = self.svc.shifted_species_weights({"black_pine": -1500.0, "japanese_maple": -1502.0})
        self.assertAlmostEqual(sum(high.values()), 1.0, places=12)
        self.assertAlmostEqual(sum(low.values()), 1.0, places=12)
        self.assertTrue(all(math.isfinite(v) for v in high.values()))
        self.assertTrue(all(math.isfinite(v) for v in low.values()))
        self.assertGreater(high["black_pine"], high["japanese_maple"])

    def test_compacted_mud_shard_is_quarantined_without_poisoning_peers(self) -> None:
        cands = [
            _lot("AKD-E1", 1, 34.0, "nursery-east"),
            _lot("AKD-W1", 2, 36.0, "nursery-west"),
            _lot("AKD-N1", 3, 35.0, "nursery-north"),
            _lot("AKD-MUD", 4, 8.5, "nursery-compacted"),
        ]
        verdict = self.svc.evaluate_batch(cands, {"black_pine": 4.0}, revision=0)
        self.assertEqual(verdict.quarantined_shards, ("nursery-compacted",))
        self.assertEqual(verdict.blocked_lot_count, 1)
        self.assertEqual(verdict.gate_status, "PARTIAL_QUARANTINE")
        self.assertEqual(len(verdict.admitted_candidates), 3)

    def test_cross_batch_compaction_drift_triggers_alert(self) -> None:
        healthy_batch = [_lot(f"H-{i}", i, 42.0, "nursery-east") for i in range(4)]
        shifted_batch = [_lot(f"S-{i}", 10 + i, 18.0, "nursery-east") for i in range(4)]
        v1 = self.svc.evaluate_batch(healthy_batch, {"black_pine": 3.0}, revision=0)
        self.assertEqual(v1.gate_status, "HEALTHY")
        v2 = self.svc.evaluate_batch(shifted_batch, {"black_pine": 3.0}, revision=0)
        self.assertEqual(v2.gate_status, "DRIFT_ALERT")
        self.assertGreater(v2.drift_index, 0.25)

    def test_fence_and_reset_clears_baseline_and_quarantine_history(self) -> None:
        cands = [_lot("H", 1, 35.0, "east"), _lot("BAD", 2, 7.0, "bad-shard")]
        self.svc.evaluate_batch(cands, {"black_pine": 3.0}, revision=0)
        self.assertTrue(self.svc.has_baseline)
        self.assertIn("bad-shard", self.svc.quarantined_history)
        self.svc.fence_and_reset(2)
        self.assertFalse(self.svc.has_baseline)
        self.assertEqual(self.svc.quarantined_history, ())
        with self.assertRaises(StalePolicyRevisionError):
            self.svc.evaluate_batch(cands, {"black_pine": 3.0}, revision=1)

    def test_empty_batch_handled_safely(self) -> None:
        verdict = self.svc.evaluate_batch((), {"black_pine": 2.0}, revision=0)
        self.assertEqual(verdict.gate_status, "EMPTY_BATCH")
        self.assertEqual(verdict.admitted_candidates, ())

    def test_non_finite_logit_rejected_explicitly(self) -> None:
        with self.assertRaises(ValueError):
            self.svc.shifted_species_weights({"black_pine": math.nan})


if __name__ == "__main__":
    unittest.main()
