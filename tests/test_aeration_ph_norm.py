"""Unit tests for shift-invariant aeration/pH standardization and guards."""

from __future__ import annotations

import math
import unittest
from decimal import Decimal

from bonsai_akadama_rank.aeration_ph_norm import (
    AerationPhNormService,
    StaleNormRevisionError,
)
from bonsai_akadama_rank.substrate_cand_slice import SubstrateMixCandidate


def _cand(sku: str, lot: int, air: float, water: float, ph: float, cec: float) -> SubstrateMixCandidate:
    return SubstrateMixCandidate(
        species_group="black_pine",
        mix_sku=sku,
        lot_seq=lot,
        repot_day=15,
        granule_mm=3.5,
        air_porosity_pct=air,
        water_retention_pct=water,
        substrate_ph=ph,
        cec_meq=cec,
    )


class TestAerationPhNorm(unittest.TestCase):
    """Verify high-offset shift invariance, zero-variance, empty species, and revision fences."""

    def setUp(self) -> None:
        self.svc = AerationPhNormService(initial_revision=0)

    def test_high_offset_shift_invariance_prevents_cancellation(self) -> None:
        base_cands = [
            _cand("A", 1, 28.0, 35.0, 5.8, 16.0),
            _cand("B", 2, 31.5, 38.0, 6.1, 18.5),
            _cand("C", 3, 35.0, 41.0, 6.4, 21.0),
            _cand("D", 4, 39.2, 44.5, 6.7, 23.0),
        ]
        offset = 1_000_000_000.0
        shifted_cands = [
            _cand(c.mix_sku, c.lot_seq, c.air_porosity_pct + offset, c.water_retention_pct + offset, c.substrate_ph + 1e7, c.cec_meq)
            for c in base_cands
        ]
        rep_base = self.svc.normalize_species_batch("black_pine", base_cands, revision=0)
        rep_shift = self.svc.normalize_species_batch("black_pine", shifted_cands, revision=0)

        self.assertEqual(
            rep_base.stats_by_channel["air_porosity_pct"].std_dec,
            rep_shift.stats_by_channel["air_porosity_pct"].std_dec,
        )
        for vb, vs in zip(rep_base.vectors, rep_shift.vectors):
            self.assertAlmostEqual(vb.z_air, vs.z_air, places=10)
            self.assertAlmostEqual(vb.z_water, vs.z_water, places=10)
            self.assertAlmostEqual(vb.z_ph, vs.z_ph, places=10)

    def test_zero_variance_channel_guard_returns_finite_zeros(self) -> None:
        cands = [
            _cand("A", 1, 32.0, 40.0, 6.0, 18.0),
            _cand("B", 2, 32.0, 40.0, 6.0, 18.0),
            _cand("C", 3, 32.0, 40.0, 6.0, 18.0),
        ]
        rep = self.svc.normalize_species_batch("black_pine", cands, revision=0)
        self.assertIn("air_porosity_pct", rep.degenerate_channels)
        for vec in rep.vectors:
            self.assertEqual(vec.z_air, 0.0)
            self.assertTrue(math.isfinite(vec.z_ph))

    def test_empty_species_guard_triggers_cleanly(self) -> None:
        rep = self.svc.normalize_species_batch("satsuki_azalea", (), revision=0)
        self.assertTrue(rep.empty_species_guard_triggered)
        self.assertEqual(rep.vectors, ())
        self.assertEqual(rep.stats_by_channel["substrate_ph"].count, 0)

    def test_single_item_species_marked_degenerate(self) -> None:
        rep = self.svc.normalize_species_batch(
            "black_pine", [_cand("SOLO", 1, 33.0, 36.0, 6.2, 17.0)], revision=0
        )
        self.assertEqual(len(rep.vectors), 1)
        self.assertEqual(rep.vectors[0].z_air, 0.0)
        self.assertTrue(rep.stats_by_channel["air_porosity_pct"].is_degenerate)

    def test_permutation_invariant_channel_statistics(self) -> None:
        cands = [
            _cand("A", 1, 25.0, 32.0, 5.5, 14.0),
            _cand("B", 2, 42.0, 46.0, 6.8, 22.0),
            _cand("C", 3, 33.0, 39.0, 6.1, 18.0),
        ]
        rep1 = self.svc.normalize_species_batch("black_pine", cands, revision=0)
        rep2 = self.svc.normalize_species_batch("black_pine", list(reversed(cands)), revision=0)
        self.assertEqual(rep1.vectors, rep2.vectors)
        self.assertEqual(
            Decimal(rep1.stats_by_channel["air_porosity_pct"].mean_dec),
            Decimal(rep2.stats_by_channel["air_porosity_pct"].mean_dec),
        )

    def test_reset_for_revision_wipes_cache_and_fences_stale_calls(self) -> None:
        self.svc.normalize_species_batch(
            "black_pine", [_cand("A", 1, 30.0, 35.0, 6.0, 18.0)], revision=0
        )
        self.assertEqual(self.svc.cached_species_keys, ("black_pine",))
        self.svc.reset_for_revision(2)
        self.assertEqual(self.svc.cached_species_keys, ())
        with self.assertRaises(StaleNormRevisionError):
            self.svc.normalize_species_batch("black_pine", (), revision=1)


if __name__ == "__main__":
    unittest.main()
