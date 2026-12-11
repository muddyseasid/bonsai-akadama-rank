"""Unit tests for candidate akadama mix slicing, masking, and causal cutoff."""

from __future__ import annotations

import math
import unittest

from bonsai_akadama_rank.substrate_cand_slice import (
    SpeciesQuerySpec,
    SubstrateMixCandidate,
    SubstrateSliceService,
)


def _make_cand(
    sku: str,
    lot_seq: int = 1,
    repot_day: int = 20,
    granule_mm: float = 3.2,
    air: float = 34.0,
    water: float = 38.0,
    ph: float = 6.1,
    cec: float = 18.0,
    fines: float = 2.0,
    is_padding: bool = False,
    species: str = "black_pine",
) -> SubstrateMixCandidate:
    return SubstrateMixCandidate(
        species_group=species,
        mix_sku=sku,
        lot_seq=lot_seq,
        repot_day=repot_day,
        granule_mm=granule_mm,
        air_porosity_pct=air,
        water_retention_pct=water,
        substrate_ph=ph,
        cec_meq=cec,
        fines_dust_pct=fines,
        is_padding=is_padding,
    )


class TestSubstrateCandSlice(unittest.TestCase):
    """Verify causal repot-season cutoff, dust/padding masks, and canonical sharding."""

    def setUp(self) -> None:
        self.svc = SubstrateSliceService(default_shard_count=4)
        self.query = SpeciesQuerySpec(
            species_group="black_pine",
            cutoff_repot_day=40,
            min_granule_mm=2.0,
            max_fines_pct=6.0,
            top_k=3,
        )

    def test_causal_repot_season_cutoff_blocks_future_lots(self) -> None:
        cands = [
            _make_cand("AKD-3MM", lot_seq=1, repot_day=35),
            _make_cand("AKD-4MM", lot_seq=2, repot_day=40),
            _make_cand("AKD-FUTURE", lot_seq=3, repot_day=41),
        ]
        sliced = self.svc.slice_candidates(cands, self.query)
        self.assertEqual(sliced.future_cutoff_count, 1)
        self.assertEqual([r.mix_sku for r in sliced.valid_records], ["AKD-3MM", "AKD-4MM"])

    def test_padding_slots_and_non_finite_numerics_are_masked(self) -> None:
        cands = [
            _make_cand("AKD-OK", lot_seq=1),
            _make_cand("AKD-PAD", lot_seq=2, is_padding=True),
            _make_cand("AKD-NAN", lot_seq=3, air=math.nan),
            _make_cand("AKD-INF", lot_seq=4, ph=math.inf),
        ]
        sliced = self.svc.slice_candidates(cands, self.query)
        self.assertEqual(sliced.masked_padding_count, 1)
        self.assertEqual(sliced.non_finite_count, 2)
        self.assertEqual([r.mix_sku for r in sliced.valid_records], ["AKD-OK"])

    def test_crushed_fines_and_undersized_granules_excluded(self) -> None:
        cands = [
            _make_cand("AKD-CLEAN", lot_seq=1, granule_mm=3.0, fines=2.5),
            _make_cand("AKD-DUSTY", lot_seq=2, granule_mm=3.0, fines=11.0),
            _make_cand("AKD-SILT", lot_seq=3, granule_mm=1.2, fines=2.0),
        ]
        sliced = self.svc.slice_candidates(cands, self.query)
        self.assertEqual(sliced.fines_or_sieve_count, 2)
        self.assertEqual(len(sliced.valid_records), 1)
        self.assertEqual(sliced.valid_records[0].mix_sku, "AKD-CLEAN")

    def test_canonical_sharding_is_permutation_invariant(self) -> None:
        cands = [_make_cand(f"AKD-{i}", lot_seq=10 + i) for i in range(8)]
        forward = self.svc.slice_candidates(cands, self.query)
        reversed_s = self.svc.slice_candidates(list(reversed(cands)), self.query)
        self.assertEqual(forward.batch_digest, reversed_s.batch_digest)
        self.assertEqual(forward.shard_buckets, reversed_s.shard_buckets)

    def test_associative_merge_of_micro_slices_matches_full_slice(self) -> None:
        cands = [
            _make_cand(f"AKD-{i}", lot_seq=i, repot_day=20 + i) for i in range(6)
        ] + [_make_cand("PAD", lot_seq=99, is_padding=True)]
        full = self.svc.slice_candidates(cands, self.query)
        micro_chunks = self.svc.partition_micro_batches(cands, batch_size=2)
        micro_slices = [self.svc.slice_candidates(ch, self.query) for ch in micro_chunks]
        merged = self.svc.merge_slices(micro_slices, self.query)
        self.assertEqual(full.batch_digest, merged.batch_digest)
        self.assertEqual(full.valid_records, merged.valid_records)
        self.assertEqual(merged.masked_padding_count, 1)

    def test_species_mismatch_and_roundtrip_serialization(self) -> None:
        pine = _make_cand("AKD-PINE", lot_seq=1, species="black_pine")
        azalea = _make_cand("KAN-AZA", lot_seq=2, species="satsuki_azalea")
        rebuilt = SubstrateMixCandidate.from_dict(pine.to_dict())
        self.assertEqual(rebuilt, pine)
        sliced = self.svc.slice_candidates([pine, azalea], self.query)
        self.assertEqual(len(sliced.valid_records), 1)
        self.assertEqual(sliced.rejected[0].reason, "species_mismatch")


if __name__ == "__main__":
    unittest.main()
