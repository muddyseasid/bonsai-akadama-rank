"""Causal repot-season slicing, dusty-fines masking, and canonical sharding."""

from __future__ import annotations

import hashlib
import json
import math
from typing import Iterable, Sequence

from .contracts import (
    RejectedCandidate,
    SlicedBatch,
    SpeciesQuerySpec,
    SubstrateMixCandidate,
)


class SubstrateSliceService:
    """Filters, masks, deduplicates, and canonically shards bonsai substrate mixes."""

    def __init__(self, default_shard_count: int = 4) -> None:
        if default_shard_count < 1:
            raise ValueError("default_shard_count must be >= 1")
        self._default_shard_count = int(default_shard_count)

    @property
    def default_shard_count(self) -> int:
        """Return configured shard partition count."""
        return self._default_shard_count

    @staticmethod
    def canonical_shard_id(
        canonical_key: tuple[str, str, int],
        shard_count: int,
    ) -> int:
        """Assign a deterministic shard index from canonical key bytes."""
        if shard_count < 1:
            raise ValueError("shard_count must be >= 1")
        encoded = f"{canonical_key[0]}|{canonical_key[1]}|{canonical_key[2]}".encode("utf-8")
        digest = hashlib.blake2b(encoded, digest_size=8).digest()
        return int.from_bytes(digest, "big") % shard_count

    @staticmethod
    def _has_all_finite_numerics(candidate: SubstrateMixCandidate) -> bool:
        """Verify every numeric attribute on the candidate is finite."""
        fields = (
            candidate.granule_mm,
            candidate.air_porosity_pct,
            candidate.water_retention_pct,
            candidate.substrate_ph,
            candidate.cec_meq,
            candidate.fines_dust_pct,
            candidate.target_relevance,
        )
        return all(isinstance(v, (int, float)) and math.isfinite(float(v)) for v in fields)

    @staticmethod
    def _record_fingerprint(candidate: SubstrateMixCandidate) -> str:
        """Build deterministic JSON representation for digest calculation."""
        payload = {
            "k": list(candidate.canonical_key()),
            "day": candidate.repot_day,
            "g": f"{candidate.granule_mm:.12g}",
            "a": f"{candidate.air_porosity_pct:.12g}",
            "w": f"{candidate.water_retention_pct:.12g}",
            "p": f"{candidate.substrate_ph:.12g}",
            "c": f"{candidate.cec_meq:.12g}",
            "f": f"{candidate.fines_dust_pct:.12g}",
            "r": f"{candidate.target_relevance:.12g}",
            "s": candidate.source_shard,
        }
        return json.dumps(payload, sort_keys=True, separators=(",", ":"))

    @classmethod
    def compute_batch_digest(
        cls,
        sorted_records: Sequence[SubstrateMixCandidate],
    ) -> str:
        """Hash canonical sorted candidates to produce a batch identity digest."""
        hasher = hashlib.sha256()
        for record in sorted_records:
            hasher.update(cls._record_fingerprint(record).encode("utf-8"))
            hasher.update(b"\n")
        return hasher.hexdigest()

    def slice_candidates(
        self,
        candidates: Iterable[SubstrateMixCandidate],
        query: SpeciesQuerySpec,
        shard_count: int | None = None,
    ) -> SlicedBatch:
        """Apply causal cutoff, mask guards, deduplication, and deterministic sharding."""
        active_shards = self._default_shard_count if shard_count is None else int(shard_count)
        if active_shards < 1:
            raise ValueError("shard_count must be >= 1")

        accepted_map: dict[tuple[str, str, int], SubstrateMixCandidate] = {}
        rejected_list: list[RejectedCandidate] = []
        masked_padding_count = 0
        future_cutoff_count = 0
        non_finite_count = 0
        fines_or_sieve_count = 0

        for cand in candidates:
            key = cand.canonical_key()
            if query.species_group != "*" and cand.species_group != query.species_group:
                rejected_list.append(RejectedCandidate(key, "species_mismatch"))
                continue
            if cand.is_padding:
                masked_padding_count += 1
                rejected_list.append(RejectedCandidate(key, "padding_slot_masked"))
                continue
            if not self._has_all_finite_numerics(cand):
                non_finite_count += 1
                rejected_list.append(RejectedCandidate(key, "non_finite_numeric"))
                continue
            if cand.repot_day > query.cutoff_repot_day:
                future_cutoff_count += 1
                rejected_list.append(RejectedCandidate(key, "future_repot_season"))
                continue
            if cand.fines_dust_pct > query.max_fines_pct:
                fines_or_sieve_count += 1
                rejected_list.append(RejectedCandidate(key, "excess_crushed_fines"))
                continue
            if cand.granule_mm < query.min_granule_mm:
                fines_or_sieve_count += 1
                rejected_list.append(RejectedCandidate(key, "undersized_granule"))
                continue

            existing = accepted_map.get(key)
            if existing is None or self._record_fingerprint(cand) < self._record_fingerprint(existing):
                accepted_map[key] = cand

        sorted_valid = tuple(accepted_map[k] for k in sorted(accepted_map.keys()))
        buckets_mutable: dict[int, list[SubstrateMixCandidate]] = {
            idx: [] for idx in range(active_shards)
        }
        for rec in sorted_valid:
            sid = self.canonical_shard_id(rec.canonical_key(), active_shards)
            buckets_mutable[sid].append(rec)

        shard_buckets = {
            sid: tuple(items) for sid, items in buckets_mutable.items()
        }
        rejected_sorted = tuple(
            sorted(rejected_list, key=lambda item: (item.canonical_key, item.reason))
        )
        digest = self.compute_batch_digest(sorted_valid)

        return SlicedBatch(
            species_group=query.species_group,
            cutoff_repot_day=query.cutoff_repot_day,
            shard_count=active_shards,
            valid_records=sorted_valid,
            shard_buckets=shard_buckets,
            rejected=rejected_sorted,
            masked_padding_count=masked_padding_count,
            future_cutoff_count=future_cutoff_count,
            non_finite_count=non_finite_count,
            fines_or_sieve_count=fines_or_sieve_count,
            batch_digest=digest,
        )

    def merge_slices(
        self,
        slices: Sequence[SlicedBatch],
        query: SpeciesQuerySpec,
        shard_count: int | None = None,
    ) -> SlicedBatch:
        """Associatively merge multiple independently sliced micro-batches."""
        combined: list[SubstrateMixCandidate] = []
        total_pad = 0
        total_future = 0
        total_nan = 0
        total_fines = 0
        prior_rejected: list[RejectedCandidate] = []

        for part in slices:
            combined.extend(part.valid_records)
            total_pad += part.masked_padding_count
            total_future += part.future_cutoff_count
            total_nan += part.non_finite_count
            total_fines += part.fines_or_sieve_count
            prior_rejected.extend(part.rejected)

        merged = self.slice_candidates(combined, query, shard_count=shard_count)
        all_rejected = tuple(
            sorted(
                list(prior_rejected) + list(merged.rejected),
                key=lambda item: (item.canonical_key, item.reason),
            )
        )
        return SlicedBatch(
            species_group=merged.species_group,
            cutoff_repot_day=merged.cutoff_repot_day,
            shard_count=merged.shard_count,
            valid_records=merged.valid_records,
            shard_buckets=merged.shard_buckets,
            rejected=all_rejected,
            masked_padding_count=total_pad + merged.masked_padding_count,
            future_cutoff_count=total_future + merged.future_cutoff_count,
            non_finite_count=total_nan + merged.non_finite_count,
            fines_or_sieve_count=total_fines + merged.fines_or_sieve_count,
            batch_digest=merged.batch_digest,
        )

    def partition_micro_batches(
        self,
        candidates: Sequence[SubstrateMixCandidate],
        batch_size: int,
    ) -> tuple[tuple[SubstrateMixCandidate, ...], ...]:
        """Split a candidate sequence into contiguous micro-batches."""
        if batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        chunks = [
            tuple(candidates[idx : idx + batch_size])
            for idx in range(0, len(candidates), batch_size)
        ]
        return tuple(chunks)
