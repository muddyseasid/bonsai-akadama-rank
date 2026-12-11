"""Compensated Decimal(prec=30) canonical fold and deterministic Top-K ranking."""

from __future__ import annotations

import hashlib
import json
from decimal import Decimal, localcontext
from typing import Iterable, Mapping, Sequence

from bonsai_akadama_rank.aeration_ph_norm.contracts import NormalizedMixVector

from .contracts import (
    RankingWeights,
    ScoredSubstrateItem,
    ShardFoldSnapshot,
    StaleMergeRevisionError,
    TopKRankingResult,
)

QUANT_STEP = Decimal("0.000000000001")


class PotShardMergeService:
    """Folds scored substrate candidates deterministically and ranks Top-K mixes."""

    def __init__(self, decimal_precision: int = 30, initial_revision: int = 0) -> None:
        self._prec = max(20, int(decimal_precision))
        self._active_revision = int(initial_revision)
        self._active_items: dict[tuple[str, str, int], ScoredSubstrateItem] = {}
        self._retracted_keys: set[tuple[str, str, int]] = set()

    @property
    def active_revision(self) -> int:
        """Return currently fenced revision."""
        return self._active_revision

    @property
    def active_item_count(self) -> int:
        """Return count of active folded items."""
        return len(self._active_items)

    @property
    def retracted_keys(self) -> frozenset[tuple[str, str, int]]:
        """Return immutable snapshot of retracted canonical keys."""
        return frozenset(self._retracted_keys)

    def advance_revision(self, new_revision: int) -> None:
        """Move merge fence to newly committed revision."""
        self._active_revision = int(new_revision)

    def reset_for_revision(
        self,
        target_revision: int,
        active_retractions: Iterable[tuple[str, str, int]] = (),
    ) -> None:
        """Atomically wipe active shard fold state and sync retractions on rollback."""
        self._active_items.clear()
        self._retracted_keys = set(active_retractions)
        self._active_revision = int(target_revision)

    def _check_revision(self, revision: int | None) -> int:
        target = self._active_revision if revision is None else int(revision)
        if target != self._active_revision:
            raise StaleMergeRevisionError(
                f"shard merge invoked for revision {target}, active fence is {self._active_revision}"
            )
        return target

    def compensated_decimal_sum(self, values: Sequence[Decimal]) -> Decimal:
        """Accumulate Decimal sequence using two-term residual compensation."""
        with localcontext() as ctx:
            ctx.prec = self._prec
            total = Decimal("0")
            comp = Decimal("0")
            for val in values:
                temp = total + val
                if abs(total) >= abs(val):
                    comp += (total - temp) + val
                else:
                    comp += (val - temp) + total
                total = temp
            return (total + comp).quantize(QUANT_STEP)

    def score_vectors(
        self,
        vectors: Sequence[NormalizedMixVector],
        weights: RankingWeights,
        species_weights: Mapping[str, float] | None = None,
        revision: int | None = None,
    ) -> tuple[ScoredSubstrateItem, ...]:
        """Evaluate exact Decimal(prec=30) scores over standardized mix vectors."""
        self._check_revision(revision)
        sorted_vecs = tuple(sorted(vectors, key=lambda v: v.canonical_key))
        w_air, w_water, w_ph, w_cec, w_granule, bias = weights.as_tuple()
        w_decs = (
            Decimal(str(w_air)),
            Decimal(str(w_water)),
            Decimal(str(w_ph)),
            Decimal(str(w_cec)),
            Decimal(str(w_granule)),
            Decimal(str(bias)),
        )
        scored: list[ScoredSubstrateItem] = []
        with localcontext() as ctx:
            ctx.prec = self._prec
            for vec in sorted_vecs:
                feats = vec.feature_tuple()
                terms = [
                    w_decs[0] * Decimal(str(feats[0])),
                    w_decs[1] * Decimal(str(feats[1])),
                    w_decs[2] * Decimal(str(feats[2])),
                    w_decs[3] * Decimal(str(feats[3])),
                    w_decs[4] * Decimal(str(feats[4])),
                    w_decs[5],
                ]
                raw_score = self.compensated_decimal_sum(terms)
                sp_weight = float(
                    1.0 if species_weights is None else species_weights.get(vec.species_group, 1.0)
                )
                weighted_score = (raw_score * Decimal(str(sp_weight))).quantize(QUANT_STEP)
                scored.append(
                    ScoredSubstrateItem(
                        canonical_key=vec.canonical_key,
                        species_group=vec.species_group,
                        mix_sku=vec.mix_sku,
                        lot_seq=vec.lot_seq,
                        score_dec=str(weighted_score),
                        score=float(weighted_score),
                        species_weight=sp_weight,
                        target_relevance=vec.target_relevance,
                        z_features=feats,
                    )
                )
        return tuple(scored)

    def fold_items(
        self,
        items: Iterable[ScoredSubstrateItem],
        revision: int | None = None,
        retracted_keys: Iterable[tuple[str, str, int]] = (),
    ) -> ShardFoldSnapshot:
        """Merge scored candidates associatively into canonical active fold state."""
        target_rev = self._check_revision(revision)
        for key in retracted_keys:
            self._retracted_keys.add(key)
            self._active_items.pop(key, None)

        for item in items:
            if item.canonical_key in self._retracted_keys:
                continue
            self._active_items[item.canonical_key] = item

        return self._build_fold_snapshot(target_rev)

    def merge_partial_shards(
        self,
        shard_item_groups: Sequence[Sequence[ScoredSubstrateItem]],
        revision: int | None = None,
    ) -> ShardFoldSnapshot:
        """Associatively merge independently computed shard groups in canonical order."""
        target_rev = self._check_revision(revision)
        merged: list[ScoredSubstrateItem] = []
        for group in shard_item_groups:
            merged.extend(group)
        merged.sort(key=lambda it: it.canonical_key)
        return self.fold_items(merged, revision=target_rev)

    def retract_mix(
        self,
        canonical_key: tuple[str, str, int],
        revision: int | None = None,
    ) -> ShardFoldSnapshot:
        """Remove a late-recalled substrate mix from active fold state."""
        target_rev = self._check_revision(revision)
        self._retracted_keys.add(canonical_key)
        self._active_items.pop(canonical_key, None)
        return self._build_fold_snapshot(target_rev)

    def rank_top_k(
        self,
        species_group: str,
        top_k: int,
        revision: int | None = None,
    ) -> TopKRankingResult:
        """Produce deterministic tie-broken Top-K recommendations for a species."""
        target_rev = self._check_revision(revision)
        limit = max(1, int(top_k))
        eligible = [
            self._active_items[key]
            for key in sorted(self._active_items.keys())
            if key not in self._retracted_keys
            and (species_group == "*" or self._active_items[key].species_group == species_group)
        ]

        if not eligible:
            empty_digest = hashlib.sha256(f"empty|{species_group}".encode("utf-8")).hexdigest()
            return TopKRankingResult(
                species_group=species_group,
                revision=target_rev,
                top_k_items=(),
                total_candidates=0,
                score_sum_dec="0.000000000000",
                score_mean_dec="0.000000000000",
                ranking_digest=empty_digest,
            )

        score_decimals = [Decimal(item.score_dec) for item in eligible]
        score_sum = self.compensated_decimal_sum(score_decimals)
        with localcontext() as ctx:
            ctx.prec = self._prec
            score_mean = (score_sum / Decimal(len(eligible))).quantize(QUANT_STEP)

        ranked = sorted(
            eligible,
            key=lambda it: (-Decimal(it.score_dec), it.species_group, it.mix_sku, it.lot_seq),
        )
        top_items = tuple(ranked[:limit])

        digest_payload = {
            "species": species_group,
            "sum": str(score_sum),
            "mean": str(score_mean),
            "top": [
                [it.species_group, it.mix_sku, it.lot_seq, it.score_dec]
                for it in top_items
            ],
        }
        digest = hashlib.sha256(
            json.dumps(digest_payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
        ).hexdigest()

        return TopKRankingResult(
            species_group=species_group,
            revision=target_rev,
            top_k_items=top_items,
            total_candidates=len(eligible),
            score_sum_dec=str(score_sum),
            score_mean_dec=str(score_mean),
            ranking_digest=digest,
        )

    def active_items_sorted(self, species_group: str = "*") -> tuple[ScoredSubstrateItem, ...]:
        """Return active folded items in canonical sorted order."""
        return tuple(
            self._active_items[k]
            for k in sorted(self._active_items.keys())
            if species_group == "*" or self._active_items[k].species_group == species_group
        )

    def _build_fold_snapshot(self, revision: int) -> ShardFoldSnapshot:
        """Compute canonical checksum and compensated sum of active items."""
        ordered_keys = sorted(self._active_items.keys())
        score_sum = self.compensated_decimal_sum(
            [Decimal(self._active_items[k].score_dec) for k in ordered_keys]
        )
        payload = [
            [k[0], k[1], k[2], self._active_items[k].score_dec]
            for k in ordered_keys
        ]
        digest = hashlib.sha256(
            json.dumps({"sum": str(score_sum), "items": payload}, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        return ShardFoldSnapshot(
            revision=revision,
            active_count=len(ordered_keys),
            retracted_count=len(self._retracted_keys),
            score_sum_dec=str(score_sum),
            fold_digest=digest,
        )
