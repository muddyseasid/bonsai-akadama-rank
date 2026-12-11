"""Typed contracts for canonical shard folding and Top-K substrate ranking."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Mapping


class StaleMergeRevisionError(RuntimeError):
    """Raised when shard folding or ranking receives a stale revision fence."""


@dataclass(frozen=True)
class RankingWeights:
    """Linear preference weights over standardized bonsai substrate features."""

    w_air: float = 0.34
    w_water: float = 0.26
    w_ph: float = -0.18
    w_cec: float = 0.14
    w_granule: float = 0.12
    bias: float = 0.05

    def as_tuple(self) -> tuple[float, float, float, float, float, float]:
        return (float(self.w_air), float(self.w_water), float(self.w_ph), float(self.w_cec), float(self.w_granule), float(self.bias))

    def to_dict(self) -> dict[str, float]:
        return {k: float(v) for k, v in asdict(self).items()}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> RankingWeights:
        return cls(
            w_air=float(data.get("w_air", 0.34)),
            w_water=float(data.get("w_water", 0.26)),
            w_ph=float(data.get("w_ph", -0.18)),
            w_cec=float(data.get("w_cec", 0.14)),
            w_granule=float(data.get("w_granule", 0.12)),
            bias=float(data.get("bias", 0.05)),
        )


@dataclass(frozen=True)
class ScoredSubstrateItem:
    """High-precision scored substrate mix entry ready for shard folding."""

    canonical_key: tuple[str, str, int]
    species_group: str
    mix_sku: str
    lot_seq: int
    score_dec: str
    score: float
    species_weight: float
    target_relevance: float
    z_features: tuple[float, float, float, float, float]

    def to_dict(self) -> dict[str, Any]:
        return {
            "species_group": self.species_group,
            "mix_sku": self.mix_sku,
            "lot_seq": int(self.lot_seq),
            "score_dec": self.score_dec,
            "score": self.score,
            "species_weight": self.species_weight,
            "target_relevance": self.target_relevance,
        }


@dataclass(frozen=True)
class ShardFoldSnapshot:
    """Summary of active canonical shard fold state."""

    revision: int
    active_count: int
    retracted_count: int
    score_sum_dec: str
    fold_digest: str


@dataclass(frozen=True)
class TopKRankingResult:
    """Deterministic Top-K substrate recommendations with aggregate score checksums."""

    species_group: str
    revision: int
    top_k_items: tuple[ScoredSubstrateItem, ...]
    total_candidates: int
    score_sum_dec: str
    score_mean_dec: str
    ranking_digest: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "species_group": self.species_group,
            "revision": self.revision,
            "top_k_items": [item.to_dict() for item in self.top_k_items],
            "total_candidates": self.total_candidates,
            "score_sum_dec": self.score_sum_dec,
            "score_mean_dec": self.score_mean_dec,
            "ranking_digest": self.ranking_digest,
        }
