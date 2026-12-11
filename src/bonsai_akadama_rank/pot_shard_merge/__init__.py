"""Canonical shard merge, compensated Decimal fold, and deterministic Top-K ranking."""

from .contracts import (
    RankingWeights,
    ScoredSubstrateItem,
    ShardFoldSnapshot,
    StaleMergeRevisionError,
    TopKRankingResult,
)
from .service import PotShardMergeService

__all__ = [
    "PotShardMergeService",
    "RankingWeights",
    "ScoredSubstrateItem",
    "ShardFoldSnapshot",
    "StaleMergeRevisionError",
    "TopKRankingResult",
]
