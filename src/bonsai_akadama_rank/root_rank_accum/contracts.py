"""Typed contracts for cosine-annealed listwise ranking gradient accumulation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from bonsai_akadama_rank.pot_shard_merge.contracts import RankingWeights


class StaleGradientRevisionError(RuntimeError):
    """Raised when micro-batch staging or commit references a stale revision."""


@dataclass(frozen=True)
class CosineScheduleConfig:
    """Hyperparameters for cosine-decayed listwise preference optimization."""

    base_lr: float = 0.06
    min_lr: float = 0.005
    cycle_steps: int = 16
    max_grad_norm: float = 1.5
    l2_reg: float = 0.001
    decimal_precision: int = 30


@dataclass(frozen=True)
class StagedBufferSummary:
    """Telemetry describing currently staged micro-batch ranking items."""

    revision: int
    staged_count: int
    staged_keys: tuple[tuple[str, str, int], ...]
    step_index: int


@dataclass(frozen=True)
class WeightUpdateSnapshot:
    """Audit record of a committed preference-weight gradient update."""

    revision: int
    step_index: int
    sample_count: int
    learning_rate: float
    raw_grad_norm: float
    clipped_grad_norm: float
    was_clipped: bool
    grad_vector: tuple[float, float, float, float, float, float]
    weights_before: RankingWeights
    weights_after: RankingWeights
    update_digest: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize update snapshot for ledger receipts and API responses."""
        return {
            "revision": self.revision,
            "step_index": self.step_index,
            "sample_count": self.sample_count,
            "learning_rate": self.learning_rate,
            "raw_grad_norm": self.raw_grad_norm,
            "clipped_grad_norm": self.clipped_grad_norm,
            "was_clipped": self.was_clipped,
            "grad_vector": list(self.grad_vector),
            "weights_before": self.weights_before.to_dict(),
            "weights_after": self.weights_after.to_dict(),
            "update_digest": self.update_digest,
        }
