"""Typed contracts for compaction drift monitoring and outlier shard quarantine."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from bonsai_akadama_rank.substrate_cand_slice.contracts import SubstrateMixCandidate


class StalePolicyRevisionError(RuntimeError):
    """Raised when the root-rot risk gate receives a superseded policy revision."""


@dataclass(frozen=True)
class RotRiskConfig:
    """Nursery thresholds governing compaction drift and shard quarantine."""

    max_compaction_drift: float = 0.35
    min_air_porosity_pct: float = 14.0
    quarantine_fines_ratio: float = 0.45
    softmax_temperature: float = 1.0
    quarantine_z_limit: float = 3.5


@dataclass(frozen=True)
class ShardHealthReport:
    """Aeration and compaction health assessment for one nursery shard."""

    source_shard: str
    item_count: int
    mean_air_porosity: float
    mean_fines_pct: float
    compaction_score: float
    is_quarantined: bool
    quarantine_reason: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize shard health report."""
        return {
            "source_shard": self.source_shard,
            "item_count": self.item_count,
            "mean_air_porosity": round(self.mean_air_porosity, 6),
            "mean_fines_pct": round(self.mean_fines_pct, 6),
            "compaction_score": round(self.compaction_score, 6),
            "is_quarantined": self.is_quarantined,
            "quarantine_reason": self.quarantine_reason,
        }


@dataclass(frozen=True)
class RotGateVerdict:
    """Decision emitted by the root-rot drift gate prior to Top-K scoring."""

    revision: int
    species_weights: dict[str, float]
    shard_reports: tuple[ShardHealthReport, ...]
    quarantined_shards: tuple[str, ...]
    admitted_candidates: tuple[SubstrateMixCandidate, ...]
    blocked_lot_count: int
    drift_index: float
    gate_status: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize gate verdict summary without duplicating candidate payloads."""
        return {
            "revision": self.revision,
            "species_weights": dict(self.species_weights),
            "shard_reports": [r.to_dict() for r in self.shard_reports],
            "quarantined_shards": list(self.quarantined_shards),
            "admitted_count": len(self.admitted_candidates),
            "blocked_lot_count": self.blocked_lot_count,
            "drift_index": round(self.drift_index, 6),
            "gate_status": self.gate_status,
        }
