"""Typed contracts for winsorized-anchor substrate feature standardization."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


class StaleNormRevisionError(RuntimeError):
    """Raised when standardization is invoked against a superseded revision."""


@dataclass(frozen=True)
class NormConfig:
    """Configuration for quantile anchoring and degeneracy guards."""

    winsor_lower_quantile: float = 0.05
    winsor_upper_quantile: float = 0.95
    zero_variance_eps: str = "1e-12"
    decimal_precision: int = 30


@dataclass(frozen=True)
class ChannelAnchorStats:
    """Anchor-centered statistics for a single substrate physical property."""

    channel: str
    count: int
    anchor_dec: str
    mean_dec: str
    std_dec: str
    winsor_low_dec: str
    winsor_high_dec: str
    is_degenerate: bool

    def to_dict(self) -> dict[str, Any]:
        """Serialize channel statistics for telemetry and receipts."""
        return {
            "channel": self.channel,
            "count": self.count,
            "anchor_dec": self.anchor_dec,
            "mean_dec": self.mean_dec,
            "std_dec": self.std_dec,
            "winsor_low_dec": self.winsor_low_dec,
            "winsor_high_dec": self.winsor_high_dec,
            "is_degenerate": self.is_degenerate,
        }


@dataclass(frozen=True)
class NormalizedMixVector:
    """Standardized physical property vector for one bonsai substrate candidate."""

    canonical_key: tuple[str, str, int]
    species_group: str
    mix_sku: str
    lot_seq: int
    z_air: float
    z_water: float
    z_ph: float
    z_cec: float
    granule_mm: float
    target_relevance: float
    source_shard: str
    raw_air_porosity_pct: float
    raw_substrate_ph: float

    def feature_tuple(self) -> tuple[float, float, float, float, float]:
        """Return ordered numeric feature vector for ranking and gradients."""
        return (self.z_air, self.z_water, self.z_ph, self.z_cec, self.granule_mm)


@dataclass(frozen=True)
class SpeciesNormReport:
    """Output of per-species standardization with revision and guard telemetry."""

    species_group: str
    revision: int
    stats_by_channel: dict[str, ChannelAnchorStats]
    vectors: tuple[NormalizedMixVector, ...]
    empty_species_guard_triggered: bool
    degenerate_channels: tuple[str, ...]
