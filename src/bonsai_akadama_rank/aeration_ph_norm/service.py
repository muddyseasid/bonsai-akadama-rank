"""Winsorized-anchor shift-invariant standardization for bonsai soil channels."""

from __future__ import annotations

from decimal import Decimal, localcontext
from typing import Sequence

from bonsai_akadama_rank.substrate_cand_slice.contracts import SubstrateMixCandidate

from .contracts import (
    ChannelAnchorStats,
    NormConfig,
    NormalizedMixVector,
    SpeciesNormReport,
    StaleNormRevisionError,
)

CHANNELS: tuple[str, ...] = (
    "air_porosity_pct",
    "water_retention_pct",
    "substrate_ph",
    "cec_meq",
)


class AerationPhNormService:
    """Standardizes substrate channels with shift-invariant anchored precision."""

    def __init__(self, config: NormConfig | None = None, initial_revision: int = 0) -> None:
        self._config = config or NormConfig()
        self._active_revision = int(initial_revision)
        self._cached_stats: dict[str, dict[str, ChannelAnchorStats]] = {}

    @property
    def active_revision(self) -> int:
        """Return the currently fenced revision."""
        return self._active_revision

    @property
    def cached_species_keys(self) -> tuple[str, ...]:
        """Return sorted species names currently held in baseline cache."""
        return tuple(sorted(self._cached_stats.keys()))

    def advance_revision(self, new_revision: int) -> None:
        """Move active revision forward after a committed ledger update."""
        self._active_revision = int(new_revision)

    def reset_for_revision(self, target_revision: int) -> None:
        """Atomically wipe cached baseline stats and fence at target_revision."""
        self._cached_stats.clear()
        self._active_revision = int(target_revision)

    def _compensated_decimal_sum(self, values: Sequence[Decimal]) -> Decimal:
        """Accumulate Decimal values with two-term residual compensation."""
        with localcontext() as ctx:
            ctx.prec = self._config.decimal_precision
            total = Decimal("0")
            comp = Decimal("0")
            for item in values:
                temp = total + item
                if abs(total) >= abs(item):
                    comp += (total - temp) + item
                else:
                    comp += (item - temp) + total
                total = temp
            return total + comp

    def compute_channel_stats(
        self,
        channel: str,
        raw_values: Sequence[float],
    ) -> ChannelAnchorStats:
        """Compute winsorized-anchor mean and std resilient to large constant offsets."""
        if not raw_values:
            return ChannelAnchorStats(
                channel=channel,
                count=0,
                anchor_dec="0",
                mean_dec="0",
                std_dec="1",
                winsor_low_dec="0",
                winsor_high_dec="0",
                is_degenerate=True,
            )

        with localcontext() as ctx:
            ctx.prec = self._config.decimal_precision
            quant = Decimal("1e-12")
            eps = Decimal(self._config.zero_variance_eps)
            sorted_dec = sorted(Decimal(str(float(v))) for v in raw_values)
            n = len(sorted_dec)
            lo_idx = max(0, min(n - 1, int(self._config.winsor_lower_quantile * (n - 1))))
            hi_idx = max(0, min(n - 1, int(self._config.winsor_upper_quantile * (n - 1))))
            winsor_low = sorted_dec[lo_idx]
            winsor_high = sorted_dec[hi_idx]
            clamped = [
                winsor_low if v < winsor_low else (winsor_high if v > winsor_high else v)
                for v in sorted_dec
            ]
            anchor = clamped[n // 2]

            # Subtract anchor prior to squaring so high-offset series preserve full precision.
            deltas = [v - anchor for v in sorted_dec]
            sum_d = self._compensated_decimal_sum(deltas)
            sum_d2 = self._compensated_decimal_sum([d * d for d in deltas])

            n_dec = Decimal(n)
            mean_delta = sum_d / n_dec
            mean = anchor + mean_delta
            raw_var = (sum_d2 - (sum_d * sum_d) / n_dec) / n_dec
            if raw_var < Decimal("0"):
                raw_var = Decimal("0")
            std = raw_var.sqrt() if raw_var > Decimal("0") else Decimal("0")
            is_degenerate = n <= 1 or std <= eps

            return ChannelAnchorStats(
                channel=channel,
                count=n,
                anchor_dec=str(anchor.quantize(quant)),
                mean_dec=str(mean.quantize(quant)),
                std_dec=str(std.quantize(quant)),
                winsor_low_dec=str(winsor_low.quantize(quant)),
                winsor_high_dec=str(winsor_high.quantize(quant)),
                is_degenerate=is_degenerate,
            )

    def _standardize_scalar(self, raw_value: float, stats: ChannelAnchorStats) -> float:
        """Compute finite standardized z-score using anchored Decimal subtraction."""
        if stats.is_degenerate:
            return 0.0
        with localcontext() as ctx:
            ctx.prec = self._config.decimal_precision
            val = Decimal(str(float(raw_value)))
            anchor = Decimal(stats.anchor_dec)
            mean = Decimal(stats.mean_dec)
            std = Decimal(stats.std_dec)
            eps = Decimal(self._config.zero_variance_eps)
            if std <= eps:
                return 0.0
            # Evaluate ((val - anchor) - (mean - anchor)) / std to keep shifts exact.
            centered = (val - anchor) - (mean - anchor)
            z_dec = (centered / std).quantize(Decimal("1e-12"))
            return float(z_dec)

    def normalize_species_batch(
        self,
        species_group: str,
        candidates: Sequence[SubstrateMixCandidate],
        revision: int | None = None,
    ) -> SpeciesNormReport:
        """Standardize all physical channels for a species in canonical key order."""
        target_rev = self._active_revision if revision is None else int(revision)
        if target_rev != self._active_revision:
            raise StaleNormRevisionError(
                f"norm requested for revision {target_rev}, active fence is {self._active_revision}"
            )

        sorted_cands = tuple(sorted(candidates, key=lambda c: c.canonical_key()))
        if not sorted_cands:
            empty_stats = {
                ch: self.compute_channel_stats(ch, ()) for ch in CHANNELS
            }
            self._cached_stats[species_group] = empty_stats
            return SpeciesNormReport(
                species_group=species_group,
                revision=target_rev,
                stats_by_channel=empty_stats,
                vectors=(),
                empty_species_guard_triggered=True,
                degenerate_channels=CHANNELS,
            )

        stats_map = {
            "air_porosity_pct": self.compute_channel_stats(
                "air_porosity_pct", [c.air_porosity_pct for c in sorted_cands]
            ),
            "water_retention_pct": self.compute_channel_stats(
                "water_retention_pct", [c.water_retention_pct for c in sorted_cands]
            ),
            "substrate_ph": self.compute_channel_stats(
                "substrate_ph", [c.substrate_ph for c in sorted_cands]
            ),
            "cec_meq": self.compute_channel_stats(
                "cec_meq", [c.cec_meq for c in sorted_cands]
            ),
        }
        self._cached_stats[species_group] = stats_map

        vectors: list[NormalizedMixVector] = []
        for cand in sorted_cands:
            vectors.append(
                NormalizedMixVector(
                    canonical_key=cand.canonical_key(),
                    species_group=cand.species_group,
                    mix_sku=cand.mix_sku,
                    lot_seq=cand.lot_seq,
                    z_air=self._standardize_scalar(
                        cand.air_porosity_pct, stats_map["air_porosity_pct"]
                    ),
                    z_water=self._standardize_scalar(
                        cand.water_retention_pct, stats_map["water_retention_pct"]
                    ),
                    z_ph=self._standardize_scalar(
                        cand.substrate_ph, stats_map["substrate_ph"]
                    ),
                    z_cec=self._standardize_scalar(
                        cand.cec_meq, stats_map["cec_meq"]
                    ),
                    granule_mm=float(cand.granule_mm),
                    target_relevance=float(cand.target_relevance),
                    source_shard=cand.source_shard,
                    raw_air_porosity_pct=float(cand.air_porosity_pct),
                    raw_substrate_ph=float(cand.substrate_ph),
                )
            )

        degen = tuple(ch for ch in CHANNELS if stats_map[ch].is_degenerate)
        return SpeciesNormReport(
            species_group=species_group,
            revision=target_rev,
            stats_by_channel=stats_map,
            vectors=tuple(vectors),
            empty_species_guard_triggered=False,
            degenerate_channels=degen,
        )
