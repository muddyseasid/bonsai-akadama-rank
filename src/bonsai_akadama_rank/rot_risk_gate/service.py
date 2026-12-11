"""Shifted-exponential species weighting, shard quarantine, and compaction drift gate."""

from __future__ import annotations

import math
from statistics import median
from typing import Mapping, Sequence

from bonsai_akadama_rank.substrate_cand_slice.contracts import SubstrateMixCandidate

from .contracts import (
    RotGateVerdict,
    RotRiskConfig,
    ShardHealthReport,
    StalePolicyRevisionError,
)


class RotRiskGateService:
    """Guards substrate ranking against compacted shards and root-rot drift."""

    def __init__(self, config: RotRiskConfig | None = None, initial_revision: int = 0) -> None:
        self._config = config or RotRiskConfig()
        self._active_revision = int(initial_revision)
        self._baseline_bins: tuple[float, float, float, float] | None = None
        self._quarantined_history: set[str] = set()

    @property
    def active_revision(self) -> int:
        """Return currently fenced nursery policy revision."""
        return self._active_revision

    @property
    def quarantined_history(self) -> tuple[str, ...]:
        """Return sorted shard names quarantined since last revision reset."""
        return tuple(sorted(self._quarantined_history))

    @property
    def has_baseline(self) -> bool:
        """Return whether a cross-batch porosity baseline has been established."""
        return self._baseline_bins is not None

    def advance_revision(self, new_revision: int) -> None:
        """Advance policy revision after a committed batch."""
        self._active_revision = int(new_revision)

    def fence_and_reset(self, target_revision: int) -> None:
        """Atomically wipe drift baseline and quarantine history on rollback."""
        self._baseline_bins = None
        self._quarantined_history.clear()
        self._active_revision = int(target_revision)

    def shifted_species_weights(
        self,
        species_logits: Mapping[str, float],
        temperature: float | None = None,
    ) -> dict[str, float]:
        """Normalize species urgency logits safely under extreme positive/negative scales."""
        if not species_logits:
            return {}
        temp = self._config.softmax_temperature if temperature is None else float(temperature)
        if temp <= 0.0 or not math.isfinite(temp):
            raise ValueError("softmax temperature must be positive and finite")

        ordered_keys = sorted(species_logits.keys())
        scaled: dict[str, float] = {}
        for key in ordered_keys:
            raw = float(species_logits[key])
            if not math.isfinite(raw):
                raise ValueError(f"non-finite logit for species '{key}'")
            scaled[key] = raw / temp

        max_logit = max(scaled.values())
        shifted_exp = {k: math.exp(scaled[k] - max_logit) for k in ordered_keys}
        denom = math.fsum(shifted_exp[k] for k in ordered_keys)
        return {k: shifted_exp[k] / denom for k in ordered_keys}

    @staticmethod
    def _porosity_histogram(candidates: Sequence[SubstrateMixCandidate]) -> tuple[float, float, float, float]:
        """Compute smoothed 4-bin air-porosity distribution for drift monitoring."""
        counts = [0, 0, 0, 0]
        for cand in candidates:
            air = float(cand.air_porosity_pct)
            if air < 20.0:
                counts[0] += 1
            elif air < 30.0:
                counts[1] += 1
            elif air < 40.0:
                counts[2] += 1
            else:
                counts[3] += 1
        total = max(1, len(candidates))
        eps = 1e-4
        norm = total + 4.0 * eps
        return tuple((c + eps) / norm for c in counts)  # type: ignore[return-value]

    @staticmethod
    def _symmetric_bin_drift(
        baseline: tuple[float, float, float, float],
        current: tuple[float, float, float, float],
    ) -> float:
        """Compute bounded symmetric population shift across porosity bins."""
        total = 0.0
        for p, q in zip(baseline, current):
            total += (q - p) * math.log(q / p)
        return max(0.0, total)

    def evaluate_batch(
        self,
        candidates: Sequence[SubstrateMixCandidate],
        species_logits: Mapping[str, float],
        revision: int | None = None,
    ) -> RotGateVerdict:
        """Assess shard compaction, quarantine outlier shards, and monitor drift."""
        target_rev = self._active_revision if revision is None else int(revision)
        if target_rev != self._active_revision:
            raise StalePolicyRevisionError(
                f"rot gate called at revision {target_rev}, active fence is {self._active_revision}"
            )

        species_weights = self.shifted_species_weights(species_logits)
        sorted_cands = tuple(sorted(candidates, key=lambda c: c.canonical_key()))
        if not sorted_cands:
            return RotGateVerdict(
                revision=target_rev,
                species_weights=species_weights,
                shard_reports=(),
                quarantined_shards=(),
                admitted_candidates=(),
                blocked_lot_count=0,
                drift_index=0.0,
                gate_status="EMPTY_BATCH",
            )

        by_shard: dict[str, list[SubstrateMixCandidate]] = {}
        for cand in sorted_cands:
            by_shard.setdefault(cand.source_shard, []).append(cand)

        shard_means: dict[str, float] = {}
        shard_fines: dict[str, float] = {}
        for shard_name in sorted(by_shard.keys()):
            items = by_shard[shard_name]
            shard_means[shard_name] = math.fsum(c.air_porosity_pct for c in items) / len(items)
            shard_fines[shard_name] = math.fsum(c.fines_dust_pct for c in items) / len(items)

        peer_values = list(shard_means.values())
        peer_med = float(median(peer_values))
        abs_devs = [abs(v - peer_med) for v in peer_values]
        peer_mad = float(median(abs_devs)) if len(peer_values) >= 3 else 0.0

        reports: list[ShardHealthReport] = []
        quarantined: set[str] = set()
        for shard_name in sorted(by_shard.keys()):
            items = by_shard[shard_name]
            mean_air = shard_means[shard_name]
            mean_fines = shard_fines[shard_name]
            compaction_score = max(0.0, (self._config.min_air_porosity_pct - mean_air) / 10.0)
            reason = "healthy"
            is_q = False

            if mean_air < self._config.min_air_porosity_pct:
                is_q = True
                reason = "air_porosity_below_rot_floor"
            elif len(peer_values) >= 3 and peer_mad > 1e-9:
                robust_z = (peer_med - mean_air) / (1.4826 * peer_mad)
                compaction_score = max(compaction_score, robust_z)
                if robust_z > self._config.quarantine_z_limit:
                    is_q = True
                    reason = "peer_compaction_outlier"
            elif len(peer_values) >= 2 and (peer_med - mean_air) > 15.0:
                compaction_score = max(compaction_score, (peer_med - mean_air) / 5.0)
                is_q = True
                reason = "severe_aeration_collapse"

            if is_q:
                quarantined.add(shard_name)
                self._quarantined_history.add(shard_name)

            reports.append(
                ShardHealthReport(
                    source_shard=shard_name,
                    item_count=len(items),
                    mean_air_porosity=mean_air,
                    mean_fines_pct=mean_fines,
                    compaction_score=compaction_score,
                    is_quarantined=is_q,
                    quarantine_reason=reason,
                )
            )

        admitted = tuple(c for c in sorted_cands if c.source_shard not in quarantined)
        blocked_count = len(sorted_cands) - len(admitted)

        hist_source = admitted if admitted else sorted_cands
        current_bins = self._porosity_histogram(hist_source)
        if self._baseline_bins is None:
            self._baseline_bins = current_bins
            drift_index = 0.0
        else:
            drift_index = self._symmetric_bin_drift(self._baseline_bins, current_bins)

        if not admitted:
            status = "ALL_SHARDS_QUARANTINED"
        elif drift_index > self._config.max_compaction_drift:
            status = "DRIFT_ALERT"
        elif quarantined:
            status = "PARTIAL_QUARANTINE"
        else:
            status = "HEALTHY"

        return RotGateVerdict(
            revision=target_rev,
            species_weights=species_weights,
            shard_reports=tuple(reports),
            quarantined_shards=tuple(sorted(quarantined)),
            admitted_candidates=admitted,
            blocked_lot_count=blocked_count,
            drift_index=drift_index,
            gate_status=status,
        )
