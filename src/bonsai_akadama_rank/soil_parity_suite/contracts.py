"""Typed contracts for parity auditing, fault replay, and O(N) memory benchmarks."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class ModeParityEntry:
    """Deterministic fingerprint recorded for one batching or sharding topology."""

    mode: str
    ranking_digest: str
    score_sum_dec: str
    top_k_skus: tuple[str, ...]
    updated_weights: dict[str, float]
    grad_norm: float
    matches_reference: bool

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["top_k_skus"] = list(self.top_k_skus)
        return data


@dataclass(frozen=True)
class ParityAuditReport:
    """Aggregated six-mode ranking and gradient invariance report."""

    species_group: str
    reference_mode: str
    all_modes_match: bool
    max_score_diff_dec: str
    max_weight_diff: float
    entries: tuple[ModeParityEntry, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "species_group": self.species_group,
            "reference_mode": self.reference_mode,
            "all_modes_match": self.all_modes_match,
            "max_score_diff_dec": self.max_score_diff_dec,
            "max_weight_diff": self.max_weight_diff,
            "entries": [entry.to_dict() for entry in self.entries],
        }


@dataclass(frozen=True)
class FaultReplayReport:
    """Verification summary covering parity, retraction, idempotency, and rollback."""

    parity_passed: bool
    retraction_removed_sku: bool
    idempotent_replay_ok: bool
    conflict_detected: bool
    rollback_fenced_stale_worker: bool
    downstream_states_reset: bool
    fenced_module_count: int
    all_passed: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class BenchmarkReport:
    """Throughput, latency, and tracemalloc peak memory measurements."""

    total_items: int
    batch_count: int
    batch_size: int
    elapsed_ms: float
    throughput_items_per_sec: float
    p95_batch_ms: float
    peak_memory_kib: float
    memory_per_item_bytes: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_items": self.total_items,
            "batch_count": self.batch_count,
            "batch_size": self.batch_size,
            "elapsed_ms": round(self.elapsed_ms, 3),
            "throughput_items_per_sec": round(self.throughput_items_per_sec, 2),
            "p95_batch_ms": round(self.p95_batch_ms, 3),
            "peak_memory_kib": round(self.peak_memory_kib, 2),
            "memory_per_item_bytes": round(self.memory_per_item_bytes, 2),
        }
