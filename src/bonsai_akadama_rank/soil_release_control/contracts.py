"""Contracts for interrupted-batch recovery, species-isolated release decisions, and evidence."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from typing import Any, Mapping, Sequence

from bonsai_akadama_rank.substrate_cand_slice.contracts import (
    SpeciesQuerySpec,
    SubstrateMixCandidate,
)

# --------------------------------------------------------------------------- actions
ACTION_PUBLISH_FINAL = "PUBLISH_FINAL"
ACTION_PUBLISH_PROVISIONAL = "PUBLISH_PROVISIONAL"
ACTION_HOLD_WAIT = "HOLD_WAIT"
ACTION_PARITY_HOLD = "PARITY_HOLD"
ACTION_RETAIN_PUBLISHED = "RETAIN_PUBLISHED"
ACTION_REJECT_DUST = "REJECT_DUST_BATCH"
ACTION_HOLD_NO_VIABLE = "HOLD_NO_VIABLE"

PUBLISH_ACTIONS = frozenset({ACTION_PUBLISH_FINAL, ACTION_PUBLISH_PROVISIONAL})
RETAIN_ACTIONS = frozenset({ACTION_RETAIN_PUBLISHED})

RUN_COMPLETED = "COMPLETED"
RUN_RESUMED = "RESUMED"
RUN_PARTIAL = "PARTIAL"
RUN_FAILED = "FAILED"

CHUNK_PROCESSED = "PROCESSED"


class AllDustBatchRejected(ValueError):
    """Raised when every sample of a submitted species batch exceeds the dust limit.

    Such a batch must never advance the ledger head or replace a published board;
    the previous board and all in-memory fold/weight state stay untouched.
    """

    def __init__(self, species_group: str, fines_limit: float, sample_count: int) -> None:
        self.species_group = species_group
        self.fines_limit = float(fines_limit)
        self.sample_count = int(sample_count)
        super().__init__(
            f"batch for species '{species_group}' contains {sample_count} sample(s), "
            f"all with fines_dust_pct > {fines_limit}; dust-only batch rejected, "
            "published board retained"
        )


class RecoveryManifestError(ValueError):
    """Raised when a recovery manifest is malformed or internally inconsistent."""


def canonical_evidence_digest(payload: Mapping[str, Any]) -> str:
    """Stable sha256 digest for a decision/evidence payload."""
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def candidate_chunk_digest(candidates: Sequence[SubstrateMixCandidate]) -> str:
    """Digest a chunk's canonical sorted candidate fingerprints."""
    ordered = sorted(candidates, key=lambda c: c.canonical_key())
    hasher = hashlib.sha256()
    for cand in ordered:
        hasher.update(json.dumps(cand.to_dict(), sort_keys=True, separators=(",", ":")).encode("utf-8"))
        hasher.update(b"\n")
    return hasher.hexdigest()


# --------------------------------------------------------------------------- manifest
@dataclass(frozen=True)
class RecoveryChunkInput:
    """One transport chunk recovered from the interrupted intake pipeline."""

    chunk_id: str
    candidates: tuple[SubstrateMixCandidate, ...]
    declared_species: str | None = None
    batch_key: str | None = None

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "RecoveryChunkInput":
        raw_cands = raw.get("candidates", ())
        if not isinstance(raw_cands, (list, tuple)):
            raise RecoveryManifestError("chunk candidates must be a list")
        candidates = tuple(
            item if isinstance(item, SubstrateMixCandidate) else SubstrateMixCandidate.from_dict(item)
            for item in raw_cands
        )
        chunk_id = str(raw.get("chunk_id") or raw.get("id") or "")
        if not chunk_id:
            raise RecoveryManifestError("every recovery chunk requires a non-empty chunk_id")
        declared = raw.get("declared_species") or raw.get("species_group")
        return cls(
            chunk_id=chunk_id,
            candidates=candidates,
            declared_species=str(declared) if declared else None,
            batch_key=None if raw.get("batch_key") is None else str(raw["batch_key"]),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "declared_species": self.declared_species,
            "batch_key": self.batch_key,
            "candidates": [c.to_dict() for c in self.candidates],
        }


@dataclass(frozen=True)
class SpeciesReleaseInput:
    """Policy-facing readiness snapshot for one species at release time."""

    species_group: str
    valid_count: int = 0
    raw_canonical_count: int = 0
    dust_rejected_count: int = 0
    all_dust: bool = False
    contamination_count: int = 0
    expected_lot_count: int | None = None
    arrived_lot_count: int | None = None
    days_to_repot: int | None = None
    has_published_board: bool = False
    published_board_version: int | None = None
    parity_verified: bool = True
    top_k: int = 5

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ReleasePolicyConfig:
    """Thresholds governing the publish-now vs wait decision."""

    urgent_days_to_repot: int = 14
    final_completeness_ratio: float = 0.8
    provisional_completeness_ratio: float = 0.4
    min_valid_for_provisional: int = 3
    max_dust_reject_ratio: float = 0.5
    require_parity_verified: bool = True
    concurrency_workers: int = 4

    @classmethod
    def from_config(cls, release_cfg: Mapping[str, Any] | None) -> "ReleasePolicyConfig":
        cfg = dict(release_cfg or {})
        return cls(
            urgent_days_to_repot=int(cfg.get("urgent_days_to_repot", 14)),
            final_completeness_ratio=float(cfg.get("final_completeness_ratio", 0.8)),
            provisional_completeness_ratio=float(cfg.get("provisional_completeness_ratio", 0.4)),
            min_valid_for_provisional=int(cfg.get("min_valid_for_provisional", 3)),
            max_dust_reject_ratio=float(cfg.get("max_dust_reject_ratio", 0.5)),
            require_parity_verified=bool(cfg.get("require_parity_verified", True)),
            concurrency_workers=max(1, int(cfg.get("concurrency_workers", 4))),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RuleTrace:
    """One evaluated policy rule with its inputs and outcome."""

    rule_id: str
    title: str
    triggered: bool
    detail: str
    values: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ContaminationEvent:
    """A record routed to a species different from the chunk's declared batch."""

    chunk_id: str
    declared_species: str | None
    actual_species: str
    count: int
    canonical_keys: tuple[tuple[str, str, int], ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "declared_species": self.declared_species,
            "actual_species": self.actual_species,
            "count": self.count,
            "canonical_keys": [list(k) for k in self.canonical_keys],
        }


@dataclass(frozen=True)
class ChunkIntakeResult:
    """Concurrent intake outcome for one recovered chunk."""

    chunk_id: str
    chunk_digest: str
    declared_species: str | None
    candidate_count: int
    valid_count: int
    resumed_from_checkpoint: bool
    species_groups: tuple[str, ...]
    contamination: tuple[ContaminationEvent, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "chunk_digest": self.chunk_digest,
            "declared_species": self.declared_species,
            "candidate_count": self.candidate_count,
            "valid_count": self.valid_count,
            "resumed_from_checkpoint": self.resumed_from_checkpoint,
            "species_groups": list(self.species_groups),
            "contamination": [e.to_dict() for e in self.contamination],
        }


@dataclass(frozen=True)
class SpeciesRecoveryResult:
    """Authoritative per-species recovery evaluation against the existing interface."""

    species_group: str
    status: str  # EVALUATED | DUST_HELD | FAILED
    batch_key: str | None
    revision_id: int | None
    epoch: int | None
    run_id: str
    assembled_count: int
    valid_count: int
    dust_rejected_count: int
    all_dust: bool
    contamination_count: int
    parity_matched: bool
    parity_all_modes: bool
    parity_diffs: dict[str, Any]
    ranking_digest: str | None
    top_k_skus: tuple[str, ...]
    weights_after: dict[str, float] | None
    ranking: dict[str, Any] | None
    weight_update: dict[str, Any] | None
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "species_group": self.species_group,
            "status": self.status,
            "batch_key": self.batch_key,
            "revision_id": self.revision_id,
            "epoch": self.epoch,
            "run_id": self.run_id,
            "assembled_count": self.assembled_count,
            "valid_count": self.valid_count,
            "dust_rejected_count": self.dust_rejected_count,
            "all_dust": self.all_dust,
            "contamination_count": self.contamination_count,
            "parity_matched": self.parity_matched,
            "parity_all_modes": self.parity_all_modes,
            "parity_diffs": self.parity_diffs,
            "ranking_digest": self.ranking_digest,
            "top_k_skus": list(self.top_k_skus),
            "weights_after": self.weights_after,
            "ranking": self.ranking,
            "weight_update": self.weight_update,
            "error": self.error,
        }


@dataclass(frozen=True)
class SpeciesReleaseDecision:
    """The auditable publish/hold decision for one species."""

    decision_id: str
    run_id: str
    species_group: str
    action: str
    priority_score: float
    publish_sequence: int | None
    provisional: bool
    reasons: tuple[str, ...]
    rule_traces: tuple[RuleTrace, ...]
    input_snapshot: dict[str, Any]
    evidence_digest: str
    created_at_ms: int
    board: dict[str, Any] | None = None
    retained_board: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "decision_id": self.decision_id,
            "run_id": self.run_id,
            "species_group": self.species_group,
            "action": self.action,
            "priority_score": round(float(self.priority_score), 6),
            "publish_sequence": self.publish_sequence,
            "provisional": self.provisional,
            "reasons": list(self.reasons),
            "rule_traces": [t.to_dict() for t in self.rule_traces],
            "input_snapshot": self.input_snapshot,
            "evidence_digest": self.evidence_digest,
            "created_at_ms": self.created_at_ms,
            "board": self.board,
            "retained_board": self.retained_board,
        }


@dataclass(frozen=True)
class RecoveryReport:
    """Full recovery + release decision report for one run."""

    run_id: str
    status: str
    chunk_count: int
    processed_chunk_ids: tuple[str, ...]
    resumed_chunk_ids: tuple[str, ...]
    contamination_events: tuple[ContaminationEvent, ...]
    species_results: tuple[SpeciesRecoveryResult, ...]
    decisions: tuple[SpeciesReleaseDecision, ...]
    publish_order: tuple[dict[str, Any], ...]
    all_parity_matched: bool
    boards: tuple[dict[str, Any], ...]
    evidence_path: str | None = None
    report_path: str | None = None
    generated_at_ms: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "status": self.status,
            "chunk_count": self.chunk_count,
            "processed_chunk_ids": list(self.processed_chunk_ids),
            "resumed_chunk_ids": list(self.resumed_chunk_ids),
            "contamination_events": [e.to_dict() for e in self.contamination_events],
            "species_results": [s.to_dict() for s in self.species_results],
            "decisions": [d.to_dict() for d in self.decisions],
            "publish_order": [dict(item) for item in self.publish_order],
            "all_parity_matched": self.all_parity_matched,
            "boards": [dict(b) for b in self.boards],
            "evidence_path": self.evidence_path,
            "report_path": self.report_path,
            "generated_at_ms": self.generated_at_ms,
        }


@dataclass(frozen=True)
class PerfGuardReport:
    """1000-item latency/memory guard result against the recorded baseline budgets."""

    items: int
    batches: int
    bench: dict[str, Any]
    recovery: dict[str, Any]
    budgets: dict[str, float]
    violations: tuple[str, ...]
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "items": self.items,
            "batches": self.batches,
            "bench": self.bench,
            "recovery": self.recovery,
            "budgets": dict(self.budgets),
            "violations": list(self.violations),
            "passed": self.passed,
        }


def query_from_dict(raw: Mapping[str, Any] | SpeciesQuerySpec, fallback_species: str) -> SpeciesQuerySpec:
    """Normalize a query mapping/spec, defaulting the species when omitted."""
    if isinstance(raw, SpeciesQuerySpec):
        return raw
    data = dict(raw)
    data.setdefault("species_group", fallback_species)
    return SpeciesQuerySpec.from_dict(data)
