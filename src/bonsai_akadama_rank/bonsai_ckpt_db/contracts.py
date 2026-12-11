"""Contracts and error types for the bonsai SQLite WAL checkpoint ledger."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


class LedgerError(Exception):
    """Base error for checkpoint ledger operations."""


class OptimisticConcurrencyError(LedgerError):
    """Raised when a caller supplies a stale revision or fencing epoch."""


class IdempotencyConflictError(LedgerError):
    """Raised when an existing batch_key is reused with a divergent payload digest."""


class RevisionNotFoundError(LedgerError):
    """Raised when rollback targets an unknown or inactive revision."""


@dataclass(frozen=True)
class RevisionRecord:
    """Persisted checkpoint row in bonsai_revisions."""

    revision_id: int
    epoch: int
    parent_revision: int
    batch_key: str
    payload_digest: str
    weights_json: str
    step_index: int
    ranking_digest: str
    status: str
    created_at_ms: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ReceiptRecord:
    """Idempotent batch receipt stored in soil_rank_receipts."""

    batch_key: str
    revision_id: int
    payload_digest: str
    species_group: str
    item_count: int
    result_json: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RetractionRecord:
    """Late mix retraction tombstone stored in retracted_mixes."""

    species_group: str
    mix_sku: str
    lot_seq: int
    reason: str
    retracted_at_revision: int

    def canonical_key(self) -> tuple[str, str, int]:
        return (self.species_group, self.mix_sku, int(self.lot_seq))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class CommitOutcome:
    """Outcome returned after committing or replaying a ranking batch."""

    revision_id: int
    epoch: int
    idempotent_replay: bool
    receipt: ReceiptRecord


@dataclass(frozen=True)
class LedgerSnapshot:
    """Point-in-time read view of ledger head, revisions, and retractions."""

    current_revision: int
    current_epoch: int
    journal_mode: str
    active_weights: dict[str, float]
    active_step_index: int
    revisions: tuple[RevisionRecord, ...]
    retractions: tuple[RetractionRecord, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "current_revision": self.current_revision,
            "current_epoch": self.current_epoch,
            "journal_mode": self.journal_mode,
            "active_weights": dict(self.active_weights),
            "active_step_index": self.active_step_index,
            "revisions": [r.to_dict() for r in self.revisions],
            "retractions": [r.to_dict() for r in self.retractions],
        }
