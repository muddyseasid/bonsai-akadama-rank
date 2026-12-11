"""SQLite WAL checkpoint ledger with BEGIN IMMEDIATE concurrency and JSON mirror."""

from __future__ import annotations

import json
import os
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any

from .contracts import (
    CommitOutcome,
    IdempotencyConflictError,
    LedgerSnapshot,
    OptimisticConcurrencyError,
    ReceiptRecord,
    RetractionRecord,
    RevisionNotFoundError,
    RevisionRecord,
)

DEFAULT_GENESIS_WEIGHTS: dict[str, float] = {
    "w_air": 0.34, "w_water": 0.26, "w_ph": -0.18,
    "w_cec": 0.14, "w_granule": 0.12, "bias": 0.05,
}

SCHEMA_DDL: tuple[str, ...] = (
    "CREATE TABLE IF NOT EXISTS ledger_meta (id INTEGER PRIMARY KEY CHECK (id = 1), current_revision INTEGER NOT NULL, current_epoch INTEGER NOT NULL)",
    "CREATE TABLE IF NOT EXISTS bonsai_revisions (revision_id INTEGER PRIMARY KEY, epoch INTEGER NOT NULL, parent_revision INTEGER NOT NULL, batch_key TEXT NOT NULL, payload_digest TEXT NOT NULL, weights_json TEXT NOT NULL, step_index INTEGER NOT NULL, ranking_digest TEXT NOT NULL, status TEXT NOT NULL, created_at_ms INTEGER NOT NULL)",
    "CREATE TABLE IF NOT EXISTS soil_rank_receipts (batch_key TEXT PRIMARY KEY, revision_id INTEGER NOT NULL, payload_digest TEXT NOT NULL, species_group TEXT NOT NULL, item_count INTEGER NOT NULL, result_json TEXT NOT NULL)",
    "CREATE TABLE IF NOT EXISTS retracted_mixes (species_group TEXT NOT NULL, mix_sku TEXT NOT NULL, lot_seq INTEGER NOT NULL, reason TEXT NOT NULL, retracted_at_revision INTEGER NOT NULL, PRIMARY KEY (species_group, mix_sku, lot_seq))",
)


class BonsaiCkptDbService:
    """Manages bonsai substrate ranking revisions, receipts, and retractions."""

    def __init__(
        self,
        db_path: str | Path = ":memory:",
        mirror_path: str | Path | None = None,
        initial_weights: dict[str, float] | None = None,
    ) -> None:
        self._db_path = str(db_path)
        self._mirror_path = Path(mirror_path) if mirror_path is not None else None
        self._lock = threading.RLock()
        if self._db_path != ":memory:":
            Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self._db_path, isolation_level=None, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        cur = self._conn.cursor()
        mode_row = cur.execute("PRAGMA journal_mode=WAL").fetchone()
        cur.execute("PRAGMA synchronous=NORMAL")
        cur.execute("PRAGMA foreign_keys=ON")
        cur.execute("PRAGMA busy_timeout=5000")
        self._journal_mode = str(mode_row[0]).lower() if mode_row is not None else "memory"
        weights = dict(DEFAULT_GENESIS_WEIGHTS if initial_weights is None else initial_weights)
        self._initialize_schema(weights)

    def _initialize_schema(self, genesis_weights: dict[str, float]) -> None:
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("BEGIN IMMEDIATE")
            try:
                for stmt in SCHEMA_DDL:
                    cur.execute(stmt)
                if cur.execute("SELECT 1 FROM ledger_meta WHERE id = 1").fetchone() is None:
                    now_ms = int(time.time() * 1000)
                    w_json = json.dumps(genesis_weights, sort_keys=True)
                    cur.execute("INSERT INTO ledger_meta VALUES (1, 0, 0)")
                    cur.execute(
                        "INSERT INTO bonsai_revisions VALUES (0, 0, 0, '__genesis__', 'genesis', ?, 0, 'genesis', 'COMMITTED', ?)",
                        (w_json, now_ms),
                    )
                cur.execute("COMMIT")
            except Exception:
                if self._conn.in_transaction:
                    cur.execute("ROLLBACK")
                raise
            self._write_atomic_mirror()

    def get_head(self) -> tuple[int, int]:
        with self._lock:
            row = self._conn.execute(
                "SELECT current_revision, current_epoch FROM ledger_meta WHERE id = 1"
            ).fetchone()
            return (int(row["current_revision"]), int(row["current_epoch"]))

    def commit_revision(
        self,
        batch_key: str,
        payload_digest: str,
        species_group: str,
        item_count: int,
        weights_dict: dict[str, float],
        step_index: int,
        ranking_digest: str,
        result_dict: dict[str, Any],
        expected_revision: int,
        expected_epoch: int,
    ) -> CommitOutcome:
        """Atomically commit a new revision or serve an idempotent replay."""
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("BEGIN IMMEDIATE")
            try:
                meta = cur.execute("SELECT current_revision, current_epoch FROM ledger_meta WHERE id = 1").fetchone()
                cur_rev, cur_epoch = int(meta[0]), int(meta[1])
                existing = cur.execute("SELECT * FROM soil_rank_receipts WHERE batch_key = ?", (batch_key,)).fetchone()
                if existing is not None:
                    if str(existing["payload_digest"]) != payload_digest:
                        cur.execute("ROLLBACK")
                        raise IdempotencyConflictError(f"batch_key '{batch_key}' payload digest mismatch")
                    receipt = ReceiptRecord(**dict(existing))
                    cur.execute("COMMIT")
                    return CommitOutcome(receipt.revision_id, cur_epoch, True, receipt)

                if expected_revision != cur_rev or expected_epoch != cur_epoch:
                    cur.execute("ROLLBACK")
                    raise OptimisticConcurrencyError(
                        f"expected ({expected_revision}, {expected_epoch}) but head is ({cur_rev}, {cur_epoch})"
                    )
                max_id = int(cur.execute("SELECT COALESCE(MAX(revision_id), 0) FROM bonsai_revisions").fetchone()[0])
                next_rev, next_epoch = max(cur_rev, max_id) + 1, cur_epoch + 1
                w_json = json.dumps(weights_dict, sort_keys=True)
                r_json = json.dumps(result_dict, sort_keys=True)
                cur.execute(
                    "INSERT INTO bonsai_revisions VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'COMMITTED', ?)",
                    (next_rev, next_epoch, cur_rev, batch_key, payload_digest, w_json, int(step_index), ranking_digest, int(time.time() * 1000)),
                )
                cur.execute(
                    "INSERT INTO soil_rank_receipts VALUES (?, ?, ?, ?, ?, ?)",
                    (batch_key, next_rev, payload_digest, species_group, int(item_count), r_json),
                )
                cur.execute("UPDATE ledger_meta SET current_revision = ?, current_epoch = ? WHERE id = 1", (next_rev, next_epoch))
                cur.execute("COMMIT")
                receipt = ReceiptRecord(batch_key, next_rev, payload_digest, species_group, int(item_count), r_json)
            except Exception:
                if self._conn.in_transaction:
                    cur.execute("ROLLBACK")
                raise
            self._write_atomic_mirror()
            return CommitOutcome(next_rev, next_epoch, False, receipt)

    def record_retraction(
        self,
        species_group: str,
        mix_sku: str,
        lot_seq: int,
        reason: str = "kiln_lot_recalled",
    ) -> RetractionRecord:
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("BEGIN IMMEDIATE")
            try:
                cur_rev = int(cur.execute("SELECT current_revision FROM ledger_meta WHERE id = 1").fetchone()[0])
                cur.execute(
                    "INSERT INTO retracted_mixes VALUES (?, ?, ?, ?, ?) ON CONFLICT(species_group, mix_sku, lot_seq) DO UPDATE SET reason=excluded.reason, retracted_at_revision=excluded.retracted_at_revision",
                    (species_group, mix_sku, int(lot_seq), reason, cur_rev),
                )
                cur.execute("COMMIT")
            except Exception:
                if self._conn.in_transaction:
                    cur.execute("ROLLBACK")
                raise
            self._write_atomic_mirror()
            return RetractionRecord(species_group, mix_sku, int(lot_seq), reason, cur_rev)

    def rollback_to_revision(self, target_revision: int) -> tuple[RevisionRecord, int]:
        """Roll back ledger to target_revision and monotonically advance fencing epoch."""
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("BEGIN IMMEDIATE")
            try:
                target_row = cur.execute(
                    "SELECT * FROM bonsai_revisions WHERE revision_id = ? AND status = 'COMMITTED'",
                    (int(target_revision),),
                ).fetchone()
                if target_row is None:
                    cur.execute("ROLLBACK")
                    raise RevisionNotFoundError(f"committed revision {target_revision} does not exist")
                next_epoch = int(cur.execute("SELECT current_epoch FROM ledger_meta WHERE id = 1").fetchone()[0]) + 1
                cur.execute("UPDATE bonsai_revisions SET status = 'ROLLED_BACK' WHERE revision_id > ?", (int(target_revision),))
                cur.execute("DELETE FROM soil_rank_receipts WHERE revision_id > ?", (int(target_revision),))
                cur.execute("DELETE FROM retracted_mixes WHERE retracted_at_revision > ?", (int(target_revision),))
                cur.execute("UPDATE ledger_meta SET current_revision = ?, current_epoch = ? WHERE id = 1", (int(target_revision), next_epoch))
                cur.execute("COMMIT")
                restored = RevisionRecord(**dict(target_row))
            except Exception:
                if self._conn.in_transaction:
                    cur.execute("ROLLBACK")
                raise
            self._write_atomic_mirror()
            return (restored, next_epoch)

    def retracted_key_set(self) -> set[tuple[str, str, int]]:
        with self._lock:
            rows = self._conn.execute("SELECT species_group, mix_sku, lot_seq FROM retracted_mixes").fetchall()
            return {(str(r[0]), str(r[1]), int(r[2])) for r in rows}

    def snapshot(self) -> LedgerSnapshot:
        with self._lock:
            cur_rev, cur_epoch = self.get_head()
            revs = tuple(RevisionRecord(**dict(r)) for r in self._conn.execute("SELECT * FROM bonsai_revisions ORDER BY revision_id ASC").fetchall())
            rets = tuple(RetractionRecord(**dict(r)) for r in self._conn.execute("SELECT * FROM retracted_mixes ORDER BY species_group, mix_sku, lot_seq").fetchall())
            active = self._conn.execute("SELECT weights_json, step_index FROM bonsai_revisions WHERE revision_id = ?", (cur_rev,)).fetchone()
            weights = {k: float(v) for k, v in json.loads(str(active["weights_json"])).items()}
            return LedgerSnapshot(cur_rev, cur_epoch, self._journal_mode, weights, int(active["step_index"]), revs, rets)

    def _write_atomic_mirror(self) -> None:
        if self._mirror_path is None:
            return
        self._mirror_path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(self.snapshot().to_dict(), indent=2, sort_keys=True).encode("utf-8")
        tmp_path = self._mirror_path.with_suffix(self._mirror_path.suffix + ".tmp")
        fd = os.open(str(tmp_path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
        try:
            os.write(fd, payload)
            os.fsync(fd)
        finally:
            os.close(fd)
        os.replace(str(tmp_path), str(self._mirror_path))

    def close(self) -> None:
        with self._lock:
            self._conn.close()
