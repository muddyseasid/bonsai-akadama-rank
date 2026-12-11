"""SQLite WAL checkpoint ledger with BEGIN IMMEDIATE concurrency and JSON mirror."""

from __future__ import annotations

import json
import os
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Sequence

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
    "CREATE TABLE IF NOT EXISTS species_weight_state (species_group TEXT NOT NULL, revision_id INTEGER NOT NULL, epoch INTEGER NOT NULL, weights_json TEXT NOT NULL, step_index INTEGER NOT NULL, updated_at_ms INTEGER NOT NULL, PRIMARY KEY (species_group, revision_id))",
    "CREATE TABLE IF NOT EXISTS soil_published_boards (board_id INTEGER PRIMARY KEY AUTOINCREMENT, species_group TEXT NOT NULL, board_version INTEGER NOT NULL, revision_id INTEGER NOT NULL, epoch INTEGER NOT NULL, batch_key TEXT NOT NULL, ranking_digest TEXT NOT NULL, provisional INTEGER NOT NULL, action TEXT NOT NULL, candidate_count INTEGER NOT NULL, valid_count INTEGER NOT NULL, top_k_json TEXT NOT NULL, weights_json TEXT NOT NULL, evidence_digest TEXT NOT NULL, evidence_json TEXT NOT NULL, is_current INTEGER NOT NULL DEFAULT 1, published_at_ms INTEGER NOT NULL)",
    "CREATE INDEX IF NOT EXISTS idx_published_boards_current ON soil_published_boards(species_group, is_current)",
    "CREATE UNIQUE INDEX IF NOT EXISTS uq_published_board_batch ON soil_published_boards(batch_key)",
    "CREATE TABLE IF NOT EXISTS soil_release_decisions (decision_id TEXT PRIMARY KEY, run_id TEXT NOT NULL, species_group TEXT NOT NULL, action TEXT NOT NULL, priority_score REAL NOT NULL, publish_sequence INTEGER, provisional INTEGER NOT NULL, evidence_digest TEXT NOT NULL, payload_json TEXT NOT NULL, created_at_ms INTEGER NOT NULL)",
    "CREATE INDEX IF NOT EXISTS idx_release_decisions_run ON soil_release_decisions(run_id)",
    "CREATE TABLE IF NOT EXISTS recovery_chunk_checkpoints (run_id TEXT NOT NULL, chunk_id TEXT NOT NULL, chunk_digest TEXT NOT NULL, status TEXT NOT NULL, species_groups TEXT NOT NULL, valid_count INTEGER NOT NULL, processed_at_ms INTEGER NOT NULL, PRIMARY KEY (run_id, chunk_id))",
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
                cur.execute(
                    "INSERT INTO species_weight_state VALUES (?, ?, ?, ?, ?, ?)",
                    (species_group, next_rev, next_epoch, w_json, int(step_index), int(time.time() * 1000)),
                )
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
                cur.execute("DELETE FROM species_weight_state WHERE revision_id > ?", (int(target_revision),))
                # Rewind the published-board pointer to the newest board at or before the target.
                cur.execute("UPDATE soil_published_boards SET is_current = 0 WHERE is_current = 1 AND revision_id > ?", (int(target_revision),))
                cur.execute(
                    "UPDATE soil_published_boards SET is_current = 1 WHERE board_id IN ("
                    "SELECT MAX(board_id) FROM soil_published_boards WHERE revision_id <= ? GROUP BY species_group)",
                    (int(target_revision),),
                )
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

    # ------------------------------------------------------- release control ledger
    def latest_species_weight_states(self) -> dict[str, dict[str, Any]]:
        """Return the newest persisted weight/step state for every species."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT s.species_group, s.revision_id, s.epoch, s.weights_json, s.step_index "
                "FROM species_weight_state s JOIN ("
                "SELECT species_group, MAX(revision_id) AS max_rev FROM species_weight_state GROUP BY species_group"
                ") m ON m.species_group = s.species_group AND m.max_rev = s.revision_id"
            ).fetchall()
            return {
                str(r["species_group"]): {
                    "revision_id": int(r["revision_id"]),
                    "epoch": int(r["epoch"]),
                    "weights": {k: float(v) for k, v in json.loads(str(r["weights_json"])).items()},
                    "step_index": int(r["step_index"]),
                }
                for r in rows
            }

    def species_weight_states_at(self, target_revision: int) -> dict[str, dict[str, Any]]:
        """Return the latest per-species weight state at or before a rollback target."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT species_group, revision_id, epoch, weights_json, step_index FROM species_weight_state "
                "WHERE revision_id <= ? AND revision_id IN ("
                "SELECT MAX(revision_id) FROM species_weight_state WHERE revision_id <= ? GROUP BY species_group"
                ")",
                (int(target_revision), int(target_revision)),
            ).fetchall()
            return {
                str(r["species_group"]): {
                    "revision_id": int(r["revision_id"]),
                    "epoch": int(r["epoch"]),
                    "weights": {k: float(v) for k, v in json.loads(str(r["weights_json"])).items()},
                    "step_index": int(r["step_index"]),
                }
                for r in rows
            }

    def insert_published_board(
        self,
        *,
        species_group: str,
        revision_id: int,
        epoch: int,
        batch_key: str,
        ranking_digest: str,
        provisional: bool,
        action: str,
        candidate_count: int,
        valid_count: int,
        top_k: list[dict[str, Any]],
        weights: dict[str, float],
        evidence_digest: str,
        evidence: dict[str, Any],
    ) -> dict[str, Any]:
        """Append a new immutable board version and point the current pointer at it."""
        now_ms = int(time.time() * 1000)
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("BEGIN IMMEDIATE")
            try:
                version_row = cur.execute(
                    "SELECT COALESCE(MAX(board_version), 0) FROM soil_published_boards WHERE species_group = ?",
                    (species_group,),
                ).fetchone()
                board_version = int(version_row[0]) + 1
                cur.execute(
                    "UPDATE soil_published_boards SET is_current = 0 WHERE species_group = ? AND is_current = 1",
                    (species_group,),
                )
                cur.execute(
                    "INSERT INTO soil_published_boards ("
                    "species_group, board_version, revision_id, epoch, batch_key, ranking_digest, provisional, "
                    "action, candidate_count, valid_count, top_k_json, weights_json, evidence_digest, evidence_json, "
                    "is_current, published_at_ms) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,1,?)",
                    (
                        species_group, board_version, int(revision_id), int(epoch), batch_key, ranking_digest,
                        1 if provisional else 0, action, int(candidate_count), int(valid_count),
                        json.dumps(top_k, sort_keys=True, separators=(",", ":")),
                        json.dumps(weights, sort_keys=True), evidence_digest,
                        json.dumps(evidence, sort_keys=True, separators=(",", ":")), now_ms,
                    ),
                )
                board_id = int(cur.lastrowid)
                cur.execute("COMMIT")
            except sqlite3.IntegrityError:
                # Concurrent resume of the same deterministic recovery batch: the
                # unique batch_key index let one winner publish; re-read its board.
                if self._conn.in_transaction:
                    cur.execute("ROLLBACK")
                existing = self.get_published_board(species_group)
                if existing is not None:
                    return existing
                raise
            except Exception:
                if self._conn.in_transaction:
                    cur.execute("ROLLBACK")
                raise
            self._write_atomic_mirror()
        return self.get_published_board(species_group, board_id=board_id)  # type: ignore[return-value]

    def get_published_board(self, species_group: str, board_id: int | None = None) -> dict[str, Any] | None:
        """Fetch the current (or a specific) published board for a species."""
        with self._lock:
            if board_id is not None:
                row = self._conn.execute(
                    "SELECT * FROM soil_published_boards WHERE board_id = ?", (int(board_id),)
                ).fetchone()
            else:
                row = self._conn.execute(
                    "SELECT * FROM soil_published_boards WHERE species_group = ? AND is_current = 1",
                    (species_group,),
                ).fetchone()
            return self._board_row_to_dict(row) if row is not None else None

    def list_published_boards(self) -> tuple[dict[str, Any], ...]:
        """Return all current published boards ordered by species."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM soil_published_boards WHERE is_current = 1 ORDER BY species_group ASC"
            ).fetchall()
            return tuple(self._board_row_to_dict(r) for r in rows)

    @staticmethod
    def _board_row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "board_id": int(row["board_id"]),
            "species_group": str(row["species_group"]),
            "board_version": int(row["board_version"]),
            "revision_id": int(row["revision_id"]),
            "epoch": int(row["epoch"]),
            "batch_key": str(row["batch_key"]),
            "ranking_digest": str(row["ranking_digest"]),
            "provisional": bool(int(row["provisional"])),
            "action": str(row["action"]),
            "candidate_count": int(row["candidate_count"]),
            "valid_count": int(row["valid_count"]),
            "top_k": json.loads(str(row["top_k_json"])),
            "weights": {k: float(v) for k, v in json.loads(str(row["weights_json"])).items()},
            "evidence_digest": str(row["evidence_digest"]),
            "evidence": json.loads(str(row["evidence_json"])),
            "published_at_ms": int(row["published_at_ms"]),
        }

    def insert_release_decision(
        self,
        *,
        decision_id: str,
        run_id: str,
        species_group: str,
        action: str,
        priority_score: float,
        publish_sequence: int | None,
        provisional: bool,
        evidence_digest: str,
        payload: dict[str, Any],
        created_at_ms: int | None = None,
    ) -> bool:
        """Persist an auditable release decision; return False if the id already exists."""
        now_ms = int(time.time() * 1000) if created_at_ms is None else int(created_at_ms)
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("BEGIN IMMEDIATE")
            try:
                cur.execute(
                    "INSERT OR IGNORE INTO soil_release_decisions VALUES (?,?,?,?,?,?,?,?,?,?)",
                    (
                        decision_id, run_id, species_group, action, float(priority_score), publish_sequence,
                        1 if provisional else 0, evidence_digest,
                        json.dumps(payload, sort_keys=True, separators=(",", ":")), now_ms,
                    ),
                )
                inserted = cur.rowcount > 0
                cur.execute("COMMIT")
            except Exception:
                if self._conn.in_transaction:
                    cur.execute("ROLLBACK")
                raise
            self._write_atomic_mirror()
        return inserted

    def list_release_decisions(self, run_id: str | None = None) -> tuple[dict[str, Any], ...]:
        """Return release decision evidence rows, newest run first within insertion order."""
        with self._lock:
            if run_id is None:
                rows = self._conn.execute(
                    "SELECT * FROM soil_release_decisions ORDER BY created_at_ms ASC, decision_id ASC"
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM soil_release_decisions WHERE run_id = ? ORDER BY created_at_ms ASC, decision_id ASC",
                    (run_id,),
                ).fetchall()
            return tuple(
                {
                    "decision_id": str(r["decision_id"]),
                    "run_id": str(r["run_id"]),
                    "species_group": str(r["species_group"]),
                    "action": str(r["action"]),
                    "priority_score": float(r["priority_score"]),
                    "publish_sequence": None if r["publish_sequence"] is None else int(r["publish_sequence"]),
                    "provisional": bool(int(r["provisional"])),
                    "evidence_digest": str(r["evidence_digest"]),
                    "payload": json.loads(str(r["payload_json"])),
                    "created_at_ms": int(r["created_at_ms"]),
                }
                for r in rows
            )

    def upsert_chunk_checkpoint(
        self,
        *,
        run_id: str,
        chunk_id: str,
        chunk_digest: str,
        status: str,
        species_groups: Sequence[str],
        valid_count: int,
    ) -> None:
        """Record durable per-chunk intake progress for interrupted recovery resume."""
        now_ms = int(time.time() * 1000)
        with self._lock:
            self._conn.execute(
                "INSERT INTO recovery_chunk_checkpoints VALUES (?,?,?,?,?,?,?) "
                "ON CONFLICT(run_id, chunk_id) DO UPDATE SET chunk_digest=excluded.chunk_digest, "
                "status=excluded.status, species_groups=excluded.species_groups, "
                "valid_count=excluded.valid_count, processed_at_ms=excluded.processed_at_ms",
                (run_id, chunk_id, chunk_digest, status, ",".join(sorted(species_groups)), int(valid_count), now_ms),
            )

    def get_chunk_checkpoints(self, run_id: str) -> dict[str, dict[str, Any]]:
        """Return persisted chunk checkpoints for a recovery run."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM recovery_chunk_checkpoints WHERE run_id = ?", (run_id,)
            ).fetchall()
            return {
                str(r["chunk_id"]): {
                    "run_id": str(r["run_id"]),
                    "chunk_id": str(r["chunk_id"]),
                    "chunk_digest": str(r["chunk_digest"]),
                    "status": str(r["status"]),
                    "species_groups": tuple(str(r["species_groups"]).split(",")) if r["species_groups"] else (),
                    "valid_count": int(r["valid_count"]),
                    "processed_at_ms": int(r["processed_at_ms"]),
                }
                for r in rows
            }

    def release_evidence_snapshot(self) -> dict[str, Any]:
        """Aggregate boards, decisions, checkpoints, and per-species weights for audits."""
        with self._lock:
            return {
                "published_boards": [b for b in self.list_published_boards()],
                "release_decisions": [d for d in self.list_release_decisions()],
                "species_weights": self.latest_species_weight_states(),
            }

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
