"""Unit tests for SQLite WAL checkpoint ledger, idempotency, retraction, and rollback."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from bonsai_akadama_rank.bonsai_ckpt_db import (
    BonsaiCkptDbService,
    IdempotencyConflictError,
    OptimisticConcurrencyError,
    RevisionNotFoundError,
)


class TestBonsaiCkptDb(unittest.TestCase):
    """Verify WAL journaling, atomic JSON mirror, optimistic concurrency, and rollback."""

    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmpdir.name) / "bonsai.sqlite3"
        self.mirror_path = Path(self._tmpdir.name) / "mirror.json"
        self.db = BonsaiCkptDbService(db_path=self.db_path, mirror_path=self.mirror_path)
        self.weights = {
            "w_air": 0.35,
            "w_water": 0.25,
            "w_ph": -0.18,
            "w_cec": 0.14,
            "w_granule": 0.12,
            "bias": 0.05,
        }

    def tearDown(self) -> None:
        self.db.close()
        self._tmpdir.cleanup()

    def test_wal_mode_enabled_and_atomic_json_mirror_written(self) -> None:
        snap = self.db.snapshot()
        self.assertEqual(snap.journal_mode, "wal")
        self.assertTrue(self.mirror_path.is_file())
        mirrored = json.loads(self.mirror_path.read_text(encoding="utf-8"))
        self.assertEqual(mirrored["current_revision"], 0)

    def test_idempotent_replay_returns_existing_receipt_without_new_revision(self) -> None:
        first = self.db.commit_revision(
            batch_key="k1",
            payload_digest="dig-1",
            species_group="black_pine",
            item_count=5,
            weights_dict=self.weights,
            step_index=1,
            ranking_digest="rank-1",
            result_dict={"ok": True},
            expected_revision=0,
            expected_epoch=0,
        )
        replay = self.db.commit_revision(
            batch_key="k1",
            payload_digest="dig-1",
            species_group="black_pine",
            item_count=5,
            weights_dict=self.weights,
            step_index=1,
            ranking_digest="rank-1",
            result_dict={"ok": True},
            expected_revision=0,
            expected_epoch=0,
        )
        self.assertFalse(first.idempotent_replay)
        self.assertTrue(replay.idempotent_replay)
        self.assertEqual(first.revision_id, replay.revision_id)
        self.assertEqual(self.db.get_head(), (1, 1))

    def test_divergent_payload_with_same_batch_key_raises_conflict(self) -> None:
        self.db.commit_revision(
            batch_key="k1",
            payload_digest="dig-1",
            species_group="black_pine",
            item_count=4,
            weights_dict=self.weights,
            step_index=1,
            ranking_digest="rank-1",
            result_dict={},
            expected_revision=0,
            expected_epoch=0,
        )
        with self.assertRaises(IdempotencyConflictError):
            self.db.commit_revision(
                batch_key="k1",
                payload_digest="dig-mutated",
                species_group="black_pine",
                item_count=4,
                weights_dict=self.weights,
                step_index=2,
                ranking_digest="rank-2",
                result_dict={},
                expected_revision=1,
                expected_epoch=1,
            )

    def test_optimistic_concurrency_rejects_stale_revision_or_epoch(self) -> None:
        self.db.commit_revision(
            batch_key="k1",
            payload_digest="dig-1",
            species_group="black_pine",
            item_count=3,
            weights_dict=self.weights,
            step_index=1,
            ranking_digest="r1",
            result_dict={},
            expected_revision=0,
            expected_epoch=0,
        )
        with self.assertRaises(OptimisticConcurrencyError):
            self.db.commit_revision(
                batch_key="k2",
                payload_digest="dig-2",
                species_group="black_pine",
                item_count=3,
                weights_dict=self.weights,
                step_index=2,
                ranking_digest="r2",
                result_dict={},
                expected_revision=0,
                expected_epoch=0,
            )

    def test_rollback_restores_revision_bumps_epoch_and_cleans_later_retractions(self) -> None:
        o1 = self.db.commit_revision(
            batch_key="k1",
            payload_digest="d1",
            species_group="black_pine",
            item_count=4,
            weights_dict=self.weights,
            step_index=1,
            ranking_digest="r1",
            result_dict={},
            expected_revision=0,
            expected_epoch=0,
        )
        self.db.commit_revision(
            batch_key="k2",
            payload_digest="d2",
            species_group="black_pine",
            item_count=4,
            weights_dict={**self.weights, "w_air": 0.42},
            step_index=2,
            ranking_digest="r2",
            result_dict={},
            expected_revision=o1.revision_id,
            expected_epoch=o1.epoch,
        )
        self.db.record_retraction("black_pine", "AKD-BAD", 7, "recalled_at_rev2")
        self.assertIn(("black_pine", "AKD-BAD", 7), self.db.retracted_key_set())

        restored, new_epoch = self.db.rollback_to_revision(1)
        self.assertEqual(restored.revision_id, 1)
        self.assertEqual(new_epoch, 3)
        self.assertEqual(self.db.get_head(), (1, 3))
        self.assertEqual(self.db.retracted_key_set(), set())

        # Stale caller holding pre-rollback epoch=1 is fenced
        with self.assertRaises(OptimisticConcurrencyError):
            self.db.commit_revision(
                batch_key="k3",
                payload_digest="d3",
                species_group="black_pine",
                item_count=2,
                weights_dict=self.weights,
                step_index=2,
                ranking_digest="r3",
                result_dict={},
                expected_revision=1,
                expected_epoch=1,
            )

    def test_rollback_unknown_revision_raises_not_found(self) -> None:
        with self.assertRaises(RevisionNotFoundError):
            self.db.rollback_to_revision(99)


if __name__ == "__main__":
    unittest.main()
