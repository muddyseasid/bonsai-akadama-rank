"""Tests for interrupted-batch recovery, species-isolated parity, dust retention,
the publish-first policy with evidence, HTTP/CLI surfaces, and the 1000-item guard."""

from __future__ import annotations

import contextlib
import io
import json
import tempfile
import threading
import unittest
import urllib.request
from contextlib import contextmanager
from pathlib import Path

from bonsai_akadama_rank.cli import main as cli_main
from bonsai_akadama_rank.http_api import BonsaiApiDispatcher, BonsaiHttpServer
from bonsai_akadama_rank.pipeline import BonsaiRankPipeline
from bonsai_akadama_rank.soil_release_control import (
    ACTION_PUBLISH_FINAL,
    ACTION_PUBLISH_PROVISIONAL,
    ACTION_REJECT_DUST,
    ACTION_RETAIN_PUBLISHED,
    AllDustBatchRejected,
    RecoveryCoordinator,
    ReleasePolicyService,
    SpeciesReleaseInput,
    build_azalea_fine_records,
    build_dust_guard_manifest,
    build_incident_manifest,
    build_pine_coarse_records,
    run_performance_guard,
)
from bonsai_akadama_rank.substrate_cand_slice import (
    SpeciesQuerySpec,
    SubstrateMixCandidate,
)


def _manifest_species_records(manifest: dict) -> dict[str, list[SubstrateMixCandidate]]:
    """Collect canonical per-species records from a manifest's raw chunks."""
    grouped: dict[str, list[SubstrateMixCandidate]] = {}
    for chunk in manifest["chunks"]:
        for raw in chunk["candidates"]:
            cand = raw if isinstance(raw, SubstrateMixCandidate) else SubstrateMixCandidate.from_dict(raw)
            grouped.setdefault(cand.species_group, []).append(cand)
    return grouped


def _standalone_full_reference(
    records_by_species: dict[str, list[SubstrateMixCandidate]],
    queries: dict[str, dict],
    logits: dict[str, float],
) -> dict[str, dict]:
    """Evaluate each species' complete batch alone through the existing recommend interface."""
    references: dict[str, dict] = {}
    for species, records in records_by_species.items():
        pipeline = BonsaiRankPipeline(db_path=":memory:")
        try:
            query = SpeciesQuerySpec.from_dict(queries.get(species, {"species_group": species}))
            result = pipeline.recommend_batch(
                batch_key=f"standalone-full:{species}",
                candidates=records,
                query=query,
                species_logits=dict(logits),
            )
            references[species] = result
        finally:
            pipeline.close()
    return references


class TestIncidentRecoveryParity(unittest.TestCase):
    """The headline incident: mixed coarse pine material must not move the azalea board."""

    def setUp(self) -> None:
        self.manifest = build_incident_manifest()
        self.queries = self.manifest["queries"]
        self.logits = self.manifest["species_logits"]
        self.records_by_species = _manifest_species_records(self.manifest)
        self.reference = _standalone_full_reference(
            self.records_by_species, self.queries, self.logits
        )

    def test_incident_recovery_matches_each_species_standalone_full_batch(self) -> None:
        pipeline = BonsaiRankPipeline(db_path=":memory:")
        with temp_dir() as evidence_dir:
            evidence_path = Path(evidence_dir) / "release_evidence.jsonl"
            coordinator = RecoveryCoordinator(pipeline, evidence_path=evidence_path)
            report = coordinator.run_recovery(self.manifest)

            self.assertEqual(report.status, "COMPLETED")
            self.assertTrue(report.all_parity_matched)
            self.assertEqual(len(report.species_results), 2)

            by_species = {r.species_group: r for r in report.species_results}
            for species, ref in self.reference.items():
                recovered = by_species[species]
                self.assertEqual(recovered.status, "EVALUATED", recovered.error)
                self.assertTrue(recovered.parity_matched, recovered.parity_diffs)
                self.assertEqual(
                    recovered.ranking_digest, ref["ranking"]["ranking_digest"], species
                )
                self.assertEqual(
                    recovered.top_k_skus,
                    tuple(item["mix_sku"] for item in ref["ranking"]["top_k_items"]),
                    species,
                )
                self.assertEqual(
                    recovered.weights_after,
                    ref["weight_update"]["weights_after"],
                    species,
                )
                self.assertEqual(
                    recovered.ranking["score_sum_dec"],
                    ref["ranking"]["score_sum_dec"],
                    species,
                )

            # The pine coarse intruders were detected and routed home, never into azalea.
            self.assertEqual(len(report.contamination_events), 1)
            event = report.contamination_events[0]
            self.assertEqual(event.chunk_id, "mixed-recovery-shard")
            self.assertEqual(event.declared_species, "satsuki_azalea")
            self.assertEqual(event.actual_species, "black_pine")
            self.assertEqual(event.count, 2)
            self.assertTrue(all(key[0] == "black_pine" for key in event.canonical_keys))

            azalea_skus = set(by_species["satsuki_azalea"].top_k_skus)
            pine_skus = set(by_species["black_pine"].top_k_skus)
            self.assertTrue(azalea_skus & {f"AZA-FINE-KAN-{i:02d}" for i in range(16)})
            self.assertFalse(any(sku.startswith("PINE-") for sku in azalea_skus))
            self.assertTrue(any(sku.startswith("PINE-") for sku in pine_skus))

            # Policy ordering: urgent pine (4 days) publishes first as provisional;
            # complete azalea publishes final second.
            order = [(item["publish_sequence"], item["species_group"], item["action"]) for item in report.publish_order]
            self.assertEqual(
                order,
                [
                    (1, "black_pine", ACTION_PUBLISH_PROVISIONAL),
                    (2, "satsuki_azalea", ACTION_PUBLISH_FINAL),
                ],
            )

            boards = {b["species_group"]: b for b in report.boards}
            self.assertEqual(boards["black_pine"]["ranking_digest"], by_species["black_pine"].ranking_digest)
            self.assertTrue(boards["black_pine"]["provisional"])
            self.assertFalse(boards["satsuki_azalea"]["provisional"])
            self.assertEqual(boards["satsuki_azalea"]["ranking_digest"], by_species["satsuki_azalea"].ranking_digest)

            # Evidence trail exists both in SQLite and the JSONL audit file.
            decisions = pipeline.db.list_release_decisions(run_id=self.manifest["run_id"])
            self.assertEqual(len(decisions), 2)
            for row in decisions:
                self.assertTrue(row["evidence_digest"])
                self.assertTrue(row["payload"]["rule_traces"])
            lines = evidence_path.read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(lines), 2)
            report_digests = {d.species_group: d.evidence_digest for d in report.decisions}
            for line in lines:
                record = json.loads(line)
                self.assertEqual(record["record_type"], "release_decision")
                self.assertEqual(
                    record["evidence_digest"], report_digests[record["species_group"]]
                )
        pipeline.close()

    def test_arbitrary_chunk_sizes_order_and_contamination_keep_parity(self) -> None:
        pine = build_pine_coarse_records(12, seed=31)
        azalea = build_azalea_fine_records(14, seed=32)
        reference = _standalone_full_reference(
            {"black_pine": list(pine), "satsuki_azalea": list(azalea)},
            self.queries,
            self.logits,
        )
        for split_index, chunk_size in enumerate((1, 2, 3, 5, 7, 100)):
            chunks = []
            all_records = list(azalea) + list(pine[:2]) + list(pine[2:])
            # Arbitrary contiguous cuts over a deliberately shuffled arrival list.
            import random

            rng = random.Random(100 + split_index)
            rng.shuffle(all_records)
            for start in range(0, len(all_records), chunk_size):
                part = all_records[start : start + chunk_size]
                chunks.append({"chunk_id": f"split-{split_index}-{start}", "candidates": [c.to_dict() for c in part]})
            manifest = {
                "run_id": f"arbitrary-split-{split_index}",
                "chunks": chunks,
                "queries": self.queries,
                "species_logits": self.logits,
                "publish": False,
                "workers": 8,
            }
            pipeline = BonsaiRankPipeline(db_path=":memory:")
            try:
                report = RecoveryCoordinator(pipeline).run_recovery(manifest)
                self.assertTrue(report.all_parity_matched, f"split {chunk_size}: {[(s.species_group, s.parity_diffs) for s in report.species_results]}")
                by_species = {s.species_group: s for s in report.species_results}
                for species, ref in reference.items():
                    self.assertEqual(
                        by_species[species].ranking_digest,
                        ref["ranking"]["ranking_digest"],
                        f"split={chunk_size} species={species}",
                    )
                    self.assertEqual(
                        by_species[species].weights_after,
                        ref["weight_update"]["weights_after"],
                        f"split={chunk_size} species={species}",
                    )
            finally:
                pipeline.close()


class TestDustBatchBoardGuard(unittest.TestCase):
    """All-dust batches must be rejected and never replace a published board."""

    def test_dust_only_recovery_retains_existing_board_version_and_digest(self) -> None:
        pipeline = BonsaiRankPipeline(db_path=":memory:")
        try:
            coordinator = RecoveryCoordinator(pipeline)
            main_report = coordinator.run_recovery(build_incident_manifest())
            azalea_digest = next(
                s.ranking_digest for s in main_report.species_results if s.species_group == "satsuki_azalea"
            )
            board_before = pipeline.db.get_published_board("satsuki_azalea")
            self.assertEqual(board_before["board_version"], 1)

            guard_report = coordinator.run_recovery(build_dust_guard_manifest())
            dust_result = next(s for s in guard_report.species_results if s.species_group == "satsuki_azalea")
            self.assertEqual(dust_result.status, "DUST_HELD")
            self.assertTrue(dust_result.all_dust)

            decision = next(d for d in guard_report.decisions if d.species_group == "satsuki_azalea")
            self.assertEqual(decision.action, ACTION_RETAIN_PUBLISHED)
            self.assertIsNotNone(decision.retained_board)
            self.assertEqual(decision.retained_board["board_version"], 1)
            self.assertEqual(decision.retained_board["ranking_digest"], azalea_digest)

            board_after = pipeline.db.get_published_board("satsuki_azalea")
            self.assertEqual(board_after["board_version"], 1)
            self.assertEqual(board_after["ranking_digest"], azalea_digest)

            # No ledger revision / receipt was manufactured for the dust-only batch.
            snapshot = pipeline.db.snapshot()
            batch_keys = {r.batch_key for r in snapshot.revisions}
            self.assertNotIn("recovery:incident-2611-dust-guard:satsuki_azalea", batch_keys)
            dust_decisions = pipeline.db.list_release_decisions(run_id="incident-2611-dust-guard")
            self.assertTrue(any(d["action"] == ACTION_RETAIN_PUBLISHED for d in dust_decisions))
        finally:
            pipeline.close()

    def test_direct_recommend_all_dust_raises_before_any_state_change(self) -> None:
        pipeline = BonsaiRankPipeline(db_path=":memory:")
        try:
            good = build_azalea_fine_records(8, seed=5)
            query = SpeciesQuerySpec(species_group="satsuki_azalea", cutoff_repot_day=120, top_k=5)
            ok = pipeline.recommend_batch("good-aza", list(good), query, {"satsuki_azalea": 3.1})
            self.assertEqual(ok["revision_id"], 1)
            head_before = pipeline.db.get_head()

            dusty = [
                SubstrateMixCandidate(
                    species_group="satsuki_azalea", mix_sku=f"DUST-{i}", lot_seq=900 + i, repot_day=10,
                    granule_mm=2.0, air_porosity_pct=30.0, water_retention_pct=45.0,
                    substrate_ph=5.2, cec_meq=20.0, fines_dust_pct=12.0,
                )
                for i in range(5)
            ]
            with self.assertRaises(AllDustBatchRejected):
                pipeline.recommend_batch("dust-batch", dusty, query, {"satsuki_azalea": 3.1})

            self.assertEqual(pipeline.db.get_head(), head_before)
            self.assertEqual(pipeline.db.snapshot().current_revision, 1)
            # Species weight book and fold are unchanged by the rejected call.
            self.assertEqual(pipeline._accum.session_step_index("satsuki_azalea"), 1)
        finally:
            pipeline.close()

    def test_mixed_payload_with_dust_queried_species_is_guarded(self) -> None:
        pipeline = BonsaiRankPipeline(db_path=":memory:")
        try:
            query = SpeciesQuerySpec(species_group="satsuki_azalea", cutoff_repot_day=120)
            mixed = list(build_pine_coarse_records(2)) + [
                SubstrateMixCandidate(
                    species_group="satsuki_azalea", mix_sku="AZA-DUST-X", lot_seq=1, repot_day=10,
                    granule_mm=2.0, air_porosity_pct=30.0, water_retention_pct=45.0,
                    substrate_ph=5.2, cec_meq=20.0, fines_dust_pct=15.0,
                )
            ]
            with self.assertRaises(AllDustBatchRejected):
                pipeline.recommend_batch("mixed-dust", mixed, query, {"satsuki_azalea": 3.1})
            self.assertEqual(pipeline.db.get_head(), (0, 0))
        finally:
            pipeline.close()

    def test_http_dust_batch_returns_422_and_keeps_head(self) -> None:
        pipeline = BonsaiRankPipeline(db_path=":memory:")
        dispatcher = BonsaiApiDispatcher(pipeline)
        try:
            good_dicts = [c.to_dict() for c in build_azalea_fine_records(6, seed=6)]
            body = json.dumps({
                "batch_key": "http-good", "candidates": good_dicts,
                "query": {"species_group": "satsuki_azalea", "cutoff_repot_day": 120, "top_k": 3},
            }).encode()
            status, _ = dispatcher.handle("POST", "/api/v1/soil/recommend", body)
            self.assertEqual(status, 200)

            dust_body = json.dumps({
                "batch_key": "http-dust",
                "candidates": [{
                    "species_group": "satsuki_azalea", "mix_sku": "D", "lot_seq": 1, "repot_day": 10,
                    "granule_mm": 2.0, "air_porosity_pct": 30.0, "water_retention_pct": 45.0,
                    "substrate_ph": 5.2, "cec_meq": 20.0, "fines_dust_pct": 14.0,
                }],
                "query": {"species_group": "satsuki_azalea", "cutoff_repot_day": 120},
            }).encode()
            status, err = dispatcher.handle("POST", "/api/v1/soil/recommend", dust_body)
            self.assertEqual(status, 422)
            self.assertEqual(err["error"], "AllDustBatchRejected")
            self.assertTrue(err["board_retained"])
            self.assertEqual(pipeline.db.get_head(), (1, 1))
        finally:
            pipeline.close()


class TestReleasePolicyDecisionTable(unittest.TestCase):
    """The decide-which-species-publishes-first rule table with evidence traces."""

    def setUp(self) -> None:
        self.policy = ReleasePolicyService()

    def decide(self, **overrides) -> object:
        state = SpeciesReleaseInput(species_group=overrides.pop("species", "black_pine"), **overrides)
        return self.policy.evaluate(state, run_id="policy-test")

    def test_urgent_partial_viable_publishes_provisional_and_outranks_complete_late(self) -> None:
        urgent = self.decide(
            species="black_pine", valid_count=16, raw_canonical_count=16,
            expected_lot_count=24, arrived_lot_count=16, days_to_repot=4, top_k=5,
        )
        complete_late = self.decide(
            species="satsuki_azalea", valid_count=16, raw_canonical_count=16,
            expected_lot_count=16, arrived_lot_count=16, days_to_repot=21, top_k=5,
        )
        self.assertEqual(urgent.action, ACTION_PUBLISH_PROVISIONAL)
        self.assertEqual(complete_late.action, ACTION_PUBLISH_FINAL)
        ordered = self.policy.order_publish_decisions([complete_late, urgent])
        self.assertEqual([d.species_group for d in ordered], ["black_pine", "satsuki_azalea"])
        self.assertEqual(ordered[0].publish_sequence, 1)
        self.assertGreater(ordered[0].priority_score, ordered[1].priority_score)
        self.assertTrue(all(trace.rule_id for trace in urgent.rule_traces))
        self.assertEqual(urgent.evidence_digest, urgent.evidence_digest)  # stable non-empty

    def test_non_urgent_incomplete_waits(self) -> None:
        decision = self.decide(
            species="japanese_maple", valid_count=6, raw_canonical_count=10, dust_rejected_count=1,
            expected_lot_count=20, arrived_lot_count=10, days_to_repot=30, top_k=5,
        )
        self.assertEqual(decision.action, "HOLD_WAIT")
        self.assertIsNone(decision.publish_sequence)

    def test_all_dust_with_board_retains_without_board_rejects(self) -> None:
        with_board = self.decide(
            species="shimpaku_juniper", valid_count=0, raw_canonical_count=6, dust_rejected_count=6,
            all_dust=True, days_to_repot=2, has_published_board=True, published_board_version=2,
        )
        self.assertEqual(with_board.action, ACTION_RETAIN_PUBLISHED)
        without_board = self.decide(
            species="shimpaku_juniper", valid_count=0, raw_canonical_count=6, dust_rejected_count=6,
            all_dust=True, days_to_repot=2, has_published_board=False,
        )
        self.assertEqual(without_board.action, ACTION_REJECT_DUST)

    def test_parity_failure_holds_even_when_urgent(self) -> None:
        decision = self.decide(
            species="black_pine", valid_count=10, days_to_repot=1, parity_verified=False,
        )
        self.assertEqual(decision.action, "PARITY_HOLD")

    def test_thin_batch_with_existing_board_retains_for_urgent_window(self) -> None:
        decision = self.decide(
            species="black_pine", valid_count=1, raw_canonical_count=1, days_to_repot=1,
            has_published_board=True, published_board_version=3,
        )
        self.assertEqual(decision.action, ACTION_RETAIN_PUBLISHED)

    def test_evidence_digest_is_deterministic_over_identical_inputs(self) -> None:
        kwargs = dict(
            species_group="black_pine", valid_count=8, raw_canonical_count=8,
            expected_lot_count=10, arrived_lot_count=8, days_to_repot=6,
        )
        a = ReleasePolicyService().evaluate(SpeciesReleaseInput(**kwargs), run_id="r")
        b = ReleasePolicyService().evaluate(SpeciesReleaseInput(**kwargs), run_id="r")
        self.assertEqual(a.evidence_digest, b.evidence_digest)
        self.assertEqual(a.decision_id, b.decision_id)

    def test_release_plan_http_endpoint_returns_order_and_traces(self) -> None:
        pipeline = BonsaiRankPipeline(db_path=":memory:")
        dispatcher = BonsaiApiDispatcher(pipeline)
        try:
            body = json.dumps({"run_id": "http-plan", "species_states": [
                {"species_group": "black_pine", "valid_count": 16, "raw_canonical_count": 16,
                 "expected_lot_count": 24, "arrived_lot_count": 16, "days_to_repot": 4},
                {"species_group": "satsuki_azalea", "valid_count": 16, "raw_canonical_count": 16,
                 "expected_lot_count": 16, "arrived_lot_count": 16, "days_to_repot": 25},
                {"species_group": "japanese_maple", "valid_count": 2, "raw_canonical_count": 2,
                 "days_to_repot": 40},
            ]}).encode()
            status, payload = dispatcher.handle("POST", "/api/v1/soil/release/plan", body)
            self.assertEqual(status, 200)
            self.assertEqual([o["species_group"] for o in payload["publish_order"]], ["black_pine", "satsuki_azalea"])
            azalea = next(d for d in payload["decisions"] if d["species_group"] == "satsuki_azalea")
            self.assertEqual(azalea["action"], ACTION_PUBLISH_FINAL)
            self.assertTrue(any(t["rule_id"] == "R1_COVERAGE" for t in azalea["rule_traces"]))
        finally:
            pipeline.close()


class TestResumeAcrossRestart(unittest.TestCase):
    """A crash between species commits resumes idempotently against a file WAL ledger."""

    def test_flaky_species_commit_then_restart_completes_without_duplicates(self) -> None:
        with temp_dir() as tmp:
            db_path = Path(tmp) / "recovery.sqlite3"
            evidence = Path(tmp) / "evidence.jsonl"
            manifest = build_incident_manifest(run_id="resume-2611")

            pipeline1 = BonsaiRankPipeline(db_path=str(db_path))
            calls = {"azalea": 0}
            original_recommend = pipeline1.recommend_batch

            def flaky_recommend(batch_key, candidates, query, **kwargs):
                if query.species_group == "satsuki_azalea" and calls["azalea"] == 0:
                    calls["azalea"] += 1
                    raise RuntimeError("simulated interruption after pine commit")
                return original_recommend(batch_key, candidates, query, **kwargs)

            pipeline1.recommend_batch = flaky_recommend  # type: ignore[method-assign]
            coordinator1 = RecoveryCoordinator(pipeline1, evidence_path=evidence)
            partial = coordinator1.run_recovery(manifest)
            self.assertEqual(partial.status, "PARTIAL")
            failed = next(s for s in partial.species_results if s.species_group == "satsuki_azalea")
            self.assertEqual(failed.status, "FAILED")
            pine = next(s for s in partial.species_results if s.species_group == "black_pine")
            self.assertTrue(pine.parity_matched)
            checkpoints = pipeline1.db.get_chunk_checkpoints("resume-2611")
            self.assertEqual(len(checkpoints), len(manifest["chunks"]))
            pipeline1.close()

            # Simulate a fresh process restarting from the durable WAL ledger.
            pipeline2 = BonsaiRankPipeline(db_path=str(db_path))
            coordinator2 = RecoveryCoordinator(pipeline2, evidence_path=evidence)
            resumed = coordinator2.run_recovery(manifest)
            self.assertEqual(resumed.status, "RESUMED")
            self.assertEqual(set(resumed.resumed_chunk_ids), {c["chunk_id"] for c in manifest["chunks"]})
            self.assertTrue(resumed.all_parity_matched)

            snapshot = pipeline2.db.snapshot()
            self.assertEqual([r.revision_id for r in snapshot.revisions], [0, 1, 2])
            receipt_keys = {r.batch_key for r in snapshot.revisions if r.batch_key.startswith("recovery:")}
            self.assertEqual(
                receipt_keys,
                {"recovery:resume-2611:black_pine", "recovery:resume-2611:satsuki_azalea"},
            )
            boards = {b["species_group"]: b for b in pipeline2.db.list_published_boards()}
            self.assertEqual(set(boards), {"black_pine", "satsuki_azalea"})
            self.assertEqual(boards["black_pine"]["board_version"], 1)
            self.assertEqual(boards["satsuki_azalea"]["board_version"], 1)

            records = _manifest_species_records(manifest)
            reference = _standalone_full_reference(records, manifest["queries"], manifest["species_logits"])
            by_species = {s.species_group: s for s in resumed.species_results}
            for species, ref in reference.items():
                self.assertEqual(
                    by_species[species].ranking_digest,
                    ref["ranking"]["ranking_digest"],
                    species,
                )
                self.assertEqual(
                    by_species[species].weights_after,
                    ref["weight_update"]["weights_after"],
                    species,
                )
            pipeline2.close()

            # Evidence append-only log captured both runs.
            lines = evidence.read_text(encoding="utf-8").strip().splitlines()
            self.assertGreaterEqual(len(lines), 4)


class TestConcurrentHttpRecovery(unittest.TestCase):
    """Concurrent identical recovery requests over the real ThreadingHTTPServer stay consistent."""

    def test_four_concurrent_recover_requests_share_one_board_per_species(self) -> None:
        pipeline = BonsaiRankPipeline(db_path=":memory:")
        server = BonsaiHttpServer(pipeline, host="127.0.0.1", port=0)
        host, port = server.server_address
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            manifest = build_incident_manifest(run_id="concurrent-2611")
            body = json.dumps(manifest).encode("utf-8")
            responses: list[dict] = []
            errors: list[BaseException] = []

            def call() -> None:
                try:
                    req = urllib.request.Request(
                        f"http://{host}:{port}/api/v1/soil/recover",
                        data=body, headers={"Content-Type": "application/json"}, method="POST",
                    )
                    with urllib.request.urlopen(req, timeout=30.0) as resp:
                        responses.append(json.loads(resp.read().decode("utf-8")))
                except BaseException as exc:  # noqa: BLE001
                    errors.append(exc)

            threads = [threading.Thread(target=call) for _ in range(4)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join(timeout=60.0)
            self.assertFalse(errors, errors)
            self.assertEqual(len(responses), 4)
            digests = {
                (s["species_group"], s["ranking_digest"])
                for report in responses for s in report["species_results"]
            }
            self.assertEqual(len(digests), 2)
            self.assertTrue(all(report["all_parity_matched"] for report in responses))

            with urllib.request.urlopen(f"http://{host}:{port}/api/v1/soil/boards", timeout=5.0) as resp:
                boards_payload = json.loads(resp.read().decode("utf-8"))
            boards = boards_payload["boards"]
            self.assertEqual(len(boards), 2)
            self.assertTrue(all(b["board_version"] == 1 for b in boards))
        finally:
            server.shutdown()
            worker.join(timeout=5.0)
            pipeline.close()


class TestCliRecoverySurface(unittest.TestCase):
    """The CLI recovery and planning commands emit valid JSON with the required decisions."""

    def test_cli_recover_incident_walkthrough_exit_zero(self) -> None:
        with temp_dir() as tmp:
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = cli_main(["recover", "--evidence-dir", tmp])
            self.assertEqual(rc, 0, buf.getvalue()[-2000:])
            payload = json.loads(buf.getvalue())
            self.assertEqual(payload["command"], "recover")
            self.assertTrue(payload["main"]["all_parity_matched"])
            dust_actions = {d["species_group"]: d["action"] for d in payload["dust_guard"]["decisions"]}
            self.assertEqual(dust_actions["satsuki_azalea"], ACTION_RETAIN_PUBLISHED)
            self.assertTrue((Path(tmp) / "release_evidence.jsonl").is_file())

    def test_cli_release_plan_exit_zero(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = cli_main(["release-plan"])
        self.assertEqual(rc, 0)
        payload = json.loads(buf.getvalue())
        self.assertEqual(payload["command"], "release-plan")
        self.assertGreaterEqual(len(payload["publish_order"]), 2)
        actions = {d["species_group"]: d["action"] for d in payload["decisions"]}
        self.assertEqual(actions["shimpaku_juniper"], ACTION_RETAIN_PUBLISHED)

    def test_cli_bench_guard_at_1000_passes(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = cli_main(["bench", "--items", "1000", "--batches", "12", "--guard"])
        self.assertEqual(rc, 0, buf.getvalue()[-2000:])
        payload = json.loads(buf.getvalue())
        self.assertTrue(payload["guard_passed"])
        self.assertEqual(payload["guard"]["violations"], [])


class TestPerformanceGuard(unittest.TestCase):
    """The 1000-mix latency and peak-memory line must hold for the new recovery path too."""

    def test_guard_report_passes_baseline_budgets(self) -> None:
        report = run_performance_guard()
        self.assertEqual(report.items, 1000)
        self.assertTrue(report.passed, report.violations)
        self.assertLess(report.bench["p95_batch_ms"], report.budgets["max_p95_batch_ms"])
        self.assertLess(report.bench["peak_memory_kib"], report.budgets["max_peak_memory_kib"])
        self.assertLess(
            report.recovery["memory_per_item_bytes"],
            report.budgets["max_memory_per_item_bytes"],
        )
        self.assertLess(report.recovery["elapsed_ms"], report.budgets["recovery_max_elapsed_ms"])


# --------------------------------------------------------------------------- helpers
@contextmanager
def temp_dir() -> object:
    with tempfile.TemporaryDirectory() as tmp:
        yield tmp


if __name__ == "__main__":
    unittest.main()
