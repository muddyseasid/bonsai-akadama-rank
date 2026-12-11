"""Unit tests for HTTP API dispatcher, ephemeral HTTP server, and CLI subcommands."""

from __future__ import annotations

import contextlib
import io
import json
import threading
import unittest
import urllib.request

from bonsai_akadama_rank.cli import main as cli_main
from bonsai_akadama_rank.http_api import BonsaiApiDispatcher, BonsaiHttpServer
from bonsai_akadama_rank.pipeline import BonsaiRankPipeline


class TestApiAndCli(unittest.TestCase):
    """Verify HTTP route dispatch, ephemeral server smoke test, and CLI workflows."""

    def setUp(self) -> None:
        self.pipeline = BonsaiRankPipeline(db_path=":memory:")
        self.dispatcher = BonsaiApiDispatcher(self.pipeline)
        self.sample_dicts = [
            c.to_dict()
            for c in self.pipeline.parity_suite.build_sample_dataset("black_pine", count=8)
        ]

    def tearDown(self) -> None:
        self.pipeline.close()

    def test_healthz_routes_and_ledger_endpoints(self) -> None:
        st_h, health = self.dispatcher.handle("GET", "/healthz")
        self.assertEqual(st_h, 200)
        self.assertEqual(health["status"], "ok")

        st_r, routes = self.dispatcher.handle("GET", "/routes")
        self.assertEqual(st_r, 200)
        paths = {r["path"] for r in routes["routes"]}
        self.assertIn("/api/v1/soil/recommend", paths)
        self.assertIn("/api/v1/soil/rollback", paths)

        st_l, ledger = self.dispatcher.handle("GET", "/api/v1/soil/ledger")
        self.assertEqual(st_l, 200)
        self.assertEqual(ledger["current_revision"], 0)

    def test_recommend_idempotent_replay_and_conflict_status_codes(self) -> None:
        body = json.dumps(
            {
                "batch_key": "http-batch-1",
                "candidates": self.sample_dicts[:4],
                "query": {"species_group": "black_pine", "cutoff_repot_day": 60, "top_k": 3},
            }
        ).encode("utf-8")
        st1, res1 = self.dispatcher.handle("POST", "/api/v1/soil/recommend", body)
        self.assertEqual(st1, 200)
        self.assertEqual(res1["revision_id"], 1)
        self.assertFalse(res1["idempotent_replay"])

        st2, res2 = self.dispatcher.handle("POST", "/api/v1/soil/recommend", body)
        self.assertEqual(st2, 200)
        self.assertTrue(res2["idempotent_replay"])

        conflict_body = json.dumps(
            {
                "batch_key": "http-batch-1",
                "candidates": self.sample_dicts[4:],
                "query": {"species_group": "black_pine", "cutoff_repot_day": 60, "top_k": 3},
            }
        ).encode("utf-8")
        st3, err = self.dispatcher.handle("POST", "/api/v1/soil/recommend", conflict_body)
        self.assertEqual(st3, 409)
        self.assertEqual(err["error"], "IdempotencyConflictError")

    def test_retract_rollback_and_unknown_revision_handling(self) -> None:
        for idx, chunk in enumerate((self.sample_dicts[:4], self.sample_dicts[4:]), start=1):
            payload = json.dumps(
                {
                    "batch_key": f"b-{idx}",
                    "candidates": chunk,
                    "query": {"species_group": "black_pine", "cutoff_repot_day": 60, "top_k": 3},
                }
            ).encode("utf-8")
            st, _ = self.dispatcher.handle("POST", "/api/v1/soil/recommend", payload)
            self.assertEqual(st, 200)

        top = self.sample_dicts[0]
        st_ret, ret_res = self.dispatcher.handle(
            "POST",
            "/api/v1/soil/retract",
            json.dumps(
                {
                    "species_group": top["species_group"],
                    "mix_sku": top["mix_sku"],
                    "lot_seq": top["lot_seq"],
                }
            ).encode("utf-8"),
        )
        self.assertEqual(st_ret, 200)
        self.assertEqual(ret_res["retraction"]["mix_sku"], top["mix_sku"])

        st_rb, rb_res = self.dispatcher.handle(
            "POST",
            "/api/v1/soil/rollback",
            json.dumps({"target_revision": 1}).encode("utf-8"),
        )
        self.assertEqual(st_rb, 200)
        self.assertEqual(rb_res["rolled_back_to"], 1)
        self.assertEqual(len(rb_res["fenced_modules"]), 4)

        st_404, _ = self.dispatcher.handle(
            "POST",
            "/api/v1/soil/rollback",
            json.dumps({"target_revision": 999}).encode("utf-8"),
        )
        self.assertEqual(st_404, 404)

    def test_parity_endpoint_verifies_six_modes(self) -> None:
        st, payload = self.dispatcher.handle("POST", "/api/v1/soil/parity", b"{}")
        self.assertEqual(st, 200)
        self.assertTrue(payload["all_modes_match"])
        self.assertEqual(len(payload["entries"]), 6)

    def test_ephemeral_port_http_server_smoke(self) -> None:
        server = BonsaiHttpServer(self.pipeline, host="127.0.0.1", port=0)
        host, port = server.server_address
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            with urllib.request.urlopen(f"http://{host}:{port}/healthz", timeout=2.0) as resp:
                self.assertEqual(resp.status, 200)
                data = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(data["status"], "ok")
        finally:
            server.shutdown()
            worker.join(timeout=2.0)

    def test_cli_demo_and_fault_replay_exit_zero_with_valid_json(self) -> None:
        for argv, check_key in (
            (["demo", "--top-k", "3"], "parity_all_modes_match"),
            (["fault-replay"], "all_passed"),
        ):
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = cli_main(argv)
            self.assertEqual(rc, 0)
            parsed = json.loads(buf.getvalue())
            self.assertTrue(parsed[check_key])

    def test_cli_bench_reports_throughput_and_peak_memory(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = cli_main(["bench", "--items", "80", "--batches", "4"])
        self.assertEqual(rc, 0)
        parsed = json.loads(buf.getvalue())
        self.assertEqual(parsed["command"], "bench")
        self.assertGreater(parsed["throughput_items_per_sec"], 0.0)
        self.assertGreater(parsed["peak_memory_kib"], 0.0)


if __name__ == "__main__":
    unittest.main()
