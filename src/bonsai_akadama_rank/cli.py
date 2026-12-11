"""Command-line interface for demo, benchmark, fault-replay, and HTTP serving."""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any, Sequence

from .http_api import BonsaiHttpServer
from .pipeline import BonsaiRankPipeline
from .soil_parity_suite import SoilParitySuiteService
from .substrate_cand_slice import SpeciesQuerySpec


def build_parser() -> argparse.ArgumentParser:
    """Construct top-level CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="bonsai_akadama_rank",
        description="Bonsai akadama substrate-mix Top-K ranking and micro-batch gradient engine",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    demo_cmd = sub.add_parser(
        "demo",
        help="Run end-to-end recommendation, retraction, parity audit, and rollback walkthrough",
    )
    demo_cmd.add_argument("--species", default="black_pine", help="Target bonsai species group")
    demo_cmd.add_argument("--top-k", type=int, default=4, help="Number of top mixes to return")

    bench_cmd = sub.add_parser(
        "bench",
        help="Run O(N) bounded-memory tracemalloc and latency benchmark",
    )
    bench_cmd.add_argument("--items", type=int, default=400, help="Total candidate mixes")
    bench_cmd.add_argument("--batches", type=int, default=8, help="Number of micro-batches")

    sub.add_parser(
        "fault-replay",
        help="Replay six-mode parity, retraction, idempotency, conflict, and rollback fencing",
    )

    serve_cmd = sub.add_parser(
        "serve",
        help="Start the stdlib HTTP JSON API server",
    )
    serve_cmd.add_argument("--host", default="127.0.0.1", help="Bind host address")
    serve_cmd.add_argument("--port", type=int, default=8000, help="Bind port number")
    serve_cmd.add_argument(
        "--db-path",
        default=os.environ.get("BONSAI_DB_PATH", ":memory:"),
        help="SQLite ledger file path or :memory:",
    )
    serve_cmd.add_argument(
        "--mirror-path",
        default=os.environ.get("BONSAI_MIRROR_PATH"),
        help="Optional atomic JSON mirror output path",
    )
    return parser


def run_demo(species: str = "black_pine", top_k: int = 4) -> dict[str, Any]:
    """Execute a deterministic end-to-end demonstration over a temporary WAL ledger."""
    with tempfile.TemporaryDirectory() as tmpdir:
        db_file = Path(tmpdir) / "demo_bonsai.sqlite3"
        mirror_file = Path(tmpdir) / "demo_mirror.json"
        pipeline = BonsaiRankPipeline(db_path=db_file, mirror_path=mirror_file)
        try:
            dataset = pipeline.parity_suite.build_sample_dataset(species, count=12)
            query = SpeciesQuerySpec(
                species_group=species,
                cutoff_repot_day=60,
                top_k=max(1, int(top_k)),
            )
            batch1 = pipeline.recommend_batch("demo-spring-01", dataset[:6], query)
            batch2 = pipeline.recommend_batch("demo-spring-02", dataset[6:], query)

            top_sku = batch2["ranking"]["top_k_items"][0]
            retraction = pipeline.retract_mix(
                species_group=top_sku["species_group"],
                mix_sku=top_sku["mix_sku"],
                lot_seq=top_sku["lot_seq"],
                reason="demo_kiln_lot_recall",
                top_k=query.top_k,
            )
            parity = pipeline.run_parity_audit(candidates=dataset, query=query)
            rollback = pipeline.rollback_version(1)
            ledger = pipeline.ledger_snapshot()
            return {
                "command": "demo",
                "species_group": species,
                "batch1_revision": batch1["revision_id"],
                "batch2_revision": batch2["revision_id"],
                "retracted_sku": top_sku["mix_sku"],
                "parity_all_modes_match": parity["all_modes_match"],
                "rollback": rollback,
                "final_ledger_head": {
                    "current_revision": ledger["current_revision"],
                    "current_epoch": ledger["current_epoch"],
                    "journal_mode": ledger["journal_mode"],
                },
                "mirror_written": mirror_file.is_file(),
                "retraction_active_fold_count": retraction["active_fold_count"],
            }
        finally:
            pipeline.close()


def run_bench(items: int = 400, batches: int = 8) -> dict[str, Any]:
    """Run bounded-memory benchmark and return JSON-serializable metrics."""
    suite = SoilParitySuiteService()
    report = suite.run_benchmark(total_items=items, batch_count=batches)
    return {"command": "bench", **report.to_dict()}


def run_fault_replay() -> dict[str, Any]:
    """Execute six-mode parity and rollback fault-replay suite."""
    suite = SoilParitySuiteService()
    report = suite.run_fault_replay()
    return {"command": "fault-replay", **report.to_dict()}


def main(argv: Sequence[str] | None = None) -> int:
    """Parse CLI arguments, execute subcommand, and return process exit code."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.command == "demo":
        payload = run_demo(species=args.species, top_k=args.top_k)
        print(json.dumps(payload, indent=2, sort_keys=True))
        return 0 if payload["parity_all_modes_match"] else 1

    if args.command == "bench":
        payload = run_bench(items=args.items, batches=args.batches)
        print(json.dumps(payload, indent=2, sort_keys=True))
        return 0

    if args.command == "fault-replay":
        payload = run_fault_replay()
        print(json.dumps(payload, indent=2, sort_keys=True))
        return 0 if payload["all_passed"] else 1

    if args.command == "serve":
        pipeline = BonsaiRankPipeline(
            db_path=args.db_path,
            mirror_path=args.mirror_path,
        )
        server = BonsaiHttpServer(pipeline, host=args.host, port=args.port)
        bound_host, bound_port = server.server_address
        sys.stderr.write(
            f"bonsai_akadama_rank listening on http://{bound_host}:{bound_port}\n"
        )
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.shutdown()
            pipeline.close()
        return 0

    return 2
