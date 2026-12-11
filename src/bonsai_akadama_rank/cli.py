"""Command-line interface for demo, benchmark, fault-replay, recovery, and HTTP serving."""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any, Sequence

from .http_api import BonsaiHttpServer
from .pipeline import BonsaiRankPipeline, load_defaults
from .soil_parity_suite import SoilParitySuiteService
from .soil_release_control import (
    RecoveryCoordinator,
    ReleasePolicyConfig,
    ReleasePolicyService,
    SpeciesReleaseInput,
    run_incident_walkthrough,
    run_performance_guard,
)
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
    bench_cmd.add_argument(
        "--guard",
        action="store_true",
        help="Also enforce the 1000-item latency/peak-memory baseline budgets (exit 1 on breach)",
    )

    recover_cmd = sub.add_parser(
        "recover",
        help="Resume/interrupt-recover a multi-species batch through the recommend interface with parity and release decisions",
    )
    recover_cmd.add_argument("--manifest", help="Path to a recovery manifest JSON (default: built-in incident scenario)")
    recover_cmd.add_argument(
        "--db-path",
        default=os.environ.get("BONSAI_DB_PATH", ":memory:"),
        help="SQLite ledger file path or :memory:",
    )
    recover_cmd.add_argument("--evidence-dir", help="Directory for release_evidence.jsonl and report artifacts")
    recover_cmd.add_argument("--workers", type=int, default=4, help="Concurrent chunk intake workers")
    recover_cmd.add_argument("--no-parity", action="store_true", help="Skip the six-mode parity cross-check")

    plan_cmd = sub.add_parser(
        "release-plan",
        help="Show the species publish-now/wait decision table and publish ordering with evidence traces",
    )
    plan_cmd.add_argument("--states-json", help="Path to a JSON list of species readiness states")
    plan_cmd.add_argument("--run-id", default="cli-release-plan", help="Decision run identifier")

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


def run_bench(items: int = 400, batches: int = 8, guard: bool = False) -> dict[str, Any]:
    """Run bounded-memory benchmark and return JSON-serializable metrics."""
    suite = SoilParitySuiteService()
    report = suite.run_benchmark(total_items=items, batch_count=batches)
    payload: dict[str, Any] = {"command": "bench", **report.to_dict()}
    if guard:
        payload["guard"] = run_performance_guard().to_dict()
        payload["guard_passed"] = bool(payload["guard"]["passed"])
    return payload


def _demo_release_states() -> list[dict[str, Any]]:
    """Four-species table covering urgent provisional, complete final, wait, and dust retention."""
    return [
        {
            "species_group": "black_pine",
            "valid_count": 16, "raw_canonical_count": 16, "dust_rejected_count": 0,
            "expected_lot_count": 24, "arrived_lot_count": 16, "days_to_repot": 4,
            "has_published_board": False, "parity_verified": True, "top_k": 5,
        },
        {
            "species_group": "satsuki_azalea",
            "valid_count": 16, "raw_canonical_count": 16, "dust_rejected_count": 0,
            "expected_lot_count": 16, "arrived_lot_count": 16, "days_to_repot": 21,
            "has_published_board": False, "parity_verified": True, "top_k": 5,
        },
        {
            "species_group": "japanese_maple",
            "valid_count": 6, "raw_canonical_count": 10, "dust_rejected_count": 1,
            "expected_lot_count": 20, "arrived_lot_count": 10, "days_to_repot": 30,
            "has_published_board": False, "parity_verified": True, "top_k": 5,
        },
        {
            "species_group": "shimpaku_juniper",
            "valid_count": 0, "raw_canonical_count": 6, "dust_rejected_count": 6,
            "all_dust": True, "expected_lot_count": 6, "arrived_lot_count": 6, "days_to_repot": 2,
            "has_published_board": True, "published_board_version": 2,
            "parity_verified": True, "top_k": 5,
        },
    ]


def run_release_plan(states_json: str | None = None, run_id: str = "cli-release-plan") -> dict[str, Any]:
    """Evaluate the species publish-first policy and return decisions plus ordering."""
    if states_json:
        raw = json.loads(Path(states_json).read_text(encoding="utf-8"))
        if not isinstance(raw, list):
            raise ValueError("--states-json must contain a JSON list of species states")
        states = [SpeciesReleaseInput(**{k: v for k, v in item.items() if k in SpeciesReleaseInput.__dataclass_fields__}) for item in raw]
    else:
        states = [SpeciesReleaseInput(**item) for item in _demo_release_states()]
    policy = ReleasePolicyService(ReleasePolicyConfig.from_config(load_defaults().get("release", {})))
    decisions = [policy.evaluate(state, run_id=run_id) for state in states]
    sequenced = policy.order_publish_decisions(decisions)
    seq_map = {d.species_group: d.publish_sequence for d in sequenced}
    from dataclasses import replace

    final = [replace(d, publish_sequence=seq_map.get(d.species_group)) if d.species_group in seq_map else d for d in decisions]
    order = [
        {
            "publish_sequence": d.publish_sequence,
            "species_group": d.species_group,
            "action": d.action,
            "priority_score": d.priority_score,
            "reasons": list(d.reasons),
        }
        for d in sorted((d for d in final if d.publish_sequence is not None), key=lambda d: d.publish_sequence or 0)
    ]
    return {
        "command": "release-plan",
        "run_id": run_id,
        "policy_config": policy.config.to_dict(),
        "publish_order": order,
        "decisions": [d.to_dict() for d in final],
    }


def run_recover(
    manifest_path: str | None = None,
    db_path: str = ":memory:",
    evidence_dir: str | None = None,
    workers: int = 4,
    verify_parity: bool = True,
) -> dict[str, Any]:
    """Run recovery from a manifest file or the built-in incident walkthrough."""
    if manifest_path is None:
        payload = run_incident_walkthrough(evidence_dir=evidence_dir)
        payload["command"] = "recover"
        return payload

    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    if evidence_dir:
        manifest["evidence_path"] = str(Path(evidence_dir) / "release_evidence.jsonl")
    manifest.setdefault("workers", workers)
    pipeline = BonsaiRankPipeline(db_path=db_path)
    try:
        policy = ReleasePolicyService(ReleasePolicyConfig.from_config(pipeline.release_config))
        coordinator = RecoveryCoordinator(pipeline, policy=policy)
        report = coordinator.run_recovery(manifest, verify_parity=verify_parity).to_dict()
        return {"command": "recover", "report": report, "evidence": pipeline.db.release_evidence_snapshot()}
    finally:
        pipeline.close()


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
        payload = run_bench(items=args.items, batches=args.batches, guard=args.guard)
        print(json.dumps(payload, indent=2, sort_keys=True))
        if args.guard and not payload.get("guard_passed", False):
            return 1
        return 0

    if args.command == "recover":
        payload = run_recover(
            manifest_path=args.manifest,
            db_path=args.db_path,
            evidence_dir=args.evidence_dir,
            workers=args.workers,
            verify_parity=not args.no_parity,
        )
        print(json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False))
        if payload.get("command") == "recover" and "report" in payload:
            report = payload["report"]
            return 1 if report.get("status") == "PARTIAL" else 0
        walkthrough_main = payload.get("main", {})
        dust = payload.get("dust_guard", {})
        ok = walkthrough_main.get("all_parity_matched") and walkthrough_main.get("status") != "PARTIAL"
        ok = ok and dust.get("status") != "PARTIAL"
        return 0 if ok else 1

    if args.command == "release-plan":
        payload = run_release_plan(states_json=args.states_json, run_id=args.run_id)
        print(json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False))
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
