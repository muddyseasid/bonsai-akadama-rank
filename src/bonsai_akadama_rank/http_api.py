"""Pure stdlib HTTP JSON API dispatcher and ThreadingHTTPServer wrapper."""

from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, urlparse

from .bonsai_ckpt_db import (
    IdempotencyConflictError,
    OptimisticConcurrencyError,
    RevisionNotFoundError,
)
from .pipeline import BonsaiRankPipeline
from .soil_release_control.contracts import AllDustBatchRejected
from .substrate_cand_slice import SpeciesQuerySpec, SubstrateMixCandidate

ROUTE_MANIFEST: tuple[dict[str, str], ...] = (
    {"method": "GET", "path": "/healthz", "summary": "Service health and active revision head"},
    {"method": "GET", "path": "/routes", "summary": "List available HTTP endpoints"},
    {"method": "POST", "path": "/api/v1/soil/recommend", "summary": "Rank substrate mixes and commit batch"},
    {"method": "GET", "path": "/api/v1/soil/ledger", "summary": "Inspect WAL revisions, weights, and retractions"},
    {"method": "POST", "path": "/api/v1/soil/retract", "summary": "Retract a late-recalled substrate mix lot"},
    {"method": "POST", "path": "/api/v1/soil/rollback", "summary": "Roll back revision and fence downstream state"},
    {"method": "POST", "path": "/api/v1/soil/parity", "summary": "Run six-mode batch invariance parity audit"},
    {"method": "POST", "path": "/api/v1/soil/recover", "summary": "Concurrent resume/recovery with per-species full-batch parity and release decisions"},
    {"method": "POST", "path": "/api/v1/soil/release/plan", "summary": "Decide which species boards publish first with rule traces"},
    {"method": "GET", "path": "/api/v1/soil/boards", "summary": "List current published species boards and versions"},
    {"method": "GET", "path": "/api/v1/soil/release/decisions", "summary": "List persisted release decision evidence (optional ?run_id=)"},
)


class BonsaiApiDispatcher:
    """Socket-free HTTP route dispatcher for direct unit testing and server binding."""

    def __init__(self, pipeline: BonsaiRankPipeline) -> None:
        self._pipeline = pipeline

    @staticmethod
    def _parse_json_body(body: bytes) -> dict[str, Any]:
        if not body or not body.strip():
            return {}
        try:
            decoded = json.loads(body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"invalid JSON request body: {exc}") from exc
        if not isinstance(decoded, dict):
            raise ValueError("JSON body must be an object")
        return decoded

    def handle(self, method: str, raw_path: str, body: bytes = b"") -> tuple[int, dict[str, Any]]:
        """Dispatch an HTTP request and return (status_code, response_dict)."""
        verb = method.upper()
        parsed_url = urlparse(raw_path)
        path = parsed_url.path.rstrip("/") or "/"

        try:
            if verb == "GET" and path == "/healthz":
                return (200, self._pipeline.health())
            if verb == "GET" and path == "/routes":
                return (200, {"routes": list(ROUTE_MANIFEST)})
            if verb == "GET" and path == "/api/v1/soil/ledger":
                return (200, self._pipeline.ledger_snapshot())
            if verb == "GET" and path == "/api/v1/soil/boards":
                return (200, {"boards": [b for b in self._pipeline.db.list_published_boards()]})
            if verb == "GET" and path == "/api/v1/soil/release/decisions":
                run_id = parse_qs(parsed_url.query).get("run_id", [None])[0]
                decisions = self._pipeline.db.list_release_decisions(run_id=run_id)
                return (200, {"decisions": list(decisions), "count": len(decisions)})
            if verb == "POST" and path == "/api/v1/soil/recommend":
                payload = self._parse_json_body(body)
                return self._handle_recommend(payload)
            if verb == "POST" and path == "/api/v1/soil/retract":
                payload = self._parse_json_body(body)
                return self._handle_retract(payload)
            if verb == "POST" and path == "/api/v1/soil/rollback":
                payload = self._parse_json_body(body)
                return self._handle_rollback(payload)
            if verb == "POST" and path == "/api/v1/soil/parity":
                payload = self._parse_json_body(body)
                return self._handle_parity(payload)
            if verb == "POST" and path == "/api/v1/soil/recover":
                payload = self._parse_json_body(body)
                return self._handle_recover(payload)
            if verb == "POST" and path == "/api/v1/soil/release/plan":
                payload = self._parse_json_body(body)
                return self._handle_release_plan(payload)
            return (404, {"error": "not_found", "path": path, "method": verb})
        except AllDustBatchRejected as exc:
            return (422, {
                "error": type(exc).__name__,
                "message": str(exc),
                "species_group": exc.species_group,
                "fines_limit_pct": exc.fines_limit,
                "sample_count": exc.sample_count,
                "board_retained": True,
            })
        except (IdempotencyConflictError, OptimisticConcurrencyError) as exc:
            return (409, {"error": type(exc).__name__, "message": str(exc)})
        except RevisionNotFoundError as exc:
            return (404, {"error": "RevisionNotFoundError", "message": str(exc)})
        except (KeyError, TypeError, ValueError) as exc:
            return (400, {"error": "BadRequest", "message": str(exc)})

    def _handle_recommend(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        batch_key = str(payload["batch_key"])
        raw_cands = payload.get("candidates")
        if not isinstance(raw_cands, list):
            raise ValueError("candidates must be a list of substrate mix objects")
        candidates = [SubstrateMixCandidate.from_dict(item) for item in raw_cands]
        query_raw = payload.get("query", {})
        if not isinstance(query_raw, dict):
            raise ValueError("query must be an object")
        query = SpeciesQuerySpec.from_dict(query_raw)
        logits = payload.get("species_logits")
        exp_rev = payload.get("expected_revision")
        exp_epoch = payload.get("expected_epoch")
        result = self._pipeline.recommend_batch(
            batch_key=batch_key,
            candidates=candidates,
            query=query,
            species_logits=logits,
            expected_revision=exp_rev,
            expected_epoch=exp_epoch,
        )
        return (200, result)

    def _handle_retract(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        species_group = str(payload["species_group"])
        mix_sku = str(payload["mix_sku"])
        lot_seq = int(payload["lot_seq"])
        reason = str(payload.get("reason", "kiln_lot_recalled"))
        top_k = int(payload.get("top_k", 5))
        result = self._pipeline.retract_mix(
            species_group=species_group,
            mix_sku=mix_sku,
            lot_seq=lot_seq,
            reason=reason,
            top_k=top_k,
        )
        return (200, result)

    def _handle_rollback(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        target_revision = int(payload["target_revision"])
        result = self._pipeline.rollback_version(target_revision)
        return (200, result)

    def _handle_parity(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        raw_cands = payload.get("candidates")
        candidates = (
            [SubstrateMixCandidate.from_dict(item) for item in raw_cands]
            if isinstance(raw_cands, list) and raw_cands
            else None
        )
        query_raw = payload.get("query")
        query = SpeciesQuerySpec.from_dict(query_raw) if isinstance(query_raw, dict) else None
        logits = payload.get("species_logits")
        result = self._pipeline.run_parity_audit(
            candidates=candidates,
            query=query,
            species_logits=logits,
        )
        return (200, result)

    def _handle_recover(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        if not isinstance(payload, dict) or not payload.get("chunks"):
            raise ValueError("recover payload must contain a non-empty 'chunks' list")
        verify_parity = bool(payload.get("verify_parity", True))
        result = self._pipeline.run_recovery(payload, verify_parity=verify_parity)
        # The run was processed and evidence was recorded; partial species failures are
        # carried in the report body (status == "PARTIAL", per-species error/parity diffs).
        return (200, result)

    def _handle_release_plan(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        raw_states = payload.get("species_states")
        if not isinstance(raw_states, list) or not raw_states:
            raise ValueError("release/plan payload must contain a non-empty 'species_states' list")
        run_id = str(payload.get("run_id", "plan"))
        result = self._pipeline.plan_release(raw_states, run_id=run_id)
        return (200, result)


class BonsaiHttpServer:
    """Thin ThreadingHTTPServer wrapper delegating every request to BonsaiApiDispatcher."""

    def __init__(
        self,
        pipeline: BonsaiRankPipeline,
        host: str = "127.0.0.1",
        port: int = 8000,
    ) -> None:
        self._pipeline = pipeline
        self._dispatcher = BonsaiApiDispatcher(pipeline)
        dispatcher = self._dispatcher

        class _Handler(BaseHTTPRequestHandler):
            def _dispatch(self, method: str) -> None:
                length = int(self.headers.get("Content-Length", "0") or "0")
                raw_body = self.rfile.read(length) if length > 0 else b""
                status, payload = dispatcher.handle(method, self.path, raw_body)
                encoded = json.dumps(payload, sort_keys=True).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(encoded)))
                self.end_headers()
                self.wfile.write(encoded)

            def do_GET(self) -> None:  # noqa: N802
                self._dispatch("GET")

            def do_POST(self) -> None:  # noqa: N802
                self._dispatch("POST")

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

        self._httpd = ThreadingHTTPServer((host, int(port)), _Handler)

    @property
    def server_address(self) -> tuple[str, int]:
        """Return bound (host, port) tuple, useful with ephemeral port=0."""
        addr = self._httpd.server_address
        return (str(addr[0]), int(addr[1]))

    def serve_forever(self, poll_interval: float = 0.05) -> None:
        """Start serving HTTP requests until shutdown."""
        self._httpd.serve_forever(poll_interval=poll_interval)

    def shutdown(self) -> None:
        """Stop HTTP loop and release listening socket."""
        self._httpd.shutdown()
        self._httpd.server_close()
