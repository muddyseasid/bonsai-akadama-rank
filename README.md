> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# bonsai-akadama-rank

Batch-invariant bonsai akadama substrate-mix Top-K ranking, shift-invariant aeration/pH standardization, cosine-annealed listwise micro-batch gradient accumulation, and SQLite WAL checkpoint ledger built purely on Python 3.11 standard library modules.

## Quickstart (Local Python 3.11)

Run the full unit test suite directly with zero third-party dependencies:

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v
```

If `pytest` is installed locally, it runs the same test suite via `pyproject.toml`:

```bash
pytest -q
```

Run the built-in CLI workflows locally:

```bash
# End-to-end bonsai substrate recommendation, retraction, and rollback walkthrough
PYTHONPATH=src python3 -m bonsai_akadama_rank demo

# Six-mode batch invariance, retraction, idempotency, and rollback fault replay
PYTHONPATH=src python3 -m bonsai_akadama_rank fault-replay

# Bounded-memory O(N) throughput and P95 latency benchmark
PYTHONPATH=src python3 -m bonsai_akadama_rank bench --items 600 --batches 12

# Start the local HTTP API server
PYTHONPATH=src python3 -m bonsai_akadama_rank serve --host 127.0.0.1 --port 8000
```

## Domain Overview and Modules

Bonsai horticulture substrate mixes combine akadama clay, pumice, and volcanic lava rock tailored to each species' aeration, water-retention, and pH requirements. `bonsai_akadama_rank` is organized into seven isolated subpackages under `src/bonsai_akadama_rank/`:

| Subpackage | Responsibility |
| --- | --- |
| `substrate_cand_slice` | Candidate akadama/pumice/lava mix intake, causal repot-season cutoff, dusty-fines/padding masking, non-finite rejection, canonical `(species_group, mix_sku, lot_seq)` sharding. |
| `aeration_ph_norm` | Winsorized-anchor shift-invariant standardization for aeration porosity, water retention, substrate pH, and CEC with zero-variance and empty-species guards. |
| `pot_shard_merge` | Compensated `Decimal(prec=30)` canonical sorted-key score fold, deterministic tie-breaking Top-K ranking, and late-mix retraction. |
| `root_rank_accum` | Cosine-annealed listwise micro-batch ranking-weight gradient accumulation, L2 norm clipping, revision fencing, and atomic staged-buffer wipe on rollback. |
| `rot_risk_gate` | Cross-batch compaction root-rot drift monitoring, shifted-exponential species weighting, compacted-lot shard quarantine, and nursery-policy revision fencing. |
| `bonsai_ckpt_db` | SQLite WAL ledger (`bonsai_revisions`, `soil_rank_receipts`, `retracted_mixes`), atomic JSON mirror, `BEGIN IMMEDIATE` optimistic concurrency, idempotent batch-key replay/conflict checks, retraction, and rollback. |
| `soil_parity_suite` | Six-mode ranking parity verifier (`single`, `micro`, `full`, `shuffled`, `sharded`, `padded`), rollback and retraction fault replay, and `tracemalloc` benchmark. |

Top-level orchestration lives in `pipeline.py`, `http_api.py`, and `cli.py`.

## HTTP API and Configuration

Default thresholds and ranking hyperparameters are stored in `config/defaults.json`. The HTTP service exposes:

- `GET /healthz` — service health, active revision, and current epoch.
- `GET /routes` — structured listing of supported endpoints.
- `POST /api/v1/soil/recommend` — ingest a substrate mix batch, compute Top-K recommendations, accumulate preference weights, and commit an idempotent ledger revision.
- `GET /api/v1/soil/ledger` — inspect current revision, epoch, weights, active retractions, and recent revision history.
- `POST /api/v1/soil/retract` — record a late kiln-lot retraction and refresh active fold state.
- `POST /api/v1/soil/rollback` — roll back to a target revision, bump the monotonic fencing epoch, and atomically reset downstream normalization, shard fold, gradient buffer, and drift gate states.
- `POST /api/v1/soil/parity` — execute an on-demand six-mode parity verification against submitted or sample candidates.

## Design Docs and Phase-2 Roadmap

Detailed contracts and numerical design notes are documented in `docs/SPEC.md` and `docs/DESIGN.md`. Planned Phase-2 extensions include seasonal greenhouse micro-climate humidity calibration, multi-nursery replica consensus over atomic JSON snapshots, and sieve-mesh wear tracking across consecutive quarry lots.

## Optional Container Deployment

To run the HTTP API inside a minimal Python 3.11 container bound to host port `18594`:

```bash
docker compose up -d --build
curl -s http://127.0.0.1:18594/healthz
docker compose down
```
