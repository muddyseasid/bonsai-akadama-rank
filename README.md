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

# 1000-mix latency/peak-memory baseline guard (exit 1 on budget breach)
PYTHONPATH=src python3 -m bonsai_akadama_rank bench --items 1000 --batches 12 --guard

# Interrupted-incident recovery: concurrent chunk intake, species-isolated
# full-batch parity through /soil/recommend, dust guard, publish policy + evidence
PYTHONPATH=src python3 -m bonsai_akadama_rank recover --evidence-dir ./recovery_evidence

# Show the decide-which-species-publishes-first rule table
PYTHONPATH=src python3 -m bonsai_akadama_rank release-plan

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
| `soil_release_control` | Interrupted-batch recovery coordinator (concurrent chunk intake, durable chunk checkpoints, strict per-species routing of cross-declaration contamination), per-species full-batch evaluation **through `pipeline.recommend_batch`**, parity cross-check, all-dust board retention guard, transparent publish-vs-wait policy with rule traces and durable evidence (`soil_published_boards`, `soil_release_decisions`, `recovery_chunk_checkpoints`, `species_weight_state`), and the 1000-item performance guard. |

Top-level orchestration lives in `pipeline.py`, `recovery.py` (thin facade), `http_api.py`, and `cli.py`.

## Interrupted Recovery and Species Release Policy

The incident scenario — an evaluation interrupted mid-ingestion, a recovered board that no longer matches the complete batch, and coarse conifer (松柏) granules leaking into the satsuki-azalea (杜鹃) batch — is closed by `soil_release_control`:

1. **Species-isolated recovery.** Every chunk is intake-processed concurrently by the stateless `SubstrateSliceService`; records are routed strictly by their own `species_group`. A chunk declared for `satsuki_azalea` that contains `black_pine` coarse lots produces a `ContaminationEvent` (with canonical keys) and those lots are evaluated only in the pine board. The pipeline keeps an independent preference-weight/step session per species, so interleaved or concurrent species commits cannot mutate each other's weights.
2. **Full-batch parity through the existing interface.** After reassembly and canonical deduplication, each species' complete set is evaluated once via the existing `POST /api/v1/soil/recommend` path (`BonsaiRankPipeline.recommend_batch`) under the deterministic idempotent key `recovery:<run_id>:<species>`. The result is cross-checked against the six-mode parity reference (`ranking_digest`, compensated `score_sum`, Top-K SKUs, and post-update weights must all equal the species' standalone full batch on a fresh genesis pipeline). Arbitrary chunk sizes/order/sharding and crash-resume are covered by `tests/test_soil_release_control.py`.
3. **All-dust guard.** A batch whose every queried-species sample fails `fines_dust_pct > max_fines_pct` raises `AllDustBatchRejected` at the recommend interface (HTTP `422`) **before** any ledger/fold/weight mutation; in recovery it is classified `DUST_HELD` and the current published board is retained (`RETAIN_PUBLISHED`) with its version and digest untouched.
4. **Which species publishes first — the rule table.** `ReleasePolicyService` evaluates each species from deadline pressure (`days_to_repot` vs `urgent_days_to_repot`), arrival coverage (`arrived/expected`), dust/quality ratio, candidate viability vs `top_k`/`min_valid_for_provisional`, parity status, and whether a board already exists. Actions are `PUBLISH_FINAL` (coverage ≥ 0.8 and viable/clean), `PUBLISH_PROVISIONAL` (deadline within 14 days and ≥ 3 valid mixes despite incomplete coverage — the early board is explicitly flagged and is superseded by a new board version when the rest arrive), `HOLD_WAIT` (not urgent and incomplete), `PARITY_HOLD`, `RETAIN_PUBLISHED` (incoming dust/invalid batch with a prior board), and `REJECT_DUST_BATCH`/`HOLD_NO_VIABLE` (no prior board). Publish ordering is by `priority_score = 100·pressure + 40·coverage + 20·quality + 10·viability + final_bonus`, so the most deadline-pressured viable species goes first; every rule trace, input snapshot, and stable evidence digest is persisted to SQLite and optionally appended to `release_evidence.jsonl`.
5. **Resume.** Chunk progress is checkpointed in `recovery_chunk_checkpoints`; species commits are idempotent via the WAL receipts and per-species weight state is restored from `species_weight_state`, so a restarted process finishes only the missing species without duplicate revisions or divergent weights.
6. **Performance line.** `bench --items 1000 --batches 12 --guard` enforces the recorded budgets (P95 batch ≤ 250 ms, bench elapsed ≤ 5 s, peak traced memory ≤ 64 MiB / 64 KiB per item; recovery path ≤ 20 s and ≤ 128 MiB). Current measured margins are roughly 18 ms P95 and ~1.8 MiB peak for the original bench, and ~0.3 s / ~3.6 MiB for a 1000-mix three-species recovery.

## HTTP API and Configuration

Default thresholds and ranking hyperparameters are stored in `config/defaults.json`. The HTTP service exposes:

- `GET /healthz` — service health, active revision, and current epoch.
- `GET /routes` — structured listing of supported endpoints.
- `POST /api/v1/soil/recommend` — ingest a substrate mix batch, compute Top-K recommendations, accumulate preference weights, and commit an idempotent ledger revision.
- `GET /api/v1/soil/ledger` — inspect current revision, epoch, weights, active retractions, and recent revision history.
- `POST /api/v1/soil/retract` — record a late kiln-lot retraction and refresh active fold state.
- `POST /api/v1/soil/rollback` — roll back to a target revision, bump the monotonic fencing epoch, and atomically reset downstream normalization, shard fold, gradient buffer, and drift gate states.
- `POST /api/v1/soil/parity` — execute an on-demand six-mode parity verification against submitted or sample candidates.
- `POST /api/v1/soil/recover` — submit a recovery manifest (`run_id`, arbitrary `chunks` with optional `declared_species`, per-species `queries`, `species_logits`, `release_inputs`); runs concurrent intake, per-species full-batch parity through `/recommend`, the dust guard, and the release policy; returns the full `RecoveryReport`.
- `POST /api/v1/soil/release/plan` — pure policy evaluation for a list of `species_states`; returns decisions, rule traces, and the ordered `publish_order` without mutating the ledger.
- `GET /api/v1/soil/boards` — current published board per species with version, digest, provisional flag, and Top-K.
- `GET /api/v1/soil/release/decisions?run_id=...` — persisted release-decision evidence rows.

A ready-made deterministic incident scenario (pine coarse lots embedded in an azalea-declared chunk plus a follow-up all-dust azalea batch) runs via `python3 -m bonsai_akadama_rank recover`; `python3 -m bonsai_akadama_rank release-plan` prints the four-branch decision table.

## Design Docs and Phase-2 Roadmap

Detailed contracts and numerical design notes are documented in `docs/SPEC.md` and `docs/DESIGN.md`. Planned Phase-2 extensions include seasonal greenhouse micro-climate humidity calibration, multi-nursery replica consensus over atomic JSON snapshots, and sieve-mesh wear tracking across consecutive quarry lots.

## Optional Container Deployment

To run the HTTP API inside a minimal Python 3.11 container bound to host port `18594`:

```bash
docker compose up -d --build
curl -s http://127.0.0.1:18594/healthz
docker compose down
```
