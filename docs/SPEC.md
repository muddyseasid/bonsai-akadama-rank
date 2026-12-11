# Bonsai Akadama Substrate-Mix Ranking Specification

## 1. Domain Problem

Nursery growers repotting bonsai trees select mineral substrate blends—typically combinations of akadama clay, pumice, and volcanic lava rock—matched to each tree species' root respiration and moisture profile. A Japanese black pine (*Pinus thunbergii*) requires coarse, high-aeration mixes with fast drainage, whereas a satsuki azalea (*Rhododendron indicum*) demands lower pH and steadier water retention.

Batch ingestion from multiple nursery quarries arrives in unpredictable chunk sizes: single-lot inspections, micro-batches of kiln samples, full-season bulk loads, shuffled feeds, multi-shard nursery pipelines, and padded sensor frames containing crushed-fines dust slots or future-season scheduled repots. The ranking engine must guarantee that all six arrival topologies yield bit-for-bit identical Top-K substrate recommendations, feature standardization statistics, and preference-weight gradient updates.

## 2. Functional Requirements

### 2.1 Candidate Intake and Causal Slicing (`substrate_cand_slice`)
- Accept structured `SubstrateMixCandidate` records containing `species_group`, `mix_sku`, `lot_seq`, `repot_day`, `granule_mm`, `air_porosity_pct`, `water_retention_pct`, `substrate_ph`, `cec_meq`, `fines_dust_pct`, `target_relevance`, `is_padding`, and `source_shard`.
- Enforce causal repot-season cutoff: exclude any candidate where `repot_day > query.cutoff_repot_day`.
- Mask out padding slots (`is_padding=True`), excessive crushed fines (`fines_dust_pct > max_fines_pct`), undersized granules (`granule_mm < min_granule_mm`), and any record with non-finite numeric fields (`NaN`, `Inf`, `-Inf`).
- Partition valid records deterministically by canonical key `(species_group, mix_sku, lot_seq)` into fixed shards independent of input arrival order.

### 2.2 Shift-Invariant Aeration and pH Standardization (`aeration_ph_norm`)
- Compute per-species feature statistics across `air_porosity_pct`, `water_retention_pct`, `substrate_ph`, and `cec_meq`.
- Anchor values around a winsorized quantile center prior to deviation and second-moment accumulation so large baseline offsets (for instance sensor bias shifts on the order of `1e9`) do not cause precision loss.
- Handle zero-variance channels and empty species slices safely by emitting finite zeroed scores and flagging degenerate status without raising arithmetic errors.

### 2.3 Canonical Shard Merge and Deterministic Top-K Ranking (`pot_shard_merge`)
- Fold scored candidates keyed by `(species_group, mix_sku, lot_seq)` using high-precision compensated `Decimal(prec=30)` arithmetic in canonical sorted key order.
- Resolve score ties deterministically by ascending `(species_group, mix_sku, lot_seq)`.
- Support late-mix retraction so recalled kiln lots are removed cleanly from active folds and Top-K outputs.

### 2.4 Micro-Batch Listwise Ranking Gradient Accumulation (`root_rank_accum`)
- Stage micro-batch candidate items under an active revision fence and compute listwise preference-weight gradients canonically over staged items at commit time.
- Apply cosine-decayed learning-rate scheduling and L2 gradient norm clipping.
- Atomically wipe all staged micro-batch buffers and advance revision fencing on version rollback.

### 2.5 Root-Rot Compaction Drift Gate (`rot_risk_gate`)
- Compute normalized species urgency weights via max-shifted exponential normalization so extreme logits (`+1200.0` or `-1200.0`) remain finite and sum to `1.0`.
- Detect and quarantine compacted nursery shards whose aeration drops below safe root-respiration bounds or diverges sharply from peer shards.
- Track cross-batch compaction drift and reset gate state atomically on nursery-policy revision rollback.

### 2.6 Transactional Checkpoint Ledger (`bonsai_ckpt_db`)
- Persist `bonsai_revisions`, `soil_rank_receipts`, and `retracted_mixes` in SQLite with WAL journaling and `BEGIN IMMEDIATE` transaction isolation.
- Enforce optimistic concurrency via `(expected_revision, expected_epoch)` checks and monotonic epoch increments on rollback.
- Enforce idempotent `batch_key` replay for identical payloads and conflict rejection when the same `batch_key` carries a divergent payload digest.
- Support optional atomic JSON mirror snapshots via temporary-file `fsync` and `os.replace`.

### 2.7 Parity Audit, Fault Replay, and Bounded-Memory Benchmark (`soil_parity_suite`)
- Verify exact parity across six modes: `single`, `micro`, `full`, `shuffled`, `sharded`, and `padded`.
- Replay retraction, rollback fencing, downstream state reset, idempotency replay, and conflict faults deterministically.
- Measure throughput, P95 batch latency, and `tracemalloc` peak memory footprint under configurable workload sizes.

### 2.8 Interrupted Recovery, Species-Isolated Release Policy, and Evidence (`soil_release_control`)
- Accept a recovery manifest of arbitrary chunks (`chunk_id`, candidate list, optional `declared_species`) plus per-species `SpeciesQuerySpec` mapping, shared `species_logits`, and per-species `release_inputs` (`days_to_repot`, `expected_lot_count`, `arrived_lot_count`).
- Intake chunks concurrently through the stateless `SubstrateSliceService`; persist `(run_id, chunk_id)` digest checkpoints in `recovery_chunk_checkpoints` so a restarted run reports resumed chunks.
- Route every record by its own `species_group`; records found inside a differently-declared chunk produce a `ContaminationEvent` with canonical keys and are evaluated only under their true species.
- Maintain independent `RootRankAccumService` sessions per `species_group` (weights and step index), seeded from `species_weight_state` when reopening a file ledger; a concrete-species `recommend_batch` call never shares gradient state with another species.
- Reassemble and canonically deduplicate each species' complete set, then invoke the existing `recommend_batch` interface exactly once per species with deterministic key `recovery:<run_id>:<species>`; compare the returned `ranking_digest`, `score_sum_dec`, Top-K SKUs, and `weights_after` against the six-mode `full` reference initialized at genesis. A mismatch fails the species and forces `PARITY_HOLD`; the run status is `PARTIAL` and other species still complete.
- Dust guard: when every canonical record of the queried species is rejected with `excess_crushed_fines` (`valid_count == 0`, dust keys equal the canonical input set), `recommend_batch` raises `AllDustBatchRejected` (HTTP 422) before mutating ledger head, fold, or weights; the recovery coordinator classifies the species `DUST_HELD` and a current `soil_published_boards` row is retained unchanged (`RETAIN_PUBLISHED`).
- Release decision table (`ReleasePolicyService`) evaluates ordered rules `R0` calendar urgency, `R1` coverage, `R2` dust quality, `R3` parity, `R4` minimum viability, `R5` existing board; actions are `PUBLISH_FINAL`, `PUBLISH_PROVISIONAL`, `HOLD_WAIT`, `PARITY_HOLD`, `RETAIN_PUBLISHED`, `REJECT_DUST_BATCH`, `HOLD_NO_VIABLE`. Publish sequence is assigned by descending `priority_score = 100·pressure + 40·coverage + 20·quality + 10·viability + 10·final_bonus` with species name tie-break.
- Persist each decision in `soil_release_decisions` (deterministic `decision_id` and sha256 `evidence_digest` over inputs and rule traces) and each publication as an append-only `soil_published_boards` version with `is_current` pointer, unique `batch_key` backstop, Top-K/weights/evidence JSON; optionally append JSONL evidence. Ledger rollback rewinds `species_weight_state` and the current board pointer to revisions at or before the target.
- Enforce the 1000-item latency/peak-memory guard (`performance` config budgets) over both the original micro-batch benchmark and the full three-species recovery path; the CLI `bench --guard` exits non-zero on any violation.

## 3. HTTP and CLI Contracts

- CLI entry point: `python3 -m bonsai_akadama_rank <demo|bench|fault-replay|recover|release-plan|serve>`
- HTTP routes:
  - `GET /healthz`
  - `GET /routes`
  - `POST /api/v1/soil/recommend`
  - `GET /api/v1/soil/ledger`
  - `POST /api/v1/soil/rollback`
  - `POST /api/v1/soil/parity`
  - `POST /api/v1/soil/retract`
  - `POST /api/v1/soil/recover`
  - `POST /api/v1/soil/release/plan`
  - `GET /api/v1/soil/boards`
  - `GET /api/v1/soil/release/decisions`
- Error mapping additions: `AllDustBatchRejected` → HTTP 422 with `board_retained: true`; a recovery run with a failed species still returns HTTP 200 with `status: PARTIAL` and per-species error/parity evidence; malformed manifests return 400.

## 4. Planned Phase-2 Extensions

The current specification establishes a single-node transactional ranking engine. Three extension points are intentionally deferred to Phase 2:
1. **Seasonal Micro-Climate Feedback Loop**: Correlating local greenhouse humidity telemetry with per-species water-retention targets over multi-month watering logs.
2. **Multi-Nursery Replica Consensus**: Replicating revision ledger logs and retraction tombstones across geographically separated nursery greenhouses.
3. **Sieve-Mesh Wear Calibration**: Tracking quarry screen abrasion across consecutive kiln lots to dynamically adjust granule-size tolerance curves.
