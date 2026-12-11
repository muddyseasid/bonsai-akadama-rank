# Architecture and Numerical Design

## 1. Module Topology and Acyclic Dependencies

`bonsai_akadama_rank` is decomposed into seven physically isolated subpackages under `src/bonsai_akadama_rank/`, plus top-level orchestration (`pipeline.py`, `http_api.py`, `cli.py`). Each subpackage exposes typed dataclasses in `contracts.py` and stateful or pure service classes in `service.py`.

```text
Layer 0: substrate_cand_slice          bonsai_ckpt_db
              |      |                        |
Layer 1: aeration_ph_norm   rot_risk_gate     |
                \          /                  |
Layer 2:       pot_shard_merge                |
                     |                        |
               root_rank_accum                |
                     \                        /
Layer 3:              soil_parity_suite
                             |
Orchestration: pipeline -> http_api -> cli -> __main__
```

No circular imports exist across layers, and no shared utility grab-bag modules are used.

## 2. Numerical Invariance Strategy

### 2.1 Canonical Ordering and Associative Folding
Floating-point summation is non-associative across different grouping boundaries. To guarantee exact agreement across single-item, micro-batch, full-batch, shuffled, sharded, and padded ingestion:
1. Every valid candidate is normalized into a canonical tuple key `(species_group, mix_sku, lot_seq)` after causal cutoff and mask filtering.
2. Feature channels are sorted canonically and anchored around a winsorized quantile median in `Decimal(prec=30)` before computing centered first and second moments. Subtracting the anchor prior to squaring keeps residuals small even when raw measurements carry large constant offsets.
3. Candidate scores are quantized deterministically (`1e-12`) in `Decimal(prec=30)` and folded over sorted canonical keys using two-term compensated accumulation so residual rounding error does not depend on shard boundaries or arrival order.

### 2.2 Listwise Micro-Batch Gradient Equivalence
During micro-batch training, individual micro-batches stage their scored items into a canonical map keyed by `(species_group, mix_sku, lot_seq)` under the active revision fence. When the logical step commits, the optimizer evaluates max-shifted listwise softmax probabilities over the sorted staged union, accumulates gradients in `Decimal(prec=30)` with residual compensation, applies L2 norm clipping, and updates weights with a cosine-decayed learning rate. Staging by canonical key ensures 1-item, 3-item, full-batch, and sharded staging yield identical weight updates.

### 2.3 Extreme Logits and Outlier Shard Isolation
Species urgency weights are computed after shifting logits by the maximum finite value in the group, preventing exponential overflow on high-magnitude inputs and avoiding `0/0` underflow on strongly negative inputs. Before feature scoring, `rot_risk_gate` inspects per-shard air-filled porosity against both a physical aeration floor and robust peer-shard deviation, quarantining compacted shards before they distort nursery recommendations.

## 3. Transactional Consistency and Rollback Fencing

`bonsai_ckpt_db` opens SQLite in WAL mode (`PRAGMA journal_mode=WAL`) and wraps every commit, retraction, and rollback inside `BEGIN IMMEDIATE`. Each ledger state carries a `(current_revision, current_epoch)` pair:
- Normal commits increment both `revision` and `epoch` only when the caller presents matching optimistic expectations.
- Replaying an already-committed `batch_key` with the same `payload_digest` returns the persisted receipt without re-applying gradient updates.
- Submitting the same `batch_key` with a different `payload_digest` fails atomically with `IdempotencyConflictError`.
- Rolling back to `target_revision` marks later revisions as `ROLLED_BACK`, restores `current_revision`, and monotonically bumps `current_epoch`.

`BonsaiRankPipeline.rollback_version()` pairs the database rollback with atomic downstream state resets across four modules:
1. `aeration_ph_norm.reset_for_revision(...)` clears cached per-species anchor statistics and advances the fence.
2. `pot_shard_merge.reset_for_revision(...)` clears active shard fold maps and advances the fence.
3. `root_rank_accum.rollback_to_revision(...)` wipes staged micro-batch buffers, restores checkpointed weights and step index, and updates the fence.
4. `rot_risk_gate.fence_and_reset(...)` clears quarantined shard lists and cross-batch compaction drift baselines.

## 4. Phase-2 Evolution Hooks

Clean architectural seams are preserved for future milestones without altering Phase-1 invariants:
- `SpeciesQuerySpec` can accept greenhouse humidity modifiers without changing canonical key sharding.
- `BonsaiCkptDbService` already emits atomic JSON mirrors (`os.fsync` + `os.replace`) that can feed an external snapshot replicator in Phase 2.
- `SubstrateMixCandidate.granule_mm` and `lot_seq` provide the exact identifiers required for future sieve-mesh wear calibration models.

## 5. Recovery, Species Session Isolation, and Release Evidence (`soil_release_control`)

The incident recovery layer adds three invariants on top of the Phase-1 engine without changing its six-mode parity semantics:

1. **Per-species gradient books.** `RootRankAccumService` hosts the legacy root session plus named sessions keyed by `species_group`; each owns weights, cosine step, and canonical staged buffer. `BonsaiRankPipeline.recommend_batch` routes concrete species to their own session seeded from `species_weight_state`, so interleaved multi-species ingestion is equivalent to independent standalone full batches. Rollback rewinds named sessions from the ledger's per-species state.
2. **Reassemble-then-commit recovery.** Chunk intake is a pure, parallel, checkpointed phase (`ThreadPoolExecutor` over the stateless slicer); the authoritative evaluation per species is a single existing-interface `recommend_batch` call over the canonically reassembled set with deterministic key `recovery:<run_id>:<species>`. Idempotent receipts make crash/resume replay return the original result; the coordinator independently compares digest, score sum, Top-K SKUs, and weights against the six-mode `full` reference before any publication.
3. **Gate-first release with evidence.** The dust guard lives in `recommend_batch` (raise before mutation) and is mirrored by the coordinator's `DUST_HELD` path; board publication is append-only with a current pointer and a unique `batch_key` backstop. `ReleasePolicyService` is a pure ordered rule table whose traces and sha256 evidence digest are persisted per decision, giving a reproducible answer to the publish-now-versus-wait trade-off and an ordered publish sequence.
