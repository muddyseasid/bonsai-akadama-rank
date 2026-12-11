"""Batch-invariant listwise ranking gradient accumulation with revision fencing.

The service keeps the legacy root session (used by the six-mode parity suite,
fault replay, and unit tests) and optionally hosts isolated named sessions so a
single long-running pipeline can accumulate one preference-weight book per
``species_group``.  Named sessions never share staged items, weights, or step
counters, which is what keeps concurrent/interleaved multi-species recovery
bit-for-bit equivalent to evaluating each species' complete batch alone.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from decimal import Decimal, localcontext
from typing import Iterable, Sequence

from bonsai_akadama_rank.pot_shard_merge.contracts import (
    RankingWeights,
    ScoredSubstrateItem,
)

from .contracts import (
    CosineScheduleConfig,
    StagedBufferSummary,
    StaleGradientRevisionError,
    WeightUpdateSnapshot,
)

QUANT_STEP = Decimal("0.000000000001")

ROOT_SESSION = "__root__"


@dataclass
class _GradientSession:
    """Independent weights, optimizer step, and canonical staged buffer."""

    weights: RankingWeights
    step_index: int = 0
    staged: dict[tuple[str, str, int], ScoredSubstrateItem] = field(default_factory=dict)


class RootRankAccumService:
    """Stages micro-batches canonically and applies cosine-annealed clipped updates."""

    def __init__(
        self,
        initial_weights: RankingWeights | None = None,
        config: CosineScheduleConfig | None = None,
        initial_revision: int = 0,
        initial_step: int = 0,
    ) -> None:
        self._config = config or CosineScheduleConfig()
        self._root = _GradientSession(
            weights=initial_weights or RankingWeights(),
            step_index=int(initial_step),
        )
        self._sessions: dict[str, _GradientSession] = {ROOT_SESSION: self._root}
        self._active_revision = int(initial_revision)

    @property
    def active_revision(self) -> int:
        """Return currently fenced revision."""
        return self._active_revision

    @property
    def weights(self) -> RankingWeights:
        """Return current root-session substrate ranking preference weights."""
        return self._root.weights

    @property
    def step_index(self) -> int:
        """Return committed gradient step counter for the root session."""
        return self._root.step_index

    @property
    def staged_count(self) -> int:
        """Return number of currently staged canonical items in the root session."""
        return len(self._root.staged)

    @property
    def total_staged_count(self) -> int:
        """Return staged items across every species session."""
        return sum(len(session.staged) for session in self._sessions.values())

    def advance_revision(self, new_revision: int) -> None:
        """Advance fence after ledger commit."""
        self._active_revision = int(new_revision)

    # ------------------------------------------------------------------ sessions
    def ensure_session(
        self,
        session_key: str,
        initial_weights: RankingWeights | None = None,
        initial_step: int = 0,
    ) -> RankingWeights:
        """Create (once) or fetch an isolated named species gradient session."""
        key = str(session_key)
        session = self._sessions.get(key)
        if session is None:
            session = _GradientSession(
                weights=initial_weights or RankingWeights(),
                step_index=int(initial_step),
            )
            self._sessions[key] = session
        return session.weights

    def session_weights(self, session_key: str) -> RankingWeights:
        """Return weights for a named session (root when key is the root marker)."""
        return self._session(session_key).weights

    def session_step_index(self, session_key: str) -> int:
        """Return committed step index for a named session."""
        return self._session(session_key).step_index

    def session_staged_count(self, session_key: str) -> int:
        """Return staged item count for a named session."""
        return len(self._session(session_key).staged)

    def session_keys(self) -> tuple[str, ...]:
        """Return sorted named session keys (excluding the legacy root)."""
        return tuple(sorted(k for k in self._sessions if k != ROOT_SESSION))

    def restore_session(
        self,
        session_key: str,
        target_revision: int,
        restored_weights: RankingWeights,
        restored_step_index: int,
    ) -> None:
        """Atomically wipe one session's buffer and restore checkpointed weights."""
        session = self._session(session_key)
        session.staged.clear()
        session.weights = restored_weights
        session.step_index = int(restored_step_index)
        self._active_revision = int(target_revision)

    def reset_named_sessions(self, target_revision: int, genesis_weights: RankingWeights) -> None:
        """Clear every species session back to genesis on ledger rollback."""
        for key in tuple(self._sessions):
            if key == ROOT_SESSION:
                continue
            session = self._sessions[key]
            session.staged.clear()
            session.weights = genesis_weights
            session.step_index = 0
        self._active_revision = int(target_revision)

    def rollback_to_revision(
        self,
        target_revision: int,
        restored_weights: RankingWeights,
        restored_step_index: int,
    ) -> None:
        """Atomically wipe staged micro-batch buffers and restore root weights."""
        self._root.staged.clear()
        self._root.weights = restored_weights
        self._root.step_index = int(restored_step_index)
        self._active_revision = int(target_revision)

    def _session(self, session_key: str | None) -> _GradientSession:
        key = ROOT_SESSION if session_key is None else str(session_key)
        session = self._sessions.get(key)
        if session is None:
            # Lazily open species sessions so callers cannot lose state to a typo.
            session = _GradientSession(weights=RankingWeights())
            self._sessions[key] = session
        return session

    def cosine_learning_rate(self, step_index: int | None = None) -> float:
        """Compute cosine-decayed learning rate for the given step."""
        step = self._root.step_index if step_index is None else int(step_index)
        cycle = max(1, int(self._config.cycle_steps))
        phase = (step % cycle) / float(cycle)
        decay = 0.5 * (1.0 + math.cos(math.pi * phase))
        lr = self._config.min_lr + (self._config.base_lr - self._config.min_lr) * decay
        return float(Decimal(str(lr)).quantize(QUANT_STEP))

    def stage_micro_batch(
        self,
        items: Iterable[ScoredSubstrateItem],
        revision: int | None = None,
        session_key: str | None = None,
    ) -> StagedBufferSummary:
        """Stage scored items into a canonical map fenced by active_revision."""
        target_rev = self._active_revision if revision is None else int(revision)
        if target_rev != self._active_revision:
            raise StaleGradientRevisionError(
                f"staging rejected for stale revision {target_rev}, active is {self._active_revision}"
            )
        session = self._session(session_key)
        for item in items:
            session.staged[item.canonical_key] = item
        ordered_keys = tuple(sorted(session.staged.keys()))
        return StagedBufferSummary(
            revision=target_rev,
            staged_count=len(ordered_keys),
            staged_keys=ordered_keys,
            step_index=session.step_index,
        )

    def remove_staged_key(
        self,
        canonical_key: tuple[str, str, int],
        session_key: str | None = None,
    ) -> None:
        """Evict a retracted mix from the staged gradient buffer if present."""
        self._session(session_key).staged.pop(canonical_key, None)

    def _compensated_sum(self, values: Sequence[Decimal]) -> Decimal:
        """Two-term residual-compensated Decimal sum."""
        with localcontext() as ctx:
            ctx.prec = self._config.decimal_precision
            total = Decimal("0")
            comp = Decimal("0")
            for val in values:
                temp = total + val
                if abs(total) >= abs(val):
                    comp += (total - temp) + val
                else:
                    comp += (val - temp) + total
                total = temp
            return total + comp

    def _shifted_decimal_softmax(self, values: Sequence[Decimal]) -> list[Decimal]:
        """Compute overflow/underflow-safe shifted softmax in high-precision Decimal."""
        with localcontext() as ctx:
            ctx.prec = self._config.decimal_precision
            max_val = max(values)
            exps: list[Decimal] = []
            for v in values:
                diff = v - max_val
                if diff < Decimal("-60"):
                    exps.append(Decimal("0"))
                else:
                    exps.append(diff.exp())
            denom = self._compensated_sum(exps)
            if denom <= Decimal("0"):
                uniform = Decimal("1") / Decimal(len(values))
                return [uniform for _ in values]
            return [e / denom for e in exps]

    def commit_accumulated_step(
        self,
        revision: int | None = None,
        grad_scale: float = 1.0,
        session_key: str | None = None,
    ) -> WeightUpdateSnapshot:
        """Compute canonical listwise gradient over staged items, clip, and step weights."""
        target_rev = self._active_revision if revision is None else int(revision)
        if target_rev != self._active_revision:
            raise StaleGradientRevisionError(
                f"commit rejected for stale revision {target_rev}, active is {self._active_revision}"
            )

        session = self._session(session_key)
        weights_before = session.weights
        lr = self.cosine_learning_rate(session.step_index)
        ordered_keys = sorted(session.staged.keys())
        if not ordered_keys:
            zeros = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
            digest = hashlib.sha256(
                f"noop|{target_rev}|{session.step_index}".encode("utf-8")
            ).hexdigest()
            return WeightUpdateSnapshot(
                revision=target_rev,
                step_index=session.step_index,
                sample_count=0,
                learning_rate=lr,
                raw_grad_norm=0.0,
                clipped_grad_norm=0.0,
                was_clipped=False,
                grad_vector=zeros,
                weights_before=weights_before,
                weights_after=weights_before,
                update_digest=digest,
            )

        items = [session.staged[k] for k in ordered_keys]
        with localcontext() as ctx:
            ctx.prec = self._config.decimal_precision
            scores = [Decimal(it.score_dec) for it in items]
            targets = [Decimal(str(it.target_relevance)) for it in items]
            pred_probs = self._shifted_decimal_softmax(scores)
            tgt_probs = self._shifted_decimal_softmax(targets)

            scale_dec = Decimal(str(float(grad_scale)))
            l2_dec = Decimal(str(self._config.l2_reg))
            w_tuple = [Decimal(str(w)) for w in weights_before.as_tuple()]

            grad_terms: list[list[Decimal]] = [[] for _ in range(6)]
            for idx, item in enumerate(items):
                sp_w = Decimal(str(item.species_weight))
                err = sp_w * (pred_probs[idx] - tgt_probs[idx]) * scale_dec
                feats = item.z_features
                for j in range(5):
                    grad_terms[j].append(err * Decimal(str(feats[j])))
                grad_terms[5].append(err)

            grads: list[Decimal] = []
            for j in range(6):
                g_val = self._compensated_sum(grad_terms[j]) + (l2_dec * w_tuple[j])
                grads.append(g_val)

            norm_sq = self._compensated_sum([g * g for g in grads])
            raw_norm = norm_sq.sqrt() if norm_sq > Decimal("0") else Decimal("0")
            max_norm = Decimal(str(self._config.max_grad_norm))
            was_clipped = raw_norm > max_norm and raw_norm > Decimal("0")
            if was_clipped:
                clip_factor = max_norm / raw_norm
                clipped_grads = [g * clip_factor for g in grads]
                clipped_norm = max_norm
            else:
                clipped_grads = grads
                clipped_norm = raw_norm

            lr_dec = Decimal(str(lr))
            updated = [
                (w_tuple[j] - lr_dec * clipped_grads[j]).quantize(QUANT_STEP)
                for j in range(6)
            ]
            quant_grads = tuple(float(g.quantize(QUANT_STEP)) for g in clipped_grads)

        new_weights = RankingWeights(
            w_air=float(updated[0]),
            w_water=float(updated[1]),
            w_ph=float(updated[2]),
            w_cec=float(updated[3]),
            w_granule=float(updated[4]),
            bias=float(updated[5]),
        )
        session.weights = new_weights
        session.step_index += 1
        session.staged.clear()

        digest_payload = {
            "rev": target_rev,
            "step": session.step_index,
            "lr": lr,
            "grads": list(quant_grads),
            "weights": new_weights.to_dict(),
        }
        digest = hashlib.sha256(
            json.dumps(digest_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()

        return WeightUpdateSnapshot(
            revision=target_rev,
            step_index=session.step_index,
            sample_count=len(items),
            learning_rate=lr,
            raw_grad_norm=float(raw_norm.quantize(QUANT_STEP)),
            clipped_grad_norm=float(clipped_norm.quantize(QUANT_STEP)),
            was_clipped=was_clipped,
            grad_vector=quant_grads,  # type: ignore[arg-type]
            weights_before=weights_before,
            weights_after=new_weights,
            update_digest=digest,
        )
