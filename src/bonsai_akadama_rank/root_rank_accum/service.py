"""Batch-invariant listwise ranking gradient accumulation with revision fencing."""

from __future__ import annotations

import hashlib
import json
import math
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
        self._weights = initial_weights or RankingWeights()
        self._active_revision = int(initial_revision)
        self._step_index = int(initial_step)
        self._staged: dict[tuple[str, str, int], ScoredSubstrateItem] = {}

    @property
    def active_revision(self) -> int:
        """Return currently fenced revision."""
        return self._active_revision

    @property
    def weights(self) -> RankingWeights:
        """Return current substrate ranking preference weights."""
        return self._weights

    @property
    def step_index(self) -> int:
        """Return committed gradient step counter."""
        return self._step_index

    @property
    def staged_count(self) -> int:
        """Return number of currently staged canonical items."""
        return len(self._staged)

    def advance_revision(self, new_revision: int) -> None:
        """Advance fence after ledger commit."""
        self._active_revision = int(new_revision)

    def rollback_to_revision(
        self,
        target_revision: int,
        restored_weights: RankingWeights,
        restored_step_index: int,
    ) -> None:
        """Atomically wipe staged micro-batch buffers and restore checkpointed weights."""
        self._staged.clear()
        self._weights = restored_weights
        self._step_index = int(restored_step_index)
        self._active_revision = int(target_revision)

    def cosine_learning_rate(self, step_index: int | None = None) -> float:
        """Compute cosine-decayed learning rate for the given step."""
        step = self._step_index if step_index is None else int(step_index)
        cycle = max(1, int(self._config.cycle_steps))
        phase = (step % cycle) / float(cycle)
        decay = 0.5 * (1.0 + math.cos(math.pi * phase))
        lr = self._config.min_lr + (self._config.base_lr - self._config.min_lr) * decay
        return float(Decimal(str(lr)).quantize(QUANT_STEP))

    def stage_micro_batch(
        self,
        items: Iterable[ScoredSubstrateItem],
        revision: int | None = None,
    ) -> StagedBufferSummary:
        """Stage scored items into a canonical map fenced by active_revision."""
        target_rev = self._active_revision if revision is None else int(revision)
        if target_rev != self._active_revision:
            raise StaleGradientRevisionError(
                f"staging rejected for stale revision {target_rev}, active is {self._active_revision}"
            )
        for item in items:
            self._staged[item.canonical_key] = item
        ordered_keys = tuple(sorted(self._staged.keys()))
        return StagedBufferSummary(
            revision=target_rev,
            staged_count=len(ordered_keys),
            staged_keys=ordered_keys,
            step_index=self._step_index,
        )

    def remove_staged_key(self, canonical_key: tuple[str, str, int]) -> None:
        """Evict a retracted mix from the staged gradient buffer if present."""
        self._staged.pop(canonical_key, None)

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
    ) -> WeightUpdateSnapshot:
        """Compute canonical listwise gradient over staged items, clip, and step weights."""
        target_rev = self._active_revision if revision is None else int(revision)
        if target_rev != self._active_revision:
            raise StaleGradientRevisionError(
                f"commit rejected for stale revision {target_rev}, active is {self._active_revision}"
            )

        weights_before = self._weights
        lr = self.cosine_learning_rate(self._step_index)
        ordered_keys = sorted(self._staged.keys())
        if not ordered_keys:
            zeros = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
            digest = hashlib.sha256(f"noop|{target_rev}|{self._step_index}".encode("utf-8")).hexdigest()
            return WeightUpdateSnapshot(
                revision=target_rev,
                step_index=self._step_index,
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

        items = [self._staged[k] for k in ordered_keys]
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
        self._weights = new_weights
        self._step_index += 1
        self._staged.clear()

        digest_payload = {
            "rev": target_rev,
            "step": self._step_index,
            "lr": lr,
            "grads": list(quant_grads),
            "weights": new_weights.to_dict(),
        }
        digest = hashlib.sha256(
            json.dumps(digest_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()

        return WeightUpdateSnapshot(
            revision=target_rev,
            step_index=self._step_index,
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
