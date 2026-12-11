"""Transparent publish-vs-wait policy for species boards under repot deadlines.

The policy answers the operational question in the incident brief — *which
species should get a board published first when waiting for the complete batch
risks missing the repot window but publishing early risks missing better
recipes* — with an ordered, fully traceable rule table.  Every decision carries
the input snapshot, each rule's evaluation, a numeric priority score, and a
stable evidence digest so the choice is auditable after the fact.
"""

from __future__ import annotations

import time
from dataclasses import replace
from typing import Any, Mapping, Sequence

from .contracts import (
    ACTION_HOLD_NO_VIABLE,
    ACTION_HOLD_WAIT,
    ACTION_PARITY_HOLD,
    ACTION_PUBLISH_FINAL,
    ACTION_PUBLISH_PROVISIONAL,
    ACTION_REJECT_DUST,
    ACTION_RETAIN_PUBLISHED,
    PUBLISH_ACTIONS,
    ReleasePolicyConfig,
    RuleTrace,
    SpeciesReleaseDecision,
    SpeciesReleaseInput,
    canonical_evidence_digest,
)

URGENCY_SPAN_DAYS = 28.0


class ReleasePolicyService:
    """Evaluates species readiness and produces auditable release decisions."""

    def __init__(self, config: ReleasePolicyConfig | Mapping[str, Any] | None = None) -> None:
        if config is None:
            self._config = ReleasePolicyConfig()
        elif isinstance(config, ReleasePolicyConfig):
            self._config = config
        else:
            self._config = ReleasePolicyConfig.from_config(config)

    @property
    def config(self) -> ReleasePolicyConfig:
        return self._config

    @staticmethod
    def deadline_pressure(days_to_repot: int | None, urgent_days: int) -> float:
        """Map days-left to [0,1] deadline pressure (0 = no pressure info / far)."""
        if days_to_repot is None:
            return 0.0
        days = max(0, int(days_to_repot))
        return max(0.0, min(1.0, 1.0 - days / (2.0 * max(1, int(urgent_days)))))

    @staticmethod
    def coverage_ratio(state: SpeciesReleaseInput) -> float:
        """Arrival coverage against the planned lot count, falling back to validity."""
        if state.expected_lot_count and state.expected_lot_count > 0:
            arrived = state.arrived_lot_count if state.arrived_lot_count is not None else state.raw_canonical_count
            return max(0.0, min(1.0, float(arrived) / float(state.expected_lot_count)))
        # No expectation registered: the submitted canonical set is the whole batch.
        return 1.0 if state.raw_canonical_count > 0 or state.valid_count > 0 else 0.0

    @staticmethod
    def dust_ratio(state: SpeciesReleaseInput) -> float:
        total = state.valid_count + state.dust_rejected_count
        if total <= 0:
            return 0.0
        return max(0.0, min(1.0, float(state.dust_rejected_count) / float(total)))

    def evaluate(self, state: SpeciesReleaseInput, run_id: str = "policy") -> SpeciesReleaseDecision:
        """Run the ordered rule table and return a frozen auditable decision."""
        cfg = self._config
        traces: list[RuleTrace] = []
        reasons: list[str] = []

        pressure = self.deadline_pressure(state.days_to_repot, cfg.urgent_days_to_repot)
        coverage = self.coverage_ratio(state)
        dust_ratio = self.dust_ratio(state)
        quality = max(0.0, min(1.0, 1.0 - dust_ratio))
        viability = max(0.0, min(1.0, state.valid_count / float(max(state.top_k, cfg.min_valid_for_provisional, 1))))
        urgent = state.days_to_repot is not None and int(state.days_to_repot) <= cfg.urgent_days_to_repot

        traces.append(RuleTrace(
            rule_id="R0_CALENDAR_URGENCY",
            title="Repot deadline pressure",
            triggered=urgent,
            detail=(
                f"days_to_repot={state.days_to_repot}; urgent within {cfg.urgent_days_to_repot} days; "
                f"pressure_score={pressure:.4f}"
            ),
            values={"days_to_repot": state.days_to_repot, "urgent_days": cfg.urgent_days_to_repot, "pressure": round(pressure, 6)},
        ))
        traces.append(RuleTrace(
            rule_id="R1_COVERAGE",
            title="Arrival completeness vs planned lots",
            triggered=coverage < cfg.final_completeness_ratio,
            detail=(
                f"coverage={coverage:.4f} (arrived={state.arrived_lot_count}, expected={state.expected_lot_count}); "
                f"final_threshold={cfg.final_completeness_ratio}, provisional_threshold={cfg.provisional_completeness_ratio}"
            ),
            values={"coverage": round(coverage, 6), "expected_lot_count": state.expected_lot_count,
                    "arrived_lot_count": state.arrived_lot_count, "raw_canonical_count": state.raw_canonical_count},
        ))
        traces.append(RuleTrace(
            rule_id="R2_QUALITY_DUST",
            title="Dust/fines rejection quality gate",
            triggered=state.all_dust or dust_ratio > cfg.max_dust_reject_ratio,
            detail=(
                f"all_dust={state.all_dust}; dust_rejected={state.dust_rejected_count}; valid={state.valid_count}; "
                f"dust_ratio={dust_ratio:.4f}; max_ratio={cfg.max_dust_reject_ratio}"
            ),
            values={"all_dust": state.all_dust, "dust_rejected_count": state.dust_rejected_count,
                    "dust_ratio": round(dust_ratio, 6), "quality": round(quality, 6)},
        ))
        traces.append(RuleTrace(
            rule_id="R3_PARITY",
            title="Batch-invariance parity verification",
            triggered=not state.parity_verified,
            detail="recovered split/shard result must match the species standalone full batch"
                   if cfg.require_parity_verified else "parity gate disabled by configuration",
            values={"parity_verified": state.parity_verified, "required": cfg.require_parity_verified},
        ))
        traces.append(RuleTrace(
            rule_id="R4_MIN_VIABLE",
            title="Minimum viable candidate count for a Top-K board",
            triggered=state.valid_count < cfg.min_valid_for_provisional,
            detail=f"valid_count={state.valid_count}; min_for_provisional={cfg.min_valid_for_provisional}; top_k={state.top_k}",
            values={"valid_count": state.valid_count, "min_valid_for_provisional": cfg.min_valid_for_provisional, "top_k": state.top_k},
        ))
        traces.append(RuleTrace(
            rule_id="R5_EXISTING_BOARD",
            title="Previously published board retention",
            triggered=state.has_published_board,
            detail=f"existing board_version={state.published_board_version}; a rejected/invalid incoming batch must not replace it",
            values={"has_published_board": state.has_published_board,
                    "published_board_version": state.published_board_version},
        ))

        action = self._decide_action(state, cfg, urgent, coverage, dust_ratio, traces, reasons)

        # Priority used to order simultaneous publish decisions (deadline first).
        action_bonus = 10.0 if action == ACTION_PUBLISH_FINAL else 0.0
        priority = 100.0 * pressure + 40.0 * coverage + 20.0 * quality + 10.0 * viability + action_bonus

        input_snapshot = state.to_dict()
        evidence_base = {
            "run_id": run_id,
            "species_group": state.species_group,
            "action": action,
            "priority_score": round(priority, 6),
            "input": input_snapshot,
            "rule_traces": [t.to_dict() for t in traces],
            "reasons": reasons,
        }
        evidence_digest = canonical_evidence_digest(evidence_base)
        decision_id = f"dec_{run_id}_{state.species_group}_{evidence_digest[:20]}"
        return SpeciesReleaseDecision(
            decision_id=decision_id,
            run_id=run_id,
            species_group=state.species_group,
            action=action,
            priority_score=round(priority, 6),
            publish_sequence=None,  # assigned by the coordinator after sorting
            provisional=action == ACTION_PUBLISH_PROVISIONAL,
            reasons=tuple(reasons),
            rule_traces=tuple(traces),
            input_snapshot=input_snapshot,
            evidence_digest=evidence_digest,
            created_at_ms=int(time.time() * 1000),
        )

    def _decide_action(
        self,
        state: SpeciesReleaseInput,
        cfg: ReleasePolicyConfig,
        urgent: bool,
        coverage: float,
        dust_ratio: float,
        traces: list[RuleTrace],
        reasons: list[str],
    ) -> str:
        """Ordered hard guards followed by the deadline/completeness trade-off."""
        # 1) Parity failure never publishes.
        if cfg.require_parity_verified and not state.parity_verified:
            reasons.append("PARITY_FAILED: recovered result diverges from standalone full-batch parity")
            return ACTION_PARITY_HOLD

        # 2) Dust-only batch: never replace a published board; without a board reject outright.
        if state.all_dust or (state.valid_count == 0 and state.dust_rejected_count > 0
                              and dust_ratio >= 1.0 - 1e-9):
            if state.has_published_board:
                reasons.append("ALL_DUST_BATCH: every incoming sample exceeds max_fines_pct; retaining published board")
                return ACTION_RETAIN_PUBLISHED
            reasons.append("ALL_DUST_BATCH: every incoming sample exceeds max_fines_pct and no board exists yet")
            return ACTION_REJECT_DUST

        # 3) No usable candidates at all (future cutoff / padding / NaN / etc.).
        if state.valid_count <= 0:
            if state.has_published_board:
                reasons.append("NO_VALID_CANDIDATES: retaining the last published board")
                return ACTION_RETAIN_PUBLISHED
            reasons.append("NO_VALID_CANDIDATES: nothing rankable in this batch")
            return ACTION_HOLD_NO_VIABLE

        # 4) Too thin even for a provisional Top-K.
        if state.valid_count < cfg.min_valid_for_provisional:
            if state.has_published_board and urgent:
                # An urgent repot with a prior board: keep serving the old board rather than
                # publishing a degenerate one-item board.
                reasons.append(
                    f"INSUFFICIENT_CANDIDATES: valid={state.valid_count} < "
                    f"min={cfg.min_valid_for_provisional}; retaining existing board for urgent window"
                )
                return ACTION_RETAIN_PUBLISHED
            reasons.append(
                f"INSUFFICIENT_CANDIDATES: valid={state.valid_count} < min={cfg.min_valid_for_provisional}; wait for more lots"
            )
            return ACTION_HOLD_WAIT

        quality_ok = dust_ratio <= cfg.max_dust_reject_ratio
        final_ready = (
            coverage + 1e-9 >= cfg.final_completeness_ratio
            and state.valid_count >= max(state.top_k, cfg.min_valid_for_provisional)
            and quality_ok
        )
        if final_ready:
            reasons.append(
                f"COMPLETE_READY: coverage={coverage:.2f} >= {cfg.final_completeness_ratio}, "
                f"valid={state.valid_count}, dust_ratio={dust_ratio:.2f} within limit; publish final board"
            )
            return ACTION_PUBLISH_FINAL

        # 5) The trade-off: deadline is near and a viable (possibly partial) set exists.
        if urgent:
            reasons.append(
                f"URGENT_PARTIAL_PUBLISH: days_to_repot={state.days_to_repot} <= {cfg.urgent_days_to_repot}; "
                f"coverage={coverage:.2f} below final threshold {cfg.final_completeness_ratio}; "
                "publish provisional board now with coverage evidence and supersede when remaining lots arrive"
            )
            return ACTION_PUBLISH_PROVISIONAL

        # 6) Not urgent and not complete: waiting is cheaper than publishing a gap-filled board.
        reasons.append(
            f"WAIT_FOR_COMPLETE_BATCH: coverage={coverage:.2f} < {cfg.final_completeness_ratio} and "
            f"deadline not urgent (days_to_repot={state.days_to_repot}); hold until the full species batch arrives"
        )
        return ACTION_HOLD_WAIT

    def order_publish_decisions(
        self, decisions: Sequence[SpeciesReleaseDecision]
    ) -> tuple[SpeciesReleaseDecision, ...]:
        """Assign deterministic publish sequence: highest deadline/readiness priority first."""
        publishable = [d for d in decisions if d.action in PUBLISH_ACTIONS]
        publishable.sort(key=lambda d: (-d.priority_score, d.species_group))
        return tuple(replace(decision, publish_sequence=idx) for idx, decision in enumerate(publishable, start=1))
