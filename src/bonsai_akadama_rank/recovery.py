"""Top-level recovery facade for the interrupted akadama evaluation incident.

The canonical implementation lives in
:mod:`bonsai_akadama_rank.soil_release_control`; this module re-exports the
coordinator, policy, manifest builders, and the end-to-end incident walkthrough
so callers can import the recovery entry point directly from the package root.
"""

from __future__ import annotations

from typing import Any, Mapping

from .pipeline import BonsaiRankPipeline
from .soil_release_control import (
    RecoveryCoordinator,
    RecoveryReport,
    ReleasePolicyConfig,
    ReleasePolicyService,
    SpeciesReleaseInput,
    build_dust_guard_manifest,
    build_incident_manifest,
    run_incident_walkthrough,
    run_performance_guard,
)

__all__ = [
    "RecoveryCoordinator",
    "RecoveryReport",
    "ReleasePolicyConfig",
    "ReleasePolicyService",
    "SpeciesReleaseInput",
    "build_dust_guard_manifest",
    "build_incident_manifest",
    "recover_manifest",
    "run_incident_walkthrough",
    "run_performance_guard",
]


def recover_manifest(
    manifest: Mapping[str, Any],
    pipeline: BonsaiRankPipeline | None = None,
    *,
    db_path: str = ":memory:",
    evidence_path: str | None = None,
    verify_parity: bool = True,
) -> dict[str, Any]:
    """Run a recovery manifest through the existing recommend interface and return its report."""
    owns_pipeline = pipeline is None
    active_pipeline = pipeline or BonsaiRankPipeline(db_path=db_path)
    try:
        policy = ReleasePolicyService(ReleasePolicyConfig.from_config(active_pipeline.release_config))
        coordinator = RecoveryCoordinator(active_pipeline, policy=policy, evidence_path=evidence_path)
        return coordinator.run_recovery(manifest, verify_parity=verify_parity).to_dict()
    finally:
        if owns_pipeline:
            active_pipeline.close()
