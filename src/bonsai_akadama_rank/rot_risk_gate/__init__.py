"""Cross-batch compaction root-rot drift monitoring and shard quarantine subpackage."""

from .contracts import (
    RotGateVerdict,
    RotRiskConfig,
    ShardHealthReport,
    StalePolicyRevisionError,
)
from .service import RotRiskGateService

__all__ = [
    "RotGateVerdict",
    "RotRiskConfig",
    "RotRiskGateService",
    "ShardHealthReport",
    "StalePolicyRevisionError",
]
