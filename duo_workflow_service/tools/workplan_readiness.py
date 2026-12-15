"""Deprecated import location. Moved into the workplan feature package.

Import from ``ai.features.plan.workplan.components.workplan_readiness`` instead.
"""

import warnings

from ai.features.plan.workplan.components.workplan_readiness import (
    WorkplanReadinessVerdict,
    WorkplanReadinessVerdictInput,
    readiness_verdict,
)

warnings.warn(
    "duo_workflow_service.tools.workplan_readiness has moved to "
    "ai.features.plan.workplan.components.workplan_readiness",
    DeprecationWarning,
    stacklevel=2,
)

__all__ = [
    "WorkplanReadinessVerdict",
    "WorkplanReadinessVerdictInput",
    "readiness_verdict",
]
