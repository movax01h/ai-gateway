"""Deprecated import location. Moved into the workplan feature package.

Import from ``ai.features.plan.workplan.components.workplan_tracks`` instead.
"""

import warnings

from ai.features.plan.workplan.components.workplan_tracks import (
    WorkplanPublishTracks,
    WorkplanPublishTracksInput,
    WorkplanTrack,
    plan_tracks,
)

warnings.warn(
    "duo_workflow_service.tools.workplan_tracks has moved to "
    "ai.features.plan.workplan.components.workplan_tracks",
    DeprecationWarning,
    stacklevel=2,
)

__all__ = [
    "WorkplanPublishTracks",
    "WorkplanPublishTracksInput",
    "WorkplanTrack",
    "plan_tracks",
]
