"""Feature-owned tools for the workplan flow."""

from langchain.tools import BaseTool

from .workplan_readiness import WorkplanReadinessVerdict, WorkplanReadinessVerdictInput
from .workplan_tracks import WorkplanPublishTracks, WorkplanPublishTracksInput

__all__ = [
    "FEATURE_TOOLS",
    "WorkplanPublishTracks",
    "WorkplanPublishTracksInput",
    "WorkplanReadinessVerdict",
    "WorkplanReadinessVerdictInput",
]

# Tools this feature owns, grouped by the agent privilege that gates them.
# The tools registry merges these into its privilege map at discovery time.
FEATURE_TOOLS: dict[str, list[type[BaseTool]]] = {
    "read_write_gitlab": [WorkplanPublishTracks, WorkplanReadinessVerdict],
}
