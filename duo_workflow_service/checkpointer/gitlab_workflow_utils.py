import base64
import json
import zlib
from enum import StrEnum
from typing import Any, Callable, Mapping, Optional
from urllib.parse import parse_qs, urlencode, urlparse, urlunparse

from langgraph.checkpoint.base import Checkpoint

from duo_workflow_service.entities import WorkflowStatusEnum
from duo_workflow_service.gitlab.http_client import checkpoint_decoder
from duo_workflow_service.json_encoder.encoder import dumps_checkpoint
from lib.internal_events.event_enum import EventPropertyEnum

STATUS_TO_EVENT_PROPERTY = {
    "finished": EventPropertyEnum.WORKFLOW_COMPLETED,
    "stopped": EventPropertyEnum.CANCELLED_BY_USER,
    "input_required": EventPropertyEnum.WORKFLOW_RESUME_BY_PLAN_AFTER_INPUT,
    "idle": EventPropertyEnum.WORKFLOW_RESUME_BY_PLAN_AFTER_INPUT,
    "plan_approval_required": EventPropertyEnum.WORKFLOW_RESUME_BY_PLAN_AFTER_APPROVAL,
}


class WorkflowStatusEventEnum(StrEnum):
    START = "start"
    FINISH = "finish"
    DROP = "drop"
    RESUME = "resume"
    PAUSE = "pause"
    STOP = "stop"
    RETRY = "retry"
    REQUIRE_INPUT = "require_input"
    IDLE = "idle"
    REQUIRE_PLAN_APPROVAL = "require_plan_approval"
    REQUIRE_TOOL_CALL_APPROVAL = "require_tool_call_approval"
    STOP_RECOVERY = "stop_recovery"  # DWS-internal only; never a valid Rails wire event


# Rails never recognizes STOP_RECOVERY as a status_event string — it must be
# translated to the one event Rails actually accepts leaving `stopped`. IDLE is
# translated per instance instead, see `status_projection.rails_status_event`.
INTERNAL_TO_RAILS_STATUS_EVENT = {
    WorkflowStatusEventEnum.STOP_RECOVERY: WorkflowStatusEventEnum.RETRY,
}


SUCCESSFUL_WORKFLOW_EXECUTION_STATUSES = [
    WorkflowStatusEventEnum.FINISH,
    WorkflowStatusEventEnum.STOP,
    WorkflowStatusEventEnum.REQUIRE_INPUT,
    WorkflowStatusEventEnum.IDLE,
    WorkflowStatusEventEnum.REQUIRE_PLAN_APPROVAL,
    WorkflowStatusEventEnum.REQUIRE_TOOL_CALL_APPROVAL,
]


class CheckpointSourceEnum(StrEnum):
    INPUT = "input"


def compress_checkpoint(data: Checkpoint) -> str:
    """Compress checkpoint using zlib compression and base64 encode.

    Args:
        data: The checkpoint dictionary to compress

    Returns:
        Base64-encoded compressed checkpoint string
    """
    json_str = dumps_checkpoint(dict(data))
    compressed = zlib.compress(json_str.encode("utf-8"))
    return base64.b64encode(compressed).decode("utf-8")


def uncompress_checkpoint(
    compressed_data: str,
    object_hook: Optional[Callable[[dict], Any]] = checkpoint_decoder,
) -> dict:
    """Uncompress compressed checkpoint data and decode it with ``object_hook``.

    Args:
        compressed_data: Base64-encoded zlib compressed string
        object_hook: JSON object hook. Defaults to ``checkpoint_decoder``, which rebuilds messages and ``Send``
            packets. Pass ``None`` to keep every object a plain dict.

    Returns:
        Uncompressed checkpoint dictionary
    """
    decoded = base64.b64decode(compressed_data.encode("utf-8"))
    uncompressed = zlib.decompress(decoded)
    return json.loads(uncompressed.decode("utf-8"), object_hook=object_hook)


def decode_gitlab_checkpoint_payload(
    checkpoint: Mapping[str, Any],
    object_hook: Optional[Callable[[dict], Any]] = checkpoint_decoder,
) -> dict:
    """Decode a GraphQL-shaped GitLab checkpoint into its inner checkpoint dict.

    The ``latest_checkpoint`` / ``first_checkpoint`` entries cached in ``WorkflowConfig``
    are stored verbatim from the GraphQL response and still encoded: newer instances
    (19.0+) send ``compressedCheckpoint``, older ones send ``checkpoint`` as a JSON string.
    ``object_hook`` works as in :func:`uncompress_checkpoint`.
    """
    if "compressedCheckpoint" in checkpoint:
        return uncompress_checkpoint(
            checkpoint["compressedCheckpoint"], object_hook=object_hook
        )
    return json.loads(checkpoint["checkpoint"], object_hook=object_hook)


# Statuses that are shown as RUNNING and never sent to Rails as a status event. RECOVERY is the engine's own marker that a
# turn that stopped, failed or lost its run is being continued: Rails already says running, and an event from it
# would move the session before the node that decides what the turn does next has run.
NOOP_WORKFLOW_STATUSES = [
    WorkflowStatusEnum.APPROVAL_ERROR,
    WorkflowStatusEnum.RECOVERY,
]

# Statuses where a session rests and takes a next free-text message: a gate's
# INPUT_REQUIRED or the chat engine's IDLE turn boundary. Approvals are not in
# it: they wait on a decision, not on a message.
AT_REST_STATUSES = frozenset(
    [
        WorkflowStatusEnum.INPUT_REQUIRED,
        WorkflowStatusEnum.IDLE,
    ]
)

BILLABLE_STATUSES = frozenset(
    [
        WorkflowStatusEnum.FINISHED,
        WorkflowStatusEnum.STOPPED,
        WorkflowStatusEnum.INPUT_REQUIRED,
        WorkflowStatusEnum.IDLE,
        WorkflowStatusEnum.TOOL_CALL_APPROVAL_REQUIRED,
        WorkflowStatusEnum.PLAN_APPROVAL_REQUIRED,
    ]
)

# Maps current checkpoint status to the rails workflow state machine's event (if applicable)
CHECKPOINT_STATUS_TO_STATUS_EVENT = {
    "FINISHED": WorkflowStatusEventEnum.FINISH,
    "FAILED": WorkflowStatusEventEnum.DROP,
    "STOPPED": WorkflowStatusEventEnum.STOP,
    "PAUSED": WorkflowStatusEventEnum.PAUSE,
    "INPUT_REQUIRED": WorkflowStatusEventEnum.REQUIRE_INPUT,
    "IDLE": WorkflowStatusEventEnum.IDLE,
    "PLAN_APPROVAL_REQUIRED": WorkflowStatusEventEnum.REQUIRE_PLAN_APPROVAL,
    "TOOL_CALL_APPROVAL_REQUIRED": WorkflowStatusEventEnum.REQUIRE_TOOL_CALL_APPROVAL,
}

# Status events that end the session, as opposed to pausing it awaiting the user. Only
# the top-level checkpoint lineage may send these; see `GitLabWorkflow.aput_writes`.
TERMINAL_WORKFLOW_STATUS_EVENTS = frozenset(
    [
        WorkflowStatusEventEnum.FINISH,
        WorkflowStatusEventEnum.DROP,
        WorkflowStatusEventEnum.STOP,
    ]
)

# Maps each billable status event, as sent to Rails, to the Rails workflow
# status it transitions the session to. `GitLabWorkflow._handle_completion` uses
# it to trust the locally cached last status event instead of re-reading the
# status from Rails, which may not reflect the transition yet (read-after-write
# race). The lookup key is the Rails-translated event
# (`status_projection.rails_status_event`), not the raw cached one, so IDLE only
# maps to IDLE on an instance that accepts the `idle` status event.
BILLABLE_STATUS_EVENT_TO_WORKFLOW_STATUS: dict[
    WorkflowStatusEventEnum, WorkflowStatusEnum
] = {
    WorkflowStatusEventEnum.FINISH: WorkflowStatusEnum.FINISHED,
    WorkflowStatusEventEnum.STOP: WorkflowStatusEnum.STOPPED,
    WorkflowStatusEventEnum.REQUIRE_INPUT: WorkflowStatusEnum.INPUT_REQUIRED,
    WorkflowStatusEventEnum.IDLE: WorkflowStatusEnum.IDLE,
    WorkflowStatusEventEnum.REQUIRE_TOOL_CALL_APPROVAL: WorkflowStatusEnum.TOOL_CALL_APPROVAL_REQUIRED,
    WorkflowStatusEventEnum.REQUIRE_PLAN_APPROVAL: WorkflowStatusEnum.PLAN_APPROVAL_REQUIRED,
}

# Maps WorkflowStatus(status key in LangGraph's WorkflowState) to checkpoint status.
# Checkpoint status represents status human-readable workflow status (displayed in the UI)
WORKFLOW_STATUS_TO_CHECKPOINT_STATUS = {
    **{
        WorkflowStatusEnum.EXECUTION: "RUNNING",
        WorkflowStatusEnum.ERROR: "FAILED",
        WorkflowStatusEnum.INPUT_REQUIRED: "INPUT_REQUIRED",
        WorkflowStatusEnum.IDLE: "IDLE",
        WorkflowStatusEnum.PLANNING: "RUNNING",
        WorkflowStatusEnum.PAUSED: "PAUSED",
        WorkflowStatusEnum.PLAN_APPROVAL_REQUIRED: "PLAN_APPROVAL_REQUIRED",
        WorkflowStatusEnum.NOT_STARTED: "CREATED",
        WorkflowStatusEnum.COMPLETED: "FINISHED",
        WorkflowStatusEnum.CANCELLED: "STOPPED",
        WorkflowStatusEnum.TOOL_CALL_APPROVAL_REQUIRED: "TOOL_CALL_APPROVAL_REQUIRED",
    },
    **dict.fromkeys(NOOP_WORKFLOW_STATUSES, "RUNNING"),
}


def add_compression_param(endpoint: str) -> str:
    """Add compression parameter to URL query string.

    Args:
        endpoint: URL string to modify

    Returns:
        URL with accept_compressed=true parameter added
    """
    parsed = urlparse(endpoint)
    # keep_blank_values: a blank `checkpoint_ns=` means the top-level lineage; dropping
    # it would turn that into the list endpoint's unfiltered "every lineage" default.
    params = parse_qs(parsed.query, keep_blank_values=True)
    params["accept_compressed"] = ["true"]

    new_query = urlencode(params, doseq=True)
    return urlunparse(parsed._replace(query=new_query))
