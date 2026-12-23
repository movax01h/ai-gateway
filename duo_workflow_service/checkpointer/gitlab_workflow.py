# pylint: disable=super-init-not-called,direct-environment-variable-reference,broad-exception-raised,attribute-defined-outside-init,too-many-lines

import asyncio
import base64
import functools
import json
import os
import time
import zlib
from collections import OrderedDict, defaultdict
from contextlib import AbstractAsyncContextManager
from dataclasses import dataclass, field
from enum import StrEnum
from http import HTTPStatus
from typing import (
    Any,
    AsyncIterator,
    Callable,
    Dict,
    Iterator,
    List,
    Mapping,
    NamedTuple,
    NoReturn,
    Optional,
    Sequence,
    Tuple,
    TypeVar,
    override,
)
from urllib.parse import urlencode

import structlog
from dependency_injector.wiring import Provide, inject
from gitlab_cloud_connector import CloudConnectorUser
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import ToolException
from langgraph.checkpoint.base import (
    ERROR,
    INTERRUPT,
    BaseCheckpointSaver,
    ChannelVersions,
    Checkpoint,
    CheckpointMetadata,
    CheckpointTuple,
)
from langgraph.checkpoint.memory import MemorySaver

from ai_gateway.container import ContainerApplication
from duo_workflow_service.audit_events.context import get_audit_collector
from duo_workflow_service.audit_events.event_types import SessionEndedEvent
from duo_workflow_service.audit_events.session_model import resolved_session_model
from duo_workflow_service.checkpointer.entry_dispatch import (
    EntryDispatchContext,
    InitialEntryDispatch,
    rails_status_dispatch,
)
from duo_workflow_service.checkpointer.gitlab_workflow_utils import (
    AT_REST_STATUSES,
    BILLABLE_STATUS_EVENT_TO_WORKFLOW_STATUS,
    BILLABLE_STATUSES,
    CHECKPOINT_STATUS_TO_STATUS_EVENT,
    NOOP_WORKFLOW_STATUSES,
    STATUS_TO_EVENT_PROPERTY,
    TERMINAL_WORKFLOW_STATUS_EVENTS,
    WORKFLOW_STATUS_TO_CHECKPOINT_STATUS,
    WorkflowStatusEventEnum,
    add_compression_param,
    compress_checkpoint,
    decode_gitlab_checkpoint_payload,
    uncompress_checkpoint,
)
from duo_workflow_service.checkpointer.mailbox_ledger import MailboxLedger
from duo_workflow_service.checkpointer.utils.serializer import CheckpointSerializer
from duo_workflow_service.checkpointer.write_mode import write_incremental_only
from duo_workflow_service.entities import WorkflowStatusEnum
from duo_workflow_service.errors.typing import (
    CheckpointAccessDeniedError,
    CheckpointFetchError,
    CheckpointRefusedError,
    CheckpointSaveError,
    InvalidRequestException,
    RunNotAdmittedError,
    UnrecoverableWorkflowException,
    WorkflowAlreadyFinishedException,
    find_model_boundary_refusal,
)
from duo_workflow_service.executor.action import ToolExceptionWithResponse
from duo_workflow_service.executor.outbox import OutgoingMessageTooLargeError
from duo_workflow_service.gitlab.executor_http_client import strip_url_query_strings
from duo_workflow_service.gitlab.gitlab_api import Checkpoint as GitLabCheckpoint
from duo_workflow_service.gitlab.gitlab_api import WorkflowConfig
from duo_workflow_service.gitlab.http_client import (
    GitlabHttpClient,
    GitLabHttpResponse,
    checkpoint_decoder,
    is_response_size_limit_error,
)
from duo_workflow_service.interceptors.authentication_interceptor import current_user
from duo_workflow_service.json_encoder.encoder import dumps_checkpoint
from duo_workflow_service.monitoring import duo_workflow_metrics
from duo_workflow_service.policies.tool_call_policy import (
    init_tool_call_policy_verdicts,
)
from duo_workflow_service.status_projection import rails_status_event
from duo_workflow_service.status_updater.gitlab_status_updater import (
    ForbiddenStatusEvent,
    GitLabStatusUpdater,
    SessionAlreadyStopped,
    UnsupportedStatusEvent,
)
from duo_workflow_service.tracking.duo_workflow_metrics import (
    SessionTypeEnum,
    session_type_context,
)
from duo_workflow_service.tracking.errors import log_exception
from duo_workflow_service.tracking.monitoring_context import current_monitoring_context
from duo_workflow_service.tracking.response_schema_tracking_context import (
    response_schema_tracking_results,
)
from duo_workflow_service.workflows.type_definitions import (
    AIO_CANCEL_BOUNDARY_TOKEN_EXPIRED,
    AIO_CANCEL_INFRA_STOP_WORKFLOW_REQUEST,
    AIO_CANCEL_SERVICE_ERROR,
    AIO_CANCEL_STOP_WORKFLOW_REQUEST,
    BOUNDARY_TOKEN_EXPIRED_DROP_REASON,
    cancel_message,
)
from lib.billing_events import BillingEvent, BillingEventService, ExecutionEnvironment
from lib.context import (
    build_orbit_session_summary_extras,
    build_tool_loop_session_summary_extras,
    current_model_metadata_context,
    has_llm_operations,
    init_llm_operations,
    init_orbit_counters,
    init_tool_loop_counters,
    is_orbit_tool,
)
from lib.context.approval_sources import init_approval_sources
from lib.context.tool_executions import get_tool_executions, init_tool_executions
from lib.events import GLReportingEventContext
from lib.feature_flags.context import FeatureFlag, is_feature_enabled
from lib.internal_events import InternalEventAdditionalProperties, InternalEventsClient
from lib.internal_events.event_enum import EventEnum, EventLabelEnum, EventPropertyEnum

T = TypeVar("T", bound=callable)  # type: ignore

_logger = structlog.stdlib.get_logger("workflow_checkpointer")

# Checkpoint save responses that reflect the user's or the session's state rather than a problem with the checkpoint
# we sent: an expired token, a blocked account, a workflow that no longer exists, or (status 0) a failure that kept the
# executor from getting a response, usually the network on the user's side (Workhorse also reports status 0 when its
# own request times out). Any other failure, for example a 400 for content Postgres cannot store or a 5xx, points at
# our payload or at GitLab and stays an error.
CHECKPOINT_SAVE_EXPECTED_FAILURE_STATUSES = frozenset({0, 401, 403, 404})

# Checkpoint save responses meaning the session has no access any more. Unlike a 5xx, no later save can succeed,
# so the flow stops instead of spending model calls whose results cannot be saved.
CHECKPOINT_SAVE_ACCESS_DENIED_STATUSES = frozenset({401, 403})

# Floor for the adaptive page-size shrink in `_iter_checkpoint_pages`.
_MIN_CHECKPOINT_PAGE_SIZE = 1

# The most rows GitLab takes in one `checkpoint_writes_batch` request: it answers 400 above this
# (`MAX_WRITES_PER_BATCH` in `CreateCheckpointWriteBatchService`). `aput_writes` sends longer batches in chunks.
_MAX_CHECKPOINT_WRITES_PER_BATCH = 10

# LangGraph's checkpoint namespace for the top-level graph; every nested subgraph
# invocation (e.g. a delegated subagent) runs under its own non-blank namespace.
TOP_LEVEL_CHECKPOINT_NS = ""

# The statuses a session waits on the user in, each with the event that puts the session back in it.
_WAITING_STATUS_EVENTS = {
    status: CHECKPOINT_STATUS_TO_STATUS_EVENT[status]
    for status in (
        "INPUT_REQUIRED",
        "PLAN_APPROVAL_REQUIRED",
        "TOOL_CALL_APPROVAL_REQUIRED",
    )
}


def _latest_interrupts(
    pending_writes: Sequence[Tuple[int, str, str, Any]],
) -> list[Tuple[str, str, Any]]:
    """The stored writes as LangGraph keeps them: each task's latest interrupt write, and none once it was cleared.

    LangGraph keeps one interrupt write per task and replaces it when the task pauses again. GitLab adds a row each
    time and never removes one, so a task's rows are read in the order they were added, and the last interrupt row
    decides. A task whose interrupt was cleared has a last row with no interrupts in it, which an older gateway
    reads as nothing new. Writes on other channels are kept as they are.

    Args:
        pending_writes: Each stored write as its row ID, task, channel and value.
    """
    latest = {
        task: write_id
        for write_id, task, channel, _ in sorted(
            pending_writes, key=lambda write: write[0]
        )
        if channel == INTERRUPT
    }
    return [
        (task, channel, value)
        for write_id, task, channel, value in pending_writes
        if channel != INTERRUPT or (latest[task] == write_id and value)
    ]


# How many nested lineages keep a delta baseline in memory at once. A session can
# dispatch an unbounded number of them, and each baseline copies its lineage's channel
# values, so the least recently used are trimmed.
#
# Nothing structurally caps concurrent dispatches (`max_delegations` counts a session's
# delegations, not simultaneous ones), so this bound can in principle be exceeded by a
# single supervisor turn delegating to more than 16 subagents at once. Past it, writes
# stay correct but degrade to full snapshots — each trim is logged, so it is observable.
MAX_NESTED_INCREMENTAL_BASELINES = 16

# Only a rewrite of these channels starts a checkpoint group. A rewrite of any other
# channel writes a single-channel compaction blob, as a scalar change does.
_GROUP_START_CHANNELS = frozenset({"ui_chat_log", "conversation_history"})


class _FlushPoint(StrEnum):
    """When a deferred status event may be sent to Rails.

    ``aput_writes`` never PATCHes a status directly: the transition must not
    fire before the checkpoint backing it is durable, or a listener on the
    transition reads state that is not there yet.

    ``ON_NEXT_CHECKPOINT`` is released only by the ``aput`` carrying the same
    ``checkpoint_id`` the deferring ``aput_writes`` saw — the first checkpoint
    that can contain those writes, not merely the next save to complete.
    """

    ON_NEXT_CHECKPOINT = "on_next_checkpoint"
    ON_COMPLETION = "on_completion"


def _flush_point_for(status: WorkflowStatusEventEnum) -> _FlushPoint:
    """Every status is deferred; only FINISH waits for the terminal checkpoint."""
    if status == WorkflowStatusEventEnum.FINISH:
        return _FlushPoint.ON_COMPLETION
    return _FlushPoint.ON_NEXT_CHECKPOINT


# The flush points a clean completion drains, in order: FINISH by design, then
# the rest as a backstop. The single source of truth for both sending the
# completion PATCHes and predicting the status they leave cached for billing.
_COMPLETION_FLUSH_POINTS = (_FlushPoint.ON_COMPLETION, _FlushPoint.ON_NEXT_CHECKPOINT)

# The statuses Rails reports while a run is coming (`created`) or under way (`running`). Nothing but a run clears them,
# so an entry that fails before it is admitted drops the session instead of leaving it (see `_exit_without_admission`).
_RAILS_STATUSES_THAT_WAIT_ON_A_RUN = frozenset({"CREATED", "RUNNING"})

# The statuses Rails takes a `stop` from (`event :stop` in `Ai::DuoWorkflows::Workflow`): all but the ones a session
# ends in. A user stop before admission is sent from any of them (see `_exit_without_admission`).
_RAILS_STATUSES_THAT_TAKE_A_STOP = frozenset(
    {
        "CREATED",
        "RUNNING",
        "PAUSED",
        "INPUT_REQUIRED",
        "PLAN_APPROVAL_REQUIRED",
        "TOOL_CALL_APPROVAL_REQUIRED",
        "IDLE",
    }
)

# The session type an entry's status event starts. A stop-recovery is sent to Rails as a `retry`.
_SESSION_TYPE_BY_ENTRY_EVENT: dict[WorkflowStatusEventEnum, SessionTypeEnum] = {
    WorkflowStatusEventEnum.START: SessionTypeEnum.START,
    WorkflowStatusEventEnum.RETRY: SessionTypeEnum.RETRY,
    WorkflowStatusEventEnum.RESUME: SessionTypeEnum.RESUME,
    WorkflowStatusEventEnum.STOP_RECOVERY: SessionTypeEnum.RETRY,
}

# What an admitted entry is tracked as, by its status event. A stop-recovery is recorded in Rails as a `retry`, so it
# reuses the RETRY tracking labels: still an accurate description of what Rails recorded.
_ENTRY_EVENT_TRACKING: dict[
    WorkflowStatusEventEnum, tuple[EventLabelEnum, EventEnum]
] = {
    WorkflowStatusEventEnum.START: (
        EventLabelEnum.WORKFLOW_START_LABEL,
        EventEnum.WORKFLOW_START,
    ),
    WorkflowStatusEventEnum.RETRY: (
        EventLabelEnum.WORKFLOW_RESUME_LABEL,
        EventEnum.WORKFLOW_RETRY,
    ),
    WorkflowStatusEventEnum.RESUME: (
        EventLabelEnum.WORKFLOW_RESUME_LABEL,
        EventEnum.WORKFLOW_RESUME,
    ),
    WorkflowStatusEventEnum.STOP_RECOVERY: (
        EventLabelEnum.WORKFLOW_RESUME_LABEL,
        EventEnum.WORKFLOW_RETRY,
    ),
}


def _requested_checkpoint_ns(config: RunnableConfig) -> str:
    """The lineage LangGraph is resolving: blank for the top-level graph, otherwise a nested subgraph invocation.

    One ``GitLabWorkflow`` is the checkpointer for all of them at once, so every lookup, write and delta baseline is
    scoped by this — an unscoped lookup for a nested lineage is satisfied by the top-level graph's own checkpoint.
    """
    return (
        config.get("configurable", {}).get("checkpoint_ns") or TOP_LEVEL_CHECKPOINT_NS
    )


def _checkpoint_ns_of(gl_checkpoint: Mapping[str, Any]) -> str:
    """A fetched checkpoint's own namespace.

    Rails stores the top-level lineage as ``NULL``, and instances that predate ``checkpoint_ns`` omit the field.
    """
    return gl_checkpoint.get("checkpoint_ns") or TOP_LEVEL_CHECKPOINT_NS


def not_implemented_sync_method(func: T) -> T:
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        raise NotImplementedError(
            "The GitLabSaver does not support synchronous methods. "
        )

    return wrapper  # type: ignore


PROPERTY_MAX_LENGTH = 1000


def _attribute_dirty(
    attribute: str, writes: Sequence[Tuple[str, Any]]
) -> tuple[bool, Any]:
    if not writes:
        return False, None

    for node_name, node_write in writes:
        if node_name == attribute:
            return True, node_write

    return False, None


class Delta(NamedTuple):
    values: dict | list
    is_append: bool


@dataclass
class _IncrementalCheckpointState:
    """Delta-encoding bookkeeping for the incremental-checkpoint write path, for one checkpoint namespace.

    Together these fields cache *the last checkpoint written to (or read from) one lineage*, which ``aput`` needs in
    order to emit channel blobs as deltas against it rather than as full snapshots. They are only meaningful when the
    client supports ``incremental_checkpoints``; see ``_serialize_channel_blobs`` for how the cache is consumed and
    ``_hydrate_incremental_state`` for how it is restored after a gateway restart. One instance exists per
    ``checkpoint_ns`` (see ``GitLabWorkflow._incremental_state_for``).
    """

    prev_channel_values: Dict[str, Any] = field(default_factory=dict)
    prev_checkpoint_id: Optional[str] = None
    current_thread: int = 0


def _get_orbit_tool_calls(checkpoint: Checkpoint) -> bool:
    """Check if any Orbit tools were called in the checkpoint state."""
    channel_values = checkpoint.get("channel_values", {})
    ui_chat_log = channel_values.get("ui_chat_log", [])
    return any(
        is_orbit_tool((entry.get("tool_info") or {}).get("name", ""))
        for entry in ui_chat_log
    )


def _list_delta(prev: List[Any], current: List[Any]) -> Optional[Delta]:
    """Compute a delta for a list channel.

    Returns a Delta(values, is_append) or None if unchanged. is_append=True means values is only the newly appended
    tail; is_append=False means values is the full current list (shrink, reorder, or content change).
    """
    if len(current) > len(prev) and current[: len(prev)] == prev:
        return Delta(current[len(prev) :], True)
    if current != prev:
        return Delta(current, False)
    return None


def _dict_of_list_delta(
    prev: Dict[str, Any], current: Dict[str, Any]
) -> Optional[Delta]:
    """Compute a delta for a dict channel (e.g. conversation_history, last_human_input).

    Returns a Delta(values, is_append) or None if unchanged. is_append=True means values is a per-key dict of only newly
    appended items (or changed non-list values); is_append=False means values is the full current dict, which the reader
    substitutes rather than merges.

    Only keys present in the delta are written on the read side (see ChannelValuesReconstructor#append in Rails), so a
    dropped key can only be expressed as a full replacement. This matters for wholesale-replaced dict channels such as
    last_human_input, whose key set comes from the events API and can differ between events; agent-keyed channels like
    conversation_history only ever gain keys.
    """
    if prev.keys() - current.keys():
        return Delta(current, False)

    delta: Dict[str, Any] = {}
    for key, val in current.items():
        prev_val = prev.get(key)
        if isinstance(val, list) and isinstance(prev_val, list):
            list_delta = _list_delta(prev_val, val)
            if list_delta is None:
                continue
            if list_delta.is_append:
                delta[key] = list_delta.values
            else:
                return Delta(current, False)
        elif val != prev_val:
            delta[key] = val

    if not delta:
        return None
    return Delta(delta, True)


def _serialize_channel_blobs(
    checkpoint: Checkpoint,
    new_versions: ChannelVersions,
    prev_channel_values: Dict[str, Any],
    *,
    force_rewrite: bool = False,
) -> Tuple[List[Dict[str, Any]], set[str]]:
    """Serialize only the channels that changed in this step as blobs.

    Uses new_versions to identify changed channels; every channel is blobbed regardless of type, so a reader that has
    only the blobs (no full checkpoint row) can rebuild the whole state. Each blob carries a step_action field
    ("conversation" for deltas, "compaction" for full replacements) which is the authoritative append-vs-replace signal
    for Rails. current_thread in the payload is a grouping hint only — it cannot be used as the sole signal because it
    resets to 0 on gateway restart, whereas step_action is derived from the actual channel values and remains correct
    regardless.

    When force_rewrite is True, delta computation is skipped and each blob is serialized as a full replacement with
    step_action='compaction'. The returned set is then empty — the caller asked for the rewrite and is responsible for
    bumping current_thread itself.

    Returns (blobs, rewritten) where rewritten holds the list and dict channels in which delta analysis found a shrink
    or non-prefix change.
    """
    channel_values = checkpoint.get("channel_values", {})
    blobs = []
    rewritten: set[str] = set()

    for channel, version in new_versions.items():
        if channel not in channel_values:
            _logger.warning(
                "Channel declared changed in new_versions but absent from channel_values",
                channel=channel,
            )
            continue

        val = channel_values[channel]
        prev = prev_channel_values.get(channel)
        step_action = "compaction"

        if force_rewrite:
            pass
        elif isinstance(val, list) and isinstance(prev, list):
            delta = _list_delta(prev, val)
            if delta is None:
                continue
            new_val, is_append = delta
            if is_append:
                val = new_val
                step_action = "conversation"
            else:
                rewritten.add(channel)
        elif isinstance(val, dict) and isinstance(prev, dict):
            dict_delta = _dict_of_list_delta(prev, val)
            if dict_delta is None:
                continue
            new_val, is_append = dict_delta
            if is_append:
                val = new_val
                step_action = "conversation"
            else:
                rewritten.add(channel)

        # Encode with CustomEncoder JSON (not the langgraph msgpack serde) so blob
        # deltas match the header's channel_values representation, which Rails stores
        # as JSON via compress_checkpoint. That keeps reconstruction (which merges
        # blobs onto the JSON header) consistent and lets Rails decode without
        # reimplementing langgraph's msgpack extension types.
        bval = dumps_checkpoint(val).encode("utf-8")
        blobs.append(
            {
                "channel": channel,
                "version": str(version),
                "data": base64.b64encode(zlib.compress(bval)).decode("utf-8"),
                "write_type": "json",
                "step_action": step_action,
            }
        )

    return blobs, rewritten


def _serialize_all_channels_full(
    checkpoint: Checkpoint,
) -> List[Dict[str, Any]]:
    """Serialize every channel as a full ``compaction`` snapshot.

    Emitted at the start of a new current_thread group so the group is self-contained:
    reconstruction folds these full snapshots plus the group's later ``conversation``
    deltas, without depending on a previous group or the full-checkpoint header (see
    https://gitlab.com/gitlab-org/gitlab/-/issues/605653). JSON encoding mirrors
    _serialize_channel_blobs. Versions come from the checkpoint (not new_versions),
    since unchanged channels must be re-seeded too.
    """
    channel_values = checkpoint.get("channel_values", {})
    channel_versions = checkpoint.get("channel_versions", {})
    blobs = []

    for channel, val in channel_values.items():
        bval = dumps_checkpoint(val).encode("utf-8")
        blobs.append(
            {
                "channel": channel,
                "version": str(channel_versions.get(channel) or ""),
                "data": base64.b64encode(zlib.compress(bval)).decode("utf-8"),
                "write_type": "json",
                "step_action": "compaction",
            }
        )

    return blobs


class GitLabWorkflow(BaseCheckpointSaver[Any], AbstractAsyncContextManager[Any]):  # pylint: disable=too-many-instance-attributes
    _client: GitlabHttpClient
    _logger: structlog.stdlib.BoundLogger
    _workflow_config: WorkflowConfig

    @inject
    def __init__(
        self,
        client: GitlabHttpClient,
        workflow_id: str,
        workflow_type: GLReportingEventContext,
        workflow_config: WorkflowConfig,
        gitlab_status_update_callback: (
            Callable[[WorkflowStatusEventEnum], NoReturn] | None
        ) = None,
        initial_entry_dispatch: InitialEntryDispatch = rails_status_dispatch,
        on_session_stopped: Optional[Callable[[], None]] = None,
        internal_event_client: InternalEventsClient = Provide[
            ContainerApplication.internal_event.client
        ],
        billing_event_service: BillingEventService = Provide[
            ContainerApplication.billing_event.service
        ],
    ):
        self._offline_mode = os.getenv("USE_MEMSAVER")
        self._billing_event_emitted = False
        self._client = client
        self._workflow_id = workflow_id
        self._status_handler = GitLabStatusUpdater(
            client, status_update_callback=gitlab_status_update_callback
        )
        self._logger = structlog.stdlib.get_logger("workflow_checkpointer")
        self._workflow_type = workflow_type
        self._workflow_config = workflow_config
        self._initial_entry_dispatch = initial_entry_dispatch
        self._internal_event_client = internal_event_client
        self._billing_event_service = billing_event_service
        self._orbit_called = False
        # Statuses seen in aput_writes, held until their backing checkpoint is
        # durable. ON_NEXT_CHECKPOINT entries also record the checkpoint_id the
        # deferring aput_writes saw: only the aput arriving with that id builds on
        # those writes, so only it can release the status. A None id is the first
        # super-step (no parent checkpoint yet); the completion backstop releases it.
        self._deferred_statuses: dict[
            WorkflowStatusEventEnum, tuple[_FlushPoint, str | None]
        ] = {}
        # The last status event passed to `_update_workflow_status`, cached
        # untranslated: `rails_status_event` maps it to what Rails receives.
        self._last_status_event: Optional[WorkflowStatusEventEnum] = None
        # Whether the run waits for the flow to admit it (see `admit`). Until then it may not write to the session
        # (`RunNotAdmittedError`), and it ends as a run that never ran (`_exit_without_admission`).
        self._awaiting_admission = True
        # Whether sending the entry's status event failed without Rails refusing it, so Rails may have recorded it.
        self._entry_send_failed = False
        self._initial_event_property: Optional[EventPropertyEnum] = None
        self.serde = CheckpointSerializer()
        # Delta state per checkpoint namespace, in least-recently-used order: one
        # checkpointer serves the top-level graph and every nested run it dispatches.
        self._incremental_state: OrderedDict[str, _IncrementalCheckpointState] = (
            OrderedDict()
        )
        # What it takes to keep a paused step's stored interrupts right, by checkpoint
        # ID: the tasks whose stored interrupt still waits, the ones among them whose
        # interrupt was resolved in this request, and the steps in which a task paused
        # in this request. A step with a pause stays open, so only there is a resolved
        # interrupt cleared. In any other step the resolved ones are left alone.
        self._paused_tasks: dict[str, set[str]] = defaultdict(set)
        self._resolved_tasks: dict[str, set[str]] = defaultdict(set)
        self._steps_with_a_pause: set[str] = set()
        # The ID of the newest top-level checkpoint GitLab stored for this run. The workflow config holds the tip
        # from before the run, so once the run has saved a checkpoint, this one is the latest.
        self._newest_saved_checkpoint_id: Optional[str] = None
        # Top-level saves that named mailbox rows and got no success, oldest first. GitLab may hold one (an answer
        # lost after the commit), and then its rows are consumed, so the latest checkpoint is the newest one it holds.
        self._unconfirmed_carrying_saves: list[str] = []
        self._mailbox_ledger = MailboxLedger()
        # Told when GitLab refuses a save that names a row, which it does when the session was stopped.
        self._on_session_stopped = on_session_stopped
        # GitLab refused a save because the session was stopped. The run ends as stopped then, whatever cancelled it.
        self._stopped_by_gitlab = False

    def report_consumed_rows(
        self, rows_claimed_by: Callable[[str], Sequence[str]]
    ) -> None:
        """Name the mailbox rows a task claimed in the save of the first checkpoint that holds what the task rendered.

        The saver is made before the run has an inbox, so the run calls this when it enters.
        """
        self._mailbox_ledger.bind(rows_claimed_by)

    @override
    @not_implemented_sync_method
    def get_tuple(self, config: RunnableConfig) -> Optional[CheckpointTuple]:
        return None

    @override
    @not_implemented_sync_method
    def list(
        self,
        config: Optional[RunnableConfig],
        *,
        filter: Optional[Dict[str, Any]] = None,
        before: Optional[RunnableConfig] = None,
        limit: Optional[int] = None,
    ) -> Iterator[CheckpointTuple]:
        return iter([])

    @override
    @not_implemented_sync_method
    def put(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
    ) -> RunnableConfig:
        return RunnableConfig()

    @override
    @not_implemented_sync_method
    def put_writes(
        self,
        config: RunnableConfig,
        writes: Sequence[Tuple[str, Any]],
        task_id: str,
        task_path: str = "",
        # We are ignoring this parameter for now since we don't care for the order the pending writes are fetched in
    ) -> None:
        return

    async def _update_workflow_status(
        self, status: WorkflowStatusEventEnum, drop_reason: Optional[str] = None
    ) -> None:
        self._last_status_event = status

        if self._offline_mode:
            return

        rails_status = rails_status_event(status)
        if drop_reason is None:
            await self._status_handler.update_workflow_status(
                self._workflow_id, rails_status
            )
        else:
            await self._status_handler.update_workflow_status(
                self._workflow_id, rails_status, drop_reason=drop_reason
            )

    def _track_internal_event(
        self,
        event_name: EventEnum,
        additional_properties: InternalEventAdditionalProperties,
    ) -> None:
        if self._offline_mode:
            return

        self._record_metric(
            event_name=event_name,
            additional_properties=additional_properties,
        )

        self._logger.info("Tracking Internal event %s", event_name.value)
        self._internal_event_client.track_event(
            event_name=event_name.value,
            additional_properties=additional_properties,
            category=self._workflow_type.value,
        )

    def _record_metric(
        self,
        event_name: EventEnum,
        additional_properties: InternalEventAdditionalProperties,
    ) -> None:
        """Records metrics to prometheus for real-time monitoring."""

        # For flow start events
        if event_name == EventEnum.WORKFLOW_START:
            duo_workflow_metrics.count_agent_platform_session_start(
                flow_type=self._workflow_type.value,
            )

        # For flow retry events
        if event_name == EventEnum.WORKFLOW_RETRY:
            duo_workflow_metrics.count_agent_platform_session_retry(
                flow_type=self._workflow_type.value,
            )

        # For flow reject events
        if event_name == EventEnum.WORKFLOW_REJECT:
            duo_workflow_metrics.count_agent_platform_session_reject(
                flow_type=self._workflow_type.value,
            )

        # For flow resume events
        if event_name == EventEnum.WORKFLOW_RESUME:
            duo_workflow_metrics.count_agent_platform_session_resume(
                flow_type=self._workflow_type.value,
            )

        # For session success events. A run the model boundary ends at its token's expiry is tracked as a success for
        # Snowplow, but it is not a flow that finished, so it is not counted here.
        if (
            event_name == EventEnum.WORKFLOW_FINISH_SUCCESS
            and additional_properties.property != EventPropertyEnum.TOKEN_EXPIRED.value
        ):
            duo_workflow_metrics.count_agent_platform_session_success(
                flow_type=self._workflow_type.value,
            )

        if event_name == EventEnum.WORKFLOW_FINISH_FAILURE:
            error_type = additional_properties.extra.get("error_type", "unknown")
            if not error_type or error_type == "str":
                error_type = "unknown"
            duo_workflow_metrics.count_agent_platform_session_failure(
                flow_type=self._workflow_type.value,
                failure_reason=error_type,
            )

        if event_name == EventEnum.WORKFLOW_ABORTED:
            duo_workflow_metrics.count_agent_platform_session_abort(
                flow_type=self._workflow_type.value,
            )

    @override
    async def __aenter__(self) -> BaseCheckpointSaver:
        try:
            if self._offline_mode:
                return MemorySaver()

            init_llm_operations()

            response_schema_tracking_results.set({})

            init_tool_executions()

            init_approval_sources()

            init_tool_call_policy_verdicts()

            init_orbit_counters()

            init_tool_loop_counters()

            self._flow_start_time = time.time()

            config: RunnableConfig = {"configurable": {}}
            (
                self.initial_status_event,
                self._initial_event_property,
            ) = await self._get_initial_status_event(config)
            # The session type labels a failure before the run is admitted too.
            if session_type := _SESSION_TYPE_BY_ENTRY_EVENT.get(
                self.initial_status_event
            ):
                session_type_context.set(session_type.value)

            # With the flag on, the event is sent once the run is admitted (`admit`), so an entry the flow refuses
            # leaves Rails as it found it. Off, Rails hears the entry now, as before, and `admit` has nothing left to
            # send.
            if not is_feature_enabled(FeatureFlag.DAP_SEND_ENTRY_STATUS_ON_ADMISSION):
                await self.admit()

            return self
        except WorkflowAlreadyFinishedException as e:
            # Not a failure and not a rejection: the session simply has no work
            # left. Skip both the WORKFLOW_REJECT tracking below and the DROP in
            # the generic handler — dropping would move a `finished` session to
            # `failed`.
            self._logger.info(
                "Session already finished; ending the run without executing the graph",
                workflow_id=self._workflow_id,
            )
            raise e
        except SessionAlreadyStopped as e:
            # Rails stopped the session before this run reached it, e.g. a newer
            # session superseded it. Not a rejection: skip the WORKFLOW_REJECT
            # tracking and leave the `stopped` session as it is.
            self._logger.info(
                "Session already stopped; ending the run without executing the graph",
                workflow_id=self._workflow_id,
                status_event=e.status_event,
            )
            raise e
        except (
            UnsupportedStatusEvent,
            ForbiddenStatusEvent,
            UnrecoverableWorkflowException,
        ) as e:
            self._track_rejected_entry(e)
            raise e
        except Exception as e:
            failure_properties = InternalEventAdditionalProperties(
                label=EventLabelEnum.WORKFLOW_FINISH_LABEL.value,
                property=repr(e)[:PROPERTY_MAX_LENGTH],
                value=self._workflow_id,
                error_type=type(e).__name__,
            )
            log_exception(e, extra={"additional_properties": str(failure_properties)})
            self._track_internal_event(
                event_name=EventEnum.WORKFLOW_FINISH_FAILURE,
                additional_properties=failure_properties,
            )

            try:
                await self._update_workflow_status(WorkflowStatusEventEnum.DROP)
            except Exception as status_error:
                log_exception(
                    status_error,
                    extra={
                        "workflow_id": self._workflow_id,
                        "context": "Failed to update workflow status during startup error",
                    },
                )

            raise

    async def admit(self) -> None:
        """Send the entry's status event, once the flow has admitted the run and before the graph runs.

        The event is chosen on entry, but a flow can still refuse the entry after that, for example a chat turn that
        the dispatch table rejects. Sending it only now keeps Rails where it was for a refused entry, instead of
        moving it and reconciling it back. Rails can still refuse the transition itself, which rejects the entry as it
        did on entry.

        Without ``dap_send_entry_status_on_admission``, ``__aenter__`` admits every run on entry, as before, so the call
        before the graph runs has nothing left to send.

        Any other failure to send the event, such as a 5xx or an executor timeout, doesn't prove that Rails missed it,
        so the run's exit sends a best-effort ``drop``, as on entry.

        Until the run is admitted it may not write to the session: ``aput`` and ``aput_writes`` raise
        ``RunNotAdmittedError``.

        Raises:
            UnsupportedStatusEvent: Rails refused the transition. The caller tracks the rejection.
            ForbiddenStatusEvent: Rails refused the transition for this user. The caller tracks the rejection.
        """
        if not self._awaiting_admission:
            return

        event = self.initial_status_event
        try:
            await self._update_workflow_status(event)
        except (UnsupportedStatusEvent, ForbiddenStatusEvent):
            raise
        except BaseException:
            # A cancellation too: the send may have reached Rails before the run was cancelled.
            self._entry_send_failed = True
            raise
        self._awaiting_admission = False

        if (
            tracked := _ENTRY_EVENT_TRACKING.get(event)
        ) and self._initial_event_property:
            label, event_name = tracked
            self._track_internal_event(
                event_name=event_name,
                additional_properties=InternalEventAdditionalProperties(
                    label=label.value,
                    property=self._initial_event_property.value,
                    value=self._workflow_id,
                ),
            )
            if get_audit_collector():
                self._session_start_time = time.monotonic()

    def _refuse_a_write_before_admission(self) -> None:
        """Refuse a write from a run that the flow hasn't admitted, see ``RunNotAdmittedError``."""
        if self._awaiting_admission:
            raise RunNotAdmittedError(
                "The run was never admitted, so it may not write to the session."
            )

    async def _get_initial_status_event(
        self,
        config: RunnableConfig,  # pylint: disable=unused-argument
    ) -> tuple[WorkflowStatusEventEnum, EventPropertyEnum]:
        """Determine the workflow status event and event property.

        The archived session-viability guard applies to every entry.
        Classification of a viable entry is delegated to the
        ``initial_entry_dispatch`` strategy — ``rails_status_dispatch`` by
        default, the legacy Rails-status-driven dispatch.

        Args:
            config: The runnable configuration for the workflow.

        Returns:
            A tuple containing:
                - WorkflowStatusEventEnum: The status event (START, RESUME, or RETRY)
                - EventPropertyEnum: The associated event property for tracking

        Raises:
            UnrecoverableWorkflowException: If the workflow is archived.
            UnsupportedStatusEvent: If a `created` workflow already has checkpoints.
            WorkflowAlreadyFinishedException: If the workflow already finished.
        """
        if self._workflow_config["archived"]:
            error_msg = (
                "Archived workflow can not be executed. Please create a new workflow."
            )
            raise UnrecoverableWorkflowException(error_msg) from UnsupportedStatusEvent(
                error_msg
            )

        return await self._initial_entry_dispatch(
            EntryDispatchContext(
                workflow_config=self._workflow_config,
                logger=self._logger,
            )
        )

    def _capture_audit_session_ended(self, exc_type, exc_value):
        collector = get_audit_collector()
        if not collector:
            return

        audit_status = "success"
        if exc_type:
            audit_status = "failure"
            if isinstance(exc_value, SessionAlreadyStopped):
                # Rails stopped the session during the run, so it ended as a stop.
                audit_status = "stopped"
            elif isinstance(
                exc_value, (asyncio.exceptions.CancelledError, CheckpointRefusedError)
            ):
                # Both stop kinds audit as "stopped": an infra stop used to arrive as
                # AIO_CANCEL_STOP_WORKFLOW_REQUEST, and
                # `ai_agent_session_ended.details.status` is a documented compliance field
                # (GA since 19.0) that customers can stream externally. A stop that arrives
                # while LangGraph unwinds, or a save refused because GitLab stopped the
                # session, audits as "stopped" too; before `_stop_kind` it audited as
                # "aborted" or "failure".
                is_stop_request = self._stop_kind(exc_value) in (
                    AIO_CANCEL_STOP_WORKFLOW_REQUEST,
                    AIO_CANCEL_INFRA_STOP_WORKFLOW_REQUEST,
                )
                if (
                    is_stop_request
                    or cancel_message(exc_value) == AIO_CANCEL_BOUNDARY_TOKEN_EXPIRED
                ):
                    audit_status = "stopped"
                elif isinstance(exc_value, asyncio.exceptions.CancelledError):
                    audit_status = "aborted"
        duration = None
        start = getattr(self, "_session_start_time", None)
        if start:
            duration = round(time.monotonic() - start, 3)
        # Read at session end, so a model routed after session start is the one recorded.
        model_name, model_identifier = resolved_session_model()
        collector.capture(
            SessionEndedEvent(
                workflow_id=self._workflow_id,
                status=audit_status,
                duration_seconds=duration,
                error_message=str(exc_value) if exc_value else None,
                model_name=model_name,
                model_identifier=model_identifier,
            )
        )

    def _session_ending(
        self,
        exc_type: Optional[type[BaseException]],
        exc_value: Optional[BaseException],
        status: Optional[str] = None,
    ) -> str:
        """Classify how a session ended, from the exception reaching ``__aexit__``.

        Mirrors ``_capture_audit_session_ended``'s classification. Only the stop
        detection is shared, on purpose, through ``_stop_kind``: a stop must read
        the same in telemetry and in the compliance field. The rest stays separate,
        so other telemetry changes don't touch that documented field.

        ``status`` is the Rails status, passed on the clean path only. A user stop
        that the graph handles gracefully raises nothing, so it arrives here with
        no exception and is indistinguishable from a normal finish by exception
        alone -- only the status tells the two apart. ``idle`` marks a turn that
        ended with the session still open, so it is not a session ending.
        """
        if not exc_type:
            if status == "stopped":
                return "stopped"
            if status == WorkflowStatusEnum.IDLE:
                return "idle"
            return "success"
        # A refused save of a session GitLab stopped ends it as a stop, under sync durability too.
        is_stop_request = self._stop_kind(exc_value) in (
            AIO_CANCEL_STOP_WORKFLOW_REQUEST,
            AIO_CANCEL_INFRA_STOP_WORKFLOW_REQUEST,
        )
        # Rails stopping the session during the run ends it as a stop, like a stop request.
        if (
            is_stop_request
            or isinstance(exc_value, SessionAlreadyStopped)
            or cancel_message(exc_value) == AIO_CANCEL_BOUNDARY_TOKEN_EXPIRED
        ):
            return "stopped"
        if isinstance(exc_value, asyncio.exceptions.CancelledError):
            return "aborted"
        return "failure"

    def _track_tool_loop_session_summary(
        self, exc_type=None, exc_value=None, status: Optional[str] = None
    ) -> None:
        """Emit the repeated-tool-call summary for a session that has ended.

        Called once from ``_track_workflow_completion``, which is reached on every
        non-resumable ending and therefore covers the failure endings a tool loop
        actually produces (``GraphRecursionError``, ``AgentStuckError``) as well
        as a clean finish. Safe to call there -- the counters are only written by
        ``ToolNode`` during the graph stream, which has fully unwound by the time
        ``__aexit__`` runs.

        Deliberately not reached for endings that leave the session resumable
        (infrastructure stop, ``InvalidRequestException``): the counters reset on
        resume, so emitting there would report a fragment of the session and
        double-count once the client reconnects.
        """
        extras = build_tool_loop_session_summary_extras(
            self._workflow_id, self._workflow_type.value
        )
        if extras is None:
            return

        # label/property are intentionally omitted: they are validator-required
        # placeholders that will be dropped once the schema is published. See
        # duo_workflow_tool_loop_session_summary.yml and
        # https://gitlab.com/gitlab-org/gitlab/-/work_items/596959
        self._track_internal_event(
            EventEnum.WORKFLOW_TOOL_LOOP_SESSION_SUMMARY,
            InternalEventAdditionalProperties(
                **extras,
                session_ending=self._session_ending(exc_type, exc_value, status),
            ),
        )

    @override
    async def __aexit__(self, exc_type, exc_value, trcback):
        """Handle workflow completion and tracking in both success and failure scenarios.

        Returns:
            bool: True if workflow completed successfully, False otherwise
        """
        # A completed workflow (answer already checkpointed) must still be
        # finished even if teardown raised afterwards -- e.g. a stream/send error
        # to a disconnected executor. FINISH has no monolith backstop, so a
        # post-completion error must not downgrade a finished workflow to failed.
        # See gitlab-org/gitlab#605913.
        # CheckpointSaveError means that premise is false: with a pending FINISH it
        # is the answer checkpoint that failed to save, so drop rather than finish
        # a session whose answer is gone (issue 627533).
        # SessionAlreadyStopped means Rails ended the session, so FINISH cannot land.
        # A save GitLab refused because it stopped the session holds the answer, so
        # nothing finished: the run ends as the stop.
        if (
            self._is_status_deferred(WorkflowStatusEventEnum.FINISH)
            and exc_type is not None
            and not self._stopped_by_gitlab
            and not isinstance(
                exc_value,
                (
                    OutgoingMessageTooLargeError,
                    CheckpointSaveError,
                    SessionAlreadyStopped,
                ),
            )
        ):
            # May be a genuine persistence failure, not just a benign disconnect,
            # and it is suppressed below -- so log it.
            self._logger.warning(
                "Finishing workflow despite post-completion teardown error",
                workflow_id=self._workflow_id,
                error=str(exc_value),
            )
            self._capture_audit_session_ended(None, None)

            # Emits the tool-loop summary via _track_workflow_completion:
            # the answer is already checkpointed, so this is a clean
            # ending despite the teardown error -- hence the exception
            # info is deliberately not forwarded.
            await self._handle_completion(reraise_errors=False)

            # Suppress a benign teardown error, but never swallow task
            # cancellation -- re-raise it after finishing.
            return not isinstance(exc_value, asyncio.exceptions.CancelledError)

        # Closes the session the run config opened, also for a run that was never admitted.
        self._capture_audit_session_ended(exc_type, exc_value)

        # Offline, the run writes to a `MemorySaver` and there is no Rails status to leave as found.
        if self._awaiting_admission and not self._offline_mode:
            return await self._exit_without_admission(exc_type, exc_value)

        # In case of exception in async context manager,
        # update status to DROP, track failure event,
        # and return False
        if exc_type:
            # An InvalidRequestException (e.g. an empty-goal "reconnect"/auto-retry
            # that reaches a live interrupt with no real user input) must NOT
            # transition the workflow to FAILED. Skip both _handle_workflow_exception
            # and _update_workflow_status_safely(DROP) and let the exception propagate,
            # so the workflow stays resumable at its current status (e.g.
            # INPUT_REQUIRED) and the server layer maps it to INVALID_ARGUMENT.
            # See gitlab-org/gitlab#602799.
            if isinstance(exc_value, InvalidRequestException):
                # The resume/retry event sent when the run was admitted (in
                # __aenter__ without dap_send_entry_status_on_admission) may have advanced the
                # Rails workflow state (e.g. input_required → running) before the
                # graph inspected and rejected the invalid input.  Reconcile Rails
                # back to whatever the latest checkpoint declares as the true pause
                # boundary, so the next reconnect sees the correct status and is
                # classified as RESUME (not RETRY).  See gitlab-org/gitlab#602799.
                self._logger.info(
                    "InvalidRequestException at interrupt; leaving workflow status "
                    "untouched (no DROP transition) so it stays resumable.",
                    workflow_id=self._workflow_id,
                )
                if not self._offline_mode:
                    await self._reconcile_session_status()
                return False

            stop_kind = self._stop_kind(exc_value)
            infra_stop_exception = stop_kind == AIO_CANCEL_INFRA_STOP_WORKFLOW_REQUEST

            # Detect infrastructure-initiated stops (e.g. Workhorse pod rotation,
            # WebSocket ping failures).  These must NOT persist a `stopped` status to
            # Rails — the session should remain `running` so that the client's automatic
            # reconnect is classified as a plain RETRY (LangGraph replay from the last
            # checkpoint) rather than a STOP_RECOVERY (which would attempt a rollback or
            # restart with an empty goal).  Sessions that never reconnect are eventually
            # reaped by Rails' FailStuckWorkflowsWorker and land as `failed`.
            # The gRPC status code (UNAVAILABLE vs OK) is set by the server layer and is
            # unaffected by this path — Workhorse's stop-handshake ack is preserved.
            # The infra-stop signal is carried in the cancellation message itself
            # (AIO_CANCEL_INFRA_STOP_WORKFLOW_REQUEST) rather than read from
            # MonitoringContext, keeping stop-type discrimination self-contained.
            if infra_stop_exception:
                self._logger.info(
                    "Infrastructure-initiated stop; leaving Rails workflow status "
                    "untouched so the session stays running for reconnect.",
                    workflow_id=self._workflow_id,
                )
                if not self._offline_mode:
                    self._track_billing_event()
                return False

            drop_reason: Optional[str] = None
            if stop_kind == AIO_CANCEL_STOP_WORKFLOW_REQUEST:
                status = WorkflowStatusEventEnum.STOP
            elif isinstance(exc_value, SessionAlreadyStopped):
                # Rails stopped the session mid-run, so end it as a stop, not a failure.
                self._logger.info(
                    "Session stopped in GitLab during the run; ending it as stopped",
                    workflow_id=self._workflow_id,
                    status_event=exc_value.status_event,
                )
                status = WorkflowStatusEventEnum.STOP
            elif cancel_message(exc_value) == AIO_CANCEL_BOUNDARY_TOKEN_EXPIRED:
                # The model boundary ended the run at its token's expiry: an expected stop, not a failure. It still
                # ends as a drop, so billing and the next message's replay from the latest checkpoint stay as they are,
                # with a reason Rails shows as the cause.
                status = WorkflowStatusEventEnum.DROP
                drop_reason = BOUNDARY_TOKEN_EXPIRED_DROP_REASON
                self._logger.info(
                    "Session ended at its token's expiry",
                    workflow_id=self._workflow_id,
                )
                self._track_internal_event(
                    event_name=EventEnum.WORKFLOW_FINISH_SUCCESS,
                    additional_properties=InternalEventAdditionalProperties(
                        label=EventLabelEnum.WORKFLOW_FINISH_LABEL.value,
                        property=EventPropertyEnum.TOKEN_EXPIRED.value,
                        value=self._workflow_id,
                    ),
                )
            else:
                status = WorkflowStatusEventEnum.DROP

                if isinstance(exc_value, asyncio.exceptions.CancelledError):
                    # When this workflow task is cancelled by `workflow_task.cancel`, `CancelledError` is raised.
                    event = EventEnum.WORKFLOW_ABORTED
                    service_error = (cancel_message(exc_value) or "").startswith(
                        AIO_CANCEL_SERVICE_ERROR
                    )
                    if (
                        not service_error
                        and not self._offline_mode
                        and has_llm_operations()
                    ):
                        self._track_billing_event()
                else:
                    event = EventEnum.WORKFLOW_FINISH_FAILURE

                log_exception(
                    exc_value,
                    extra={"workflow_id": self._workflow_id, "source": __name__},
                )

                await self._handle_workflow_exception(exc_value, event)

            # The status PATCH is sent by _handle_completion, after it settles
            # billing: the executor relays the PATCH and may never answer it.
            # Completion errors are swallowed so they don't override the
            # original teardown exception.
            reason = {} if drop_reason is None else {"exit_drop_reason": drop_reason}
            await self._handle_completion(
                exc_type,
                exc_value,
                reraise_errors=False,
                exit_status_event=status,
                **reason,
            )
            return None

        # If we're handling a "clean" exit (no `exc_type`), reraise any completion handling errors.
        await self._handle_completion(reraise_errors=True)
        if self._steps_with_a_pause:
            await self._restore_the_status_a_resume_found()

    # `List`, not `list`: in the class body the bare name is the `list()` saver method.
    def _name_consumed_messages(
        self,
        payload: Dict[str, Any],
        checkpoint_ns: str,
        parent_checkpoint_id: Optional[str],
        metadata: CheckpointMetadata,
    ) -> List[str]:
        """Add the mailbox messages due for this save to `payload`, and remember a top-level save that names any."""
        consumed_message_ids = self._mailbox_ledger.due(
            checkpoint_ns, parent_checkpoint_id, metadata.get("source")
        )
        if consumed_message_ids:
            payload["consumed_message_ids"] = consumed_message_ids
            if checkpoint_ns == TOP_LEVEL_CHECKPOINT_NS:
                self._unconfirmed_carrying_saves.append(payload["thread_ts"])
        return consumed_message_ids

    def _stop_kind(self, exc_value: Optional[BaseException]) -> Optional[str]:
        """The cancel message the run ended with, or a stop request's once GitLab stopped the session.

        A later cancel, such as an infrastructure stop that arrives while the run unwinds, replaces the message of the
        cancel it follows, but can't undo a stop that GitLab has already made. Under ``"sync"`` durability the run gets
        the refusal itself instead of the cancel, because the cancel reaches the save it waits for.
        """
        if self._stopped_by_gitlab and isinstance(
            exc_value, (asyncio.CancelledError, CheckpointRefusedError)
        ):
            return AIO_CANCEL_STOP_WORKFLOW_REQUEST
        return cancel_message(exc_value)

    def _refuse_save(
        self,
        checkpoint_id: str,
        consumed_message_ids: Sequence[str],
        response: GitLabHttpResponse,
    ) -> CheckpointRefusedError:
        """Record a 409 to a save that names mailbox messages (the session was stopped), and make the error."""
        self._logger.warning(
            "Checkpoint save refused: a mailbox message it names was handed back",
            workflow_id=self._workflow_id,
            thread_ts=checkpoint_id,
            consumed_message_ids=consumed_message_ids,
            status_code=response.status_code,
            # A stable value, so a stop that arrives as a refused save can be told from a failed save in the logs.
            reason="mailbox_message_handed_back",
            response_body=response.body,
        )
        if checkpoint_id in self._unconfirmed_carrying_saves:
            # A 409 is an answer: GitLab stored nothing, so this save is not one it may hold.
            self._unconfirmed_carrying_saves.remove(checkpoint_id)
        self._stopped_by_gitlab = True
        if self._on_session_stopped is not None:
            # The rows stay due, so a later save of the run is refused too.
            self._on_session_stopped()
        # GitLab's answer stays in the log: the error's text reaches the audit event of the session's end.
        return CheckpointRefusedError(
            "Checkpoint refused: a mailbox message it names was handed back."
        )

    def _rails_status_at_entry(self) -> str:
        """The status Rails reported at entry, upper-cased."""
        # `.get`: this runs in `__aexit__`, where a `KeyError` would replace the run's own exception.
        return str(self._workflow_config.get("workflow_status", "")).upper()

    def _rails_waits_on_a_run(self) -> bool:
        """Whether Rails reported a status at entry that says a run is coming or under way."""
        return self._rails_status_at_entry() in _RAILS_STATUSES_THAT_WAIT_ON_A_RUN

    def _rails_takes_a_stop(self) -> bool:
        """Whether Rails reported a status at entry that it takes a ``stop`` from."""
        return self._rails_status_at_entry() in _RAILS_STATUSES_THAT_TAKE_A_STOP

    def _track_rejected_entry(self, error: Exception) -> None:
        """Log and track an entry that Rails, or the session's state, refused."""
        reject_properties = InternalEventAdditionalProperties(
            label=EventLabelEnum.WORKFLOW_REJECT_LABEL.value,
            property=repr(error)[:PROPERTY_MAX_LENGTH],
            value=self._workflow_id,
        )
        log_exception(error, extra={"additional_properties": str(reject_properties)})
        self._track_internal_event(
            event_name=EventEnum.WORKFLOW_REJECT,
            additional_properties=reject_properties,
        )

    def _track_rejection_before_admission(
        self, error: BaseException
    ) -> InternalEventAdditionalProperties:
        """Track a run that ended before it was admitted as a rejection that keeps its reason, and return the event's
        properties.

        A rejection, not a failure or an abort: the run never started, so no start was tracked for it, and an end
        without a start would skew the rates. The reason stays in the event's property and error type. A model boundary
        refusal is tracked by its rule alone, as after admission: its sentence names the level that refused, a group or
        project path, and the model.
        """
        refusal = find_model_boundary_refusal(error)
        reject_properties = InternalEventAdditionalProperties(
            label=EventLabelEnum.WORKFLOW_REJECT_LABEL.value,
            property=refusal.rule if refusal else repr(error)[:PROPERTY_MAX_LENGTH],
            value=self._workflow_id,
            error_type=type(error).__name__,
        )
        self._track_internal_event(
            event_name=EventEnum.WORKFLOW_REJECT,
            additional_properties=reject_properties,
        )
        return reject_properties

    async def _exit_without_admission(
        self,
        exc_type: Optional[type[BaseException]],
        exc_value: Optional[BaseException],
    ) -> bool:
        """End a run that was never admitted, leaving Rails as found but for a user stop or a status that claims a run.

        Nothing ran, so no entry status event is reconciled. Rails is left as the entry found it, with two exceptions.
        A user stop sends a best-effort ``stop`` whenever Rails takes one, since Rails hears about a stop from the CLI
        only if DWS sends it. A failure or any other cancellation sends a best-effort ``drop`` to clean up a status that
        claims a run: after a failed send of the entry's status event (Rails may have recorded it anyway), or when the
        entry found the session ``created`` or ``running``. A failure or a cancellation is tracked as a rejection that
        keeps its reason: the run never started, so no start was tracked for it. An entry the flow refused is an
        ``InvalidRequestException``, which the server answers ``INVALID_ARGUMENT``. A transition Rails refused is
        tracked as a rejection, as on entry, and a session Rails already stopped is left ``stopped``. Every error
        propagates.
        """
        if exc_type is None or exc_value is None:
            self._logger.info(
                "Run ended before it was admitted; Rails status left as found",
                workflow_id=self._workflow_id,
            )
            return False

        if isinstance(exc_value, asyncio.exceptions.CancelledError):
            self._logger.info(
                "Run cancelled before it was admitted",
                workflow_id=self._workflow_id,
                reason=str(exc_value),
            )
            # The cancel message in the property tells a user stop from an infrastructure stop or a client that left.
            self._track_rejection_before_admission(exc_value)
            stop_kind = self._stop_kind(exc_value)
            billable = stop_kind != AIO_CANCEL_BOUNDARY_TOKEN_EXPIRED and not (
                stop_kind or ""
            ).startswith(AIO_CANCEL_SERVICE_ERROR)
            if billable and has_llm_operations():
                self._track_billing_event()
            if stop_kind == AIO_CANCEL_STOP_WORKFLOW_REQUEST:
                # The user asked to stop, which is a different question from whether the status claims a run: the
                # stop is sent from a paused or idle session too, so the client and Rails both show it stopped.
                if self._entry_send_failed or self._rails_takes_a_stop():
                    await self._update_workflow_status_safely(
                        WorkflowStatusEventEnum.STOP
                    )
            elif self._entry_send_failed or self._rails_waits_on_a_run():
                # Any other cancellation, an infrastructure stop included, cleans up a status that claims a run.
                # Nothing ran, so a reconnect has nothing to resume and replays from `failed`. A boundary token that
                # expired keeps the reason Rails shows as the cause, as on the admitted path.
                await self._update_workflow_status_safely(
                    WorkflowStatusEventEnum.DROP,
                    (
                        BOUNDARY_TOKEN_EXPIRED_DROP_REASON
                        if cancel_message(exc_value)
                        == AIO_CANCEL_BOUNDARY_TOKEN_EXPIRED
                        else None
                    ),
                )
            return False

        if isinstance(exc_value, InvalidRequestException):
            self._logger.info(
                "Entry refused before the run was admitted; Rails status left as found",
                workflow_id=self._workflow_id,
                reason=str(exc_value),
            )
            return False

        if isinstance(exc_value, SessionAlreadyStopped):
            # Not a rejection, as on entry: Rails stopped the session before the run reached it.
            self._logger.info(
                "Session already stopped; ending the run without executing the graph",
                workflow_id=self._workflow_id,
                status_event=exc_value.status_event,
            )
            return False

        if isinstance(exc_value, (UnsupportedStatusEvent, ForbiddenStatusEvent)):
            # Rails refused the entry's own transition when the run was admitted.
            self._track_rejected_entry(exc_value)
            return False

        reject_properties = self._track_rejection_before_admission(exc_value)
        log_exception(
            exc_value, extra={"additional_properties": str(reject_properties)}
        )

        if self._entry_send_failed or self._rails_waits_on_a_run():
            # Either Rails may have recorded the entry's event, which would leave it `running` with no run behind it,
            # or Rails reported a status that only a run clears: `created` for a first entry, `running` for a reconnect
            # after an infrastructure stop. Nothing retries a background flow, so the session is dropped instead of
            # waiting for `CleanStuckWorkflowsService`. Rails allows `drop` from both, and neither can leave a stopped
            # or failed session `running`.
            await self._update_workflow_status_safely(WorkflowStatusEventEnum.DROP)
        return False

    def _defer_status(
        self,
        status: WorkflowStatusEventEnum,
        flush_point: _FlushPoint,
        checkpoint_id: str | None,
    ) -> None:
        """Park a status event whose Rails transition must wait for its checkpoint."""
        self._logger.debug(
            "Deferring workflow status until its checkpoint is saved",
            status_event=status.value,
            flush_point=flush_point.value,
            checkpoint_id=checkpoint_id,
        )
        self._deferred_statuses[status] = (flush_point, checkpoint_id)

    def _due_deferred_statuses(
        self, flush_point: _FlushPoint, checkpoint_id: str | None = None
    ) -> List[WorkflowStatusEventEnum]:
        """The deferred statuses due at ``flush_point``, in the order ``_flush_deferred_statuses`` sends them.

        With ``checkpoint_id`` set, only statuses parked against that id are due; without it, every status at the
        flush point is. Side-effect free, so it also predicts what a flush will send.
        """
        return [
            status
            for status, (point, parked_id) in self._deferred_statuses.items()
            if point is flush_point
            and (checkpoint_id is None or parked_id == checkpoint_id)
        ]

    async def _flush_deferred_statuses(
        self, flush_point: _FlushPoint, checkpoint_id: str | None = None
    ) -> None:
        """Send every deferred status due at ``flush_point``, clearing it on success.

        With ``checkpoint_id`` set (the checkpoint just saved builds on it), only
        statuses parked against that id are due: a save with any other parent
        id proves nothing about the checkpoint carrying those writes. Without it
        (the completion backstop), every status at the flush point is due.

        A failed PATCH propagates (a transient Rails error surfaces like any save failure); the entry stays parked, so
        the next matching checkpoint save retries it.
        """
        for status in self._due_deferred_statuses(flush_point, checkpoint_id):
            _, parked_id = self._deferred_statuses[status]
            self._logger.debug(
                "Firing deferred workflow status",
                status_event=status.value,
                flush_point=flush_point.value,
                checkpoint_id=parked_id,
            )
            await self._update_workflow_status(status)
            del self._deferred_statuses[status]

    def _is_status_deferred(self, status: WorkflowStatusEventEnum) -> bool:
        return status in self._deferred_statuses

    def _last_dws_billable_event(self) -> Optional[WorkflowStatusEventEnum]:
        """The last billable status event DWS already reached this session, or None.

        Prefers the last pending deferred status (walking ``_COMPLETION_FLUSH_POINTS`` through
        ``_due_deferred_statuses``, exactly as ``_send_completion_statuses`` flushes them, so it matches
        ``_last_status_event`` after the flush) over the event cached by the last PATCH. The candidate is
        translated with ``rails_status_event`` before consulting ``BILLABLE_STATUS_EVENT_TO_WORKFLOW_STATUS``,
        so IDLE is billable only on an instance that accepts the ``idle`` status event.
        """
        pending = [
            status
            for flush_point in _COMPLETION_FLUSH_POINTS
            for status in self._due_deferred_statuses(flush_point)
        ]
        candidate = pending[-1] if pending else self._last_status_event
        if candidate is None:
            return None
        if (
            BILLABLE_STATUS_EVENT_TO_WORKFLOW_STATUS.get(rails_status_event(candidate))
            is None
        ):
            return None
        return candidate

    def _final_status_event(
        self,
        exc_type: Optional[type[BaseException]],
        exit_status_event: Optional[WorkflowStatusEventEnum],
    ) -> Optional[WorkflowStatusEventEnum]:
        """The status event billed at completion, as it will stand once completion has sent its PATCHes.

        All candidates are DWS-decided: the exit status of an exception exit, the last deferred status a clean exit
        flushes (walking ``_COMPLETION_FLUSH_POINTS`` through ``_due_deferred_statuses``, exactly as
        ``_send_completion_statuses`` does, so it matches ``_last_status_event`` after the flush), or else the event
        cached by the last PATCH.

        A DROP exit (the client cancelled mid-turn, or the run failed) still bills a turn whose billable status
        DWS already reached: the client controls when it cancels, so it must not be able to turn a delivered
        answer into an unbilled DROP (security issue 25). Only the billing lookup falls back; the PATCH that
        ``_send_completion_statuses`` sends stays DROP, so Rails still records the drop.
        """
        if exit_status_event is not None:
            if exit_status_event is not WorkflowStatusEventEnum.DROP:
                # STOP is billable on its own.
                return exit_status_event
            billable = self._last_dws_billable_event()
            return billable if billable is not None else exit_status_event
        return self._last_dws_billable_event() or self._last_status_event

    async def _send_completion_statuses(
        self,
        exc_type: Optional[type[BaseException]],
        exit_status_event: Optional[WorkflowStatusEventEnum],
        exit_drop_reason: Optional[str] = None,
    ) -> None:
        """Send the status PATCHes that end the session; each is relayed, and may be stalled, by the executor."""
        if exit_status_event is not None:
            await self._send_exit_status(exit_status_event, exit_drop_reason)

        # The graph loop has drained and its terminal checkpoint is
        # persisted: drain FINISH by design, the rest as a backstop so no
        # status is lost even if its super-step saved no checkpoint. The
        # order is _COMPLETION_FLUSH_POINTS, shared with _final_status_event.
        if exc_type is None:
            for flush_point in _COMPLETION_FLUSH_POINTS:
                await self._flush_deferred_statuses(flush_point)

    def _log_executor_status_mismatch(
        self,
        executor_status: Optional[str],
        dws_status_event: Optional[WorkflowStatusEventEnum],
    ) -> None:
        """Log when the executor-relayed workflow status contradicts DWS on whether the session is billable.

        Only reached when DWS knows no billable status, so a billable executor-reported status disagrees with it.
        """
        if dws_status_event is None or executor_status not in BILLABLE_STATUSES:
            return

        self._logger.warning(
            "Executor-reported workflow status differs from DWS status",
            workflow_id=self._workflow_id,
            executor_reported_status=executor_status,
            dws_status_event=dws_status_event.value,
        )

    async def _handle_completion(
        self,
        exc_type: Optional[type[BaseException]] = None,
        exc_value: Optional[BaseException] = None,
        reraise_errors: bool = True,
        exit_status_event: Optional[WorkflowStatusEventEnum] = None,
        exit_drop_reason: Optional[str] = None,
    ) -> None:
        """Send the session's final status to Rails and track its completion, billing it when billable.

        Every Rails call here is relayed by the executor, which is the client and may never answer. So when DWS already
        decided a billable status, completion is tracked (and billed) before any of those calls is awaited.

        Args:
            exc_type: Type of the exception that ended the session, if any.
            exc_value: Exception that ended the session, if any.
            reraise_errors: Whether to reraise errors raised while handling completion, or only log them.
            exit_status_event: Status event an exception exit ends the session with (e.g. STOP or DROP). An exception
                exit that omits it logs an error and ends the session as DROP.
            exit_drop_reason: The ``drop_reason`` a DROP exit sends, or None for none.
        """
        # An exception exit must say how it ends the session: without an exit
        # status, a billable cached status would be billed while
        # _send_completion_statuses sends no PATCH, so Rails never hears of it.
        # Not an assert: that is stripped under `python -O`, and raising here,
        # inside __aexit__, would replace the original teardown exception. So
        # log the caller bug and end the session as DROP, the exception exit
        # default, which still sends a PATCH to Rails.
        if exc_type is not None and exit_status_event is None:
            self._logger.error(
                "Exception exit without an exit status event; ending the session as DROP",
                workflow_id=self._workflow_id,
                exc_type=exc_type.__name__,
            )
            exit_status_event = WorkflowStatusEventEnum.DROP

        if self._offline_mode:
            if exit_status_event is not None:
                await self._send_exit_status(exit_status_event, exit_drop_reason)
            return

        # Prefer the DWS-decided final status event whenever it ends or pauses
        # the session in a billable Rails status, translated to the workflow
        # status it transitions the session to, over a remote Rails status
        # relayed by the executor. The event is first translated to the event
        # Rails receives (e.g. IDLE is sent as REQUIRE_INPUT to an instance that
        # does not accept IDLE), so the completion status matches what Rails
        # records.
        # On a DROP exit the final event still falls back to the last billable
        # status DWS already reached this turn (see _final_status_event): the
        # client decides when it cancels, so it must not be able to turn a
        # delivered answer into an unbilled DROP.
        final_event = self._final_status_event(exc_type, exit_status_event)
        status: str | None = None
        if final_event is not None:
            status = BILLABLE_STATUS_EVENT_TO_WORKFLOW_STATUS.get(
                rails_status_event(final_event)
            )

        try:
            if status is not None:
                tracking_error: Optional[Exception] = None
                try:
                    await self._track_workflow_completion(status, exc_type, exc_value)
                except Exception as error:
                    tracking_error = error

                # The status PATCHes go out whether or not tracking raised.
                try:
                    await self._send_completion_statuses(
                        exc_type, exit_status_event, exit_drop_reason
                    )
                except Exception:
                    if tracking_error is not None:
                        # Both failed. The PATCH error is the one that propagates
                        # (or is logged below), so log the tracking error here
                        # rather than leave it reachable only as __context__.
                        log_exception(
                            tracking_error,
                            extra={
                                "workflow_id": self._workflow_id,
                                "source": __name__,
                                "context": "Error tracking workflow completion",
                            },
                        )
                    raise

                if tracking_error is not None:
                    raise tracking_error
                return

            await self._send_completion_statuses(
                exc_type, exit_status_event, exit_drop_reason
            )

            status = await self._status_handler.get_workflow_status(
                workflow_id=self._workflow_id
            )
            self._log_executor_status_mismatch(status, final_event)

            await self._track_workflow_completion(status, exc_type, exc_value)
        except Exception as finish_error:
            if reraise_errors:
                raise

            log_exception(
                finish_error,
                extra={"workflow_id": self._workflow_id, "source": __name__},
            )

    async def _handle_workflow_exception(
        self, exc_value: Any, event: EventEnum = EventEnum.WORKFLOW_FINISH_FAILURE
    ) -> None:
        """Track workflow failure event.

        A model boundary refusal is tracked by its rule alone: its sentence names the level that refused, a group or
        project path, and the model.
        """
        refusal = find_model_boundary_refusal(
            getattr(exc_value, "original_exception", exc_value)
        )
        properties = InternalEventAdditionalProperties(
            label=EventLabelEnum.WORKFLOW_FINISH_LABEL.value,
            property=refusal.rule if refusal else repr(exc_value),
            value=self._workflow_id,
            error_type=type(exc_value).__name__,
        )

        self._track_internal_event(
            event_name=event,
            additional_properties=properties,
        )

    def _track_billing_event(self) -> None:
        """Emit the billing event for the LLM operations consumed in this session."""
        if self._billing_event_emitted:
            return
        self._billing_event_emitted = True

        try:
            user: CloudConnectorUser = current_user.get()
            tool_executions = get_tool_executions() or []
            tracked = self._billing_event_service.track_billing(
                user,
                self._workflow_type,
                workflow_id=self._workflow_id,
                event=BillingEvent.DAP_FLOW_ON_COMPLETION,
                execution_env=ExecutionEnvironment.DAP,
                category=self.__class__.__name__,
                unit_of_measure="request",
                quantity=1,
                tool_execs=tool_executions,
                orbit_called=self._orbit_called,
                source=self._workflow_config.get("source_type"),
            )
            if tracked:
                self._logger.info(
                    "Successfully sent billing event for workflow %s",
                    self._workflow_id,
                )
        except Exception as e:
            log_exception(
                e,
                extra={
                    "context": "Error sending billing event for workflow",
                },
            )

    async def _track_workflow_completion(
        self, status: str, exc_type=None, exc_value=None
    ) -> None:
        """Track successful workflow completion based on status."""

        # Track billing event for workflow completion
        if status in BILLABLE_STATUSES:
            self._track_billing_event()
        else:
            self._logger.info(
                f"Billing Status '{status}' does not match billing event conditions"
            )

        # Only fire session summaries on terminal statuses. Pause statuses
        # (INPUT_REQUIRED, PLAN_APPROVAL_REQUIRED) would produce partial summaries
        # because the counters are reset on each resume.
        # IDLE is not a pause: the run that ends there is a whole turn, and a
        # session that stays open would otherwise only report failed turns.
        # Non-resumable terminations (indicated by the presence of `exc_type`) also trigger a summary.
        if status in ("finished", "stopped", WorkflowStatusEnum.IDLE) or exc_type:
            # label/property are intentionally omitted: they are validator-required
            # placeholders that will be dropped once the schema is published. See
            # orbit_dap_session_summary.yml and
            # https://gitlab.com/gitlab-org/gitlab/-/work_items/596959
            orbit_extras = build_orbit_session_summary_extras(
                self._workflow_id, self._workflow_type.value
            )
            if orbit_extras is not None:
                self._track_internal_event(
                    EventEnum.ORBIT_DAP_SESSION_SUMMARY,
                    InternalEventAdditionalProperties(**orbit_extras),
                )

            self._track_tool_loop_session_summary(exc_type, exc_value, status=status)

        if status in AT_REST_STATUSES:
            event = EventEnum.WORKFLOW_PAUSE
            label = EventLabelEnum.WORKFLOW_PAUSE_LABEL.value
            prop = EventPropertyEnum.WORKFLOW_PAUSE_BY_PLAN_AWAIT_INPUT.value
        elif status == WorkflowStatusEnum.PLAN_APPROVAL_REQUIRED:
            event = EventEnum.WORKFLOW_PAUSE
            label = EventLabelEnum.WORKFLOW_PAUSE_LABEL.value
            prop = EventPropertyEnum.WORKFLOW_PAUSE_BY_PLAN_AWAIT_APPROVAL.value
        elif status in ("finished", "stopped"):
            if cancel_message(exc_value) == AIO_CANCEL_BOUNDARY_TOKEN_EXPIRED:
                # The expiry already sent this session's one success event, with the property token_expired.
                return
            self.log_if_finished_due_to_stopped(status)
            event = EventEnum.WORKFLOW_FINISH_SUCCESS
            label = EventLabelEnum.WORKFLOW_FINISH_LABEL.value
            prop = STATUS_TO_EVENT_PROPERTY.get(
                status, EventPropertyEnum.WORKFLOW_ID
            ).value
        else:
            # No event to track for other statuses
            return

        extra_kwargs: dict[str, Any] = {}
        if hasattr(self, "_flow_start_time"):
            extra_kwargs["duration_seconds"] = round(
                time.time() - self._flow_start_time, 3
            )

        tracked_outputs = response_schema_tracking_results.get() or {}
        for component_name, output_data in tracked_outputs.items():
            extra_kwargs[f"{component_name}_output"] = json.dumps(
                output_data, default=str
            )
            self._logger.info(
                "Response schema output at workflow completion",
                component_name=component_name,
                response_output=output_data,
                workflow_outcome=status,
                workflow_id=self._workflow_id,
            )

        self._track_internal_event(
            event,
            InternalEventAdditionalProperties(
                label=label, property=prop, value=self._workflow_id, **extra_kwargs
            ),
        )

    async def _send_exit_status(
        self, status: WorkflowStatusEventEnum, drop_reason: Optional[str]
    ) -> None:
        if drop_reason is None:
            await self._update_workflow_status_safely(status)
        else:
            await self._update_workflow_status_safely(status, drop_reason)

    async def _update_workflow_status_safely(
        self,
        status: WorkflowStatusEventEnum = WorkflowStatusEventEnum.DROP,
        drop_reason: Optional[str] = None,
    ):
        """Attempt to update workflow status to DROP, handling any exceptions.

        Returns:
            bool: False to indicate non-successful completion
        """
        try:
            if drop_reason is None:
                await self._update_workflow_status(status)
            else:
                await self._update_workflow_status(status, drop_reason)
        except SessionAlreadyStopped:
            self._logger.info(
                "Session already stopped; skipping its status update",
                workflow_id=self._workflow_id,
                status_event=status,
            )
        except Exception as e:
            log_exception(e, extra={"workflow_id": self._workflow_id})
        return False

    async def _fetch_most_recent_checkpoint(
        self, checkpoint_ns: str = TOP_LEVEL_CHECKPOINT_NS
    ) -> Optional[Dict[str, Any]]:
        """Fetch the most recent checkpoint dict directly from the Rails API.

        Always goes to the API — does not use the ``latest_checkpoint`` cached in
        ``_workflow_config``, which is populated at session start and may be stale.
        Returns the raw checkpoint dict (with ``checkpoint["checkpoint"]`` already
        decompressed) or ``None`` when no checkpoints exist yet.

        ``checkpoint_ns`` scopes the lookup to one lineage. It is always sent, blank
        included: omitting it asks for the newest checkpoint across *every* lineage.
        """
        query = urlencode({"per_page": 1, "checkpoint_ns": checkpoint_ns})
        endpoint = add_compression_param(
            f"/api/v4/ai/duo_workflows/workflows/{self._workflow_id}/checkpoints?{query}"
        )
        with duo_workflow_metrics.time_gitlab_response(
            endpoint="/api/v4/ai/duo_workflows/workflows/:id/checkpoints?per_page=1",
            method="GET",
        ):
            response = await self._client.aget(
                path=endpoint,
                object_hook=checkpoint_decoder,
            )

        if not response.is_success():
            self._logger.error(
                "Failed to fetch checkpoints",
                workflow_id=self._workflow_id,
                status_code=response.status_code,
                response_body=response.body,
            )
            raise Exception(f"Failed to fetch checkpoints: {response.body}")

        gl_checkpoints = response.body
        if not gl_checkpoints:
            return None

        checkpoint = gl_checkpoints[0]

        # Instances that predate `checkpoint_ns` ignore the filter and answer with the
        # newest checkpoint overall. Resuming a nested subgraph from that is the bleed
        # this scoping prevents, so report the lineage as empty instead. Their rows also
        # omit the field, so they read as top-level and only nested lookups fail.
        returned_ns = _checkpoint_ns_of(checkpoint)
        if returned_ns != checkpoint_ns:
            self._logger.warning(
                "Discarding checkpoint from another lineage; this GitLab instance "
                "does not filter checkpoints by checkpoint_ns",
                workflow_id=self._workflow_id,
                requested_checkpoint_ns=checkpoint_ns,
                returned_checkpoint_ns=returned_ns,
            )
            return None

        if "compressed_checkpoint" in checkpoint:
            checkpoint["checkpoint"] = uncompress_checkpoint(
                checkpoint["compressed_checkpoint"]
            )
        return checkpoint

    async def _fetch_checkpoint_by_thread_ts(
        self, thread_ts: str
    ) -> Optional[Dict[str, Any]]:
        """Fetch a single checkpoint by ``thread_ts`` from the Rails API.

        Rails reconstructs ``channel_values`` server-side from the incremental
        blobs, so the returned checkpoint is complete — no client-side blob
        reconstruction. Returns the checkpoint dict (with
        ``checkpoint["checkpoint"]`` already decompressed) or ``None`` on 404,
        which means no checkpoint exists for ``thread_ts``.
        """
        endpoint = add_compression_param(
            f"/api/v4/ai/duo_workflows/workflows/{self._workflow_id}"
            f"/checkpoints/by_thread_ts?thread_ts={thread_ts}"
        )
        with duo_workflow_metrics.time_gitlab_response(
            endpoint="/api/v4/ai/duo_workflows/workflows/:id/checkpoints/by_thread_ts",
            method="GET",
        ):
            response = await self._client.aget(
                path=endpoint,
                object_hook=checkpoint_decoder,
            )

        if response.status_code == 404:
            return None

        if not response.is_success():
            self._logger.error(
                "Failed to fetch checkpoint by thread_ts",
                workflow_id=self._workflow_id,
                thread_ts=thread_ts,
                status_code=response.status_code,
                response_body=response.body,
            )
            raise CheckpointFetchError(
                f"Failed to fetch checkpoint by thread_ts: {response.body}"
            )

        checkpoint = response.body
        if not checkpoint:
            return None
        if "compressed_checkpoint" in checkpoint:
            checkpoint["checkpoint"] = uncompress_checkpoint(
                checkpoint["compressed_checkpoint"]
            )
        return checkpoint

    async def fetch_checkpoint(self, checkpoint_id: str) -> Optional[CheckpointTuple]:
        """Fetch one checkpoint in full through ``by_thread_ts``, or ``None`` when it does not exist.

        Needs ``incremental_checkpoints_enabled``. Unlike ``aget_tuple``, this does not touch the incremental write
        cache (see ``decode_graphql_checkpoint``).
        """
        checkpoint = await self._fetch_checkpoint_by_thread_ts(checkpoint_id)
        if checkpoint is None:
            return None
        return self._convert_gitlab_checkpoint_to_checkpoint_tuple(
            checkpoint, _checkpoint_ns_of(checkpoint)
        )

    async def _get_latest_checkpoint_status(self) -> Optional[WorkflowStatusEnum]:
        """Return the workflow status from the most recent checkpoint.

        The status of interest is always the flow's own, so both sources below are scoped
        to the top-level checkpoint lineage — never a nested subgraph invocation's.

        Primary source: the top-level lineage's cached ``prev_channel_values["status"]``,
        which is kept current by ``_hydrate_incremental_state`` (session start) and
        ``aput`` (every write). Only populated when the client supports
        ``incremental_checkpoints``.

        Fallback: ``_fetch_most_recent_checkpoint`` — fetches fresh from the Rails
        API, bypassing the stale session-start cache.
        """
        # `.get`, not `_incremental_state_for`: a read path must not create an entry.
        top_level_state = self._incremental_state.get(TOP_LEVEL_CHECKPOINT_NS)
        checkpoint_status_value: Optional[WorkflowStatusEnum] = (
            top_level_state.prev_channel_values.get("status")
            if top_level_state
            else None
        )
        if checkpoint_status_value is not None:
            return checkpoint_status_value

        checkpoint = await self._fetch_most_recent_checkpoint()
        if checkpoint is None:
            return None
        return checkpoint["checkpoint"].get("channel_values", {}).get("status")

    async def _restore_the_status_a_resume_found(self) -> bool:
        """Put the session back in the waiting status a resume took it out of, and say whether it was.

        A resume moves the session to running before the graph runs. The status only moves on when a node writes one,
        and a gate that pauses again writes nothing. So a request that leaves a task of the session paused, with no
        status of its own, has to say that the session waits as the request found it.
        """
        found_status = str(self._workflow_config["workflow_status"]).upper()
        found_event = _WAITING_STATUS_EVENTS.get(found_status)
        if (
            found_event is None
            or self._last_status_event != WorkflowStatusEventEnum.RESUME
            or not any(self._paused_tasks.values())
        ):
            return False
        await self._update_workflow_status_safely(found_event)
        return True

    async def _reconcile_session_status(self) -> None:
        """Reconcile Rails workflow status against the latest checkpoint.

        After an ``InvalidRequestException`` the session status in Rails may have
        been advanced (e.g. ``input_required`` → ``running``) by the ``resume``/
        ``retry`` event sent when the run was admitted, while the LangGraph checkpoint still
        reflects the true pause boundary (e.g. ``INPUT_REQUIRED``).  This method
        treats the checkpoint as the single source of truth and — when Rails disagrees
        — drives it back to the status the checkpoint declares.

        The method is intentionally decoupled from any specific component design
        (e.g. ``HumanInputComponent`` / ``FetchNode``): it does not assume *why* the
        mismatch occurred, only that the checkpoint is authoritative.
        """
        try:
            checkpoint_status_value = await self._get_latest_checkpoint_status()

            if checkpoint_status_value is None:
                self._logger.info(
                    "No checkpoint status available for reconciliation; skipping.",
                    workflow_id=self._workflow_id,
                )
                return

            checkpoint_status_str = WORKFLOW_STATUS_TO_CHECKPOINT_STATUS.get(
                checkpoint_status_value
            )
            if checkpoint_status_str is None:
                self._logger.info(
                    "Checkpoint status has no Rails mapping; skipping reconciliation.",
                    workflow_id=self._workflow_id,
                    checkpoint_status=checkpoint_status_value,
                )
                return

            target_event = CHECKPOINT_STATUS_TO_STATUS_EVENT.get(checkpoint_status_str)
            if target_event is None:
                # The flow's own checkpoint is running while a nested run of it waits
                # on the user. The refused request changed nothing, so the session
                # goes back to the status the request found it in.
                if await self._restore_the_status_a_resume_found():
                    return
                self._logger.info(
                    "Checkpoint status maps to no Rails status event; skipping reconciliation.",
                    workflow_id=self._workflow_id,
                    checkpoint_status_str=checkpoint_status_str,
                )
                return

            rails_status = await self._status_handler.get_workflow_status(
                workflow_id=self._workflow_id
            )

            if rails_status == checkpoint_status_value:
                self._logger.info(
                    "Rails status already matches checkpoint; no reconciliation needed.",
                    workflow_id=self._workflow_id,
                    status=rails_status,
                )
                return

            self._logger.info(
                "Reconciling Rails status to match checkpoint.",
                workflow_id=self._workflow_id,
                rails_status=rails_status,
                checkpoint_status=checkpoint_status_value,
                target_event=target_event,
            )
            await self._update_workflow_status_safely(target_event)

        except Exception as e:
            log_exception(
                e,
                extra={
                    "workflow_id": self._workflow_id,
                    "context": "Failed to reconcile session status",
                },
            )

    def decode_graphql_checkpoint(
        self, checkpoint: GitLabCheckpoint
    ) -> Optional[CheckpointTuple]:
        """Decode a GraphQL-shaped GitLab checkpoint dict (e.g. from ``WorkflowConfig["latest_checkpoint"]``) into a
        ``CheckpointTuple``.

        Handles both compressed (19.0+) and uncompressed (< 19.0) payloads. Public: intended for
        cross-class callers (e.g. ``Flow._resolve_stop_recovery``) that need to inspect checkpoint
        state without issuing additional HTTP requests, in addition to its internal use on the
        ``aget_tuple`` cached-latest-checkpoint path.

        **Side-effect free**: decoding never touches the incremental-checkpoint write cache
        (``_incremental_state``). Hydration of that cache is reserved for the ``aget_tuple``
        fetch paths — the checkpoint LangGraph actually resumes from is the only valid delta
        baseline, and an arbitrary decoded checkpoint (e.g. the pre-rollback tip during
        stop-recovery) must never repoint it. Callers for whom the decoded checkpoint IS the resume
        baseline (the ``aget_tuple`` cached-latest path) must call ``_hydrate_incremental_state``
        explicitly afterwards. The GraphQL ``firstCheckpoint``/``latestCheckpoint`` fields only ever resolve the
        flow's own top-level lineage, so the resulting tuple is namespaced to ``TOP_LEVEL_CHECKPOINT_NS``.
        """
        decoded_checkpoint = decode_gitlab_checkpoint_payload(checkpoint)
        decoded_metadata = json.loads(
            checkpoint["metadata"], object_hook=checkpoint_decoder
        )
        return self._convert_gitlab_checkpoint_to_checkpoint_tuple(
            {
                "thread_ts": checkpoint["threadTs"],
                "parent_ts": checkpoint["parentTs"],
                "checkpoint": decoded_checkpoint,
                "metadata": decoded_metadata,
            }
        )

    def _incremental_state_for(self, checkpoint_ns: str) -> _IncrementalCheckpointState:
        """Return one lineage's delta baseline, creating it on first use and marking it most recently used."""
        state = self._incremental_state.get(checkpoint_ns)
        if state is None:
            state = _IncrementalCheckpointState()
            self._incremental_state[checkpoint_ns] = state
            # Only an insert can push the map past the bound.
            self._trim_nested_incremental_baselines()
        elif checkpoint_ns != TOP_LEVEL_CHECKPOINT_NS:
            self._incremental_state.move_to_end(checkpoint_ns)

        return state

    def _trim_nested_incremental_baselines(self) -> None:
        """Drop the cached channel values of the least recently used nested lineages.

        Only the cache is dropped: ``current_thread`` is kept and advanced, so the next write to a trimmed lineage
        re-seeds every channel under a *new* group rather than reopening the one those values belonged to. The
        top-level lineage is never trimmed — it lives as long as the session.
        """
        nested = [ns for ns in self._incremental_state if ns != TOP_LEVEL_CHECKPOINT_NS]
        # `max(0, ...)`: a negative bound would slice from the end, trimming live entries.
        overflow = max(0, len(nested) - MAX_NESTED_INCREMENTAL_BASELINES)

        for stale_ns in nested[:overflow]:
            stale = self._incremental_state[stale_ns]
            if stale.prev_checkpoint_id is None and not stale.prev_channel_values:
                continue
            self._logger.info(
                "Trimming cached incremental checkpoint baseline",
                workflow_id=self._workflow_id,
                checkpoint_ns=stale_ns,
            )
            stale.prev_channel_values = {}
            stale.prev_checkpoint_id = None
            stale.current_thread += 1

    def _hydrate_incremental_state(
        self,
        gl_checkpoint: Mapping[str, Any],
        decoded_checkpoint: Mapping[str, Any],
        checkpoint_ns: str = TOP_LEVEL_CHECKPOINT_NS,
    ) -> None:
        """Restore in-memory incremental-checkpoint state from a fetched checkpoint.

        On gateway restart, the state of every lineage resets to its defaults. Without this, the next aput would either
        trigger a stale-cache rewrite or emit a current_thread that no longer matches the server's view. Accepts both
        REST (snake_case) and GraphQL
        (camelCase) field names. Absent values are tolerated: older Rails versions don't expose current_thread, in
        which case the in-memory default is kept.

        ``checkpoint_ns`` is the namespace the checkpoint was fetched *for*, not ``_checkpoint_ns_of(gl_checkpoint)``:
        ``aput`` looks this state up by the config's ``checkpoint_ns``, so the baseline has to be filed under the same
        namespace as the ``CheckpointTuple`` returned to LangGraph.
        """
        if not self._workflow_config.get("incremental_checkpoints_enabled", False):
            return

        state = self._incremental_state_for(checkpoint_ns)

        current_thread = gl_checkpoint.get("current_thread")
        if current_thread is None:
            current_thread = gl_checkpoint.get("currentThread")
        if current_thread is not None:
            try:
                state.current_thread = int(current_thread)
            except (TypeError, ValueError):
                self._logger.warning(
                    "Unexpected current_thread value from server; keeping default",
                    current_thread=current_thread,
                    checkpoint_ns=checkpoint_ns,
                )

        state.prev_checkpoint_id = decoded_checkpoint.get("id")
        state.prev_channel_values = dict(decoded_checkpoint.get("channel_values", {}))

    async def _fetch_checkpoint_by_id(self, checkpoint_id: str) -> Any:
        checkpoint: Any = None
        # Rails only sets the column on instances that serve by_thread_ts, so
        # it is the single gate for the blob read.
        if self._workflow_config.get("incremental_checkpoints_enabled", False):
            # The workflow has blobs, so Rails serves the reconstructed
            # checkpoint or 404s when the thread_ts is absent. A 404 means the
            # checkpoint does not exist, so return None instead of listing.
            checkpoint = await self._fetch_checkpoint_by_thread_ts(checkpoint_id)
        else:
            # The Rails checkpoints endpoint is paginated (~20 per page, thread_ts DESC), so the
            # requested checkpoint may sit outside the newest page. Page through until it is found;
            # `_iter_checkpoint_pages` stops issuing requests as soon as we break out of the loop.
            # Reporting a checkpoint that exists as absent makes LangGraph fall back to
            # `empty_checkpoint()`, which silently discards all prior state (see gitlab-lsp#2775) —
            # hence `raise_on_error`: a failed fetch must not be indistinguishable from "absent".
            async for gl_checkpoints in self._iter_checkpoint_pages(
                raise_on_error=True
            ):
                checkpoint = next(
                    (c for c in gl_checkpoints if c["thread_ts"] == checkpoint_id),
                    None,
                )
                # Pages come newest first, so a later page can't have an ID that is newer than this page's oldest.
                if checkpoint or (
                    gl_checkpoints and gl_checkpoints[-1]["thread_ts"] < checkpoint_id
                ):
                    break

            if checkpoint and "compressed_checkpoint" in checkpoint:
                checkpoint["checkpoint"] = uncompress_checkpoint(
                    checkpoint["compressed_checkpoint"]
                )
            # else: checkpoint["checkpoint"] already exists from old instance, use as-is
        return checkpoint

    @property
    def saved_a_checkpoint(self) -> bool:
        """Whether this run saved a top-level checkpoint that GitLab stored or may hold.

        Once it has, "latest" (a config that names no checkpoint) answers with the newest of them.
        """
        return self._newest_saved_checkpoint_id is not None or bool(
            self._unconfirmed_carrying_saves
        )

    async def _newest_checkpoint_gitlab_holds(self) -> tuple[Optional[str], Any]:
        """Return the ID of the newest checkpoint GitLab holds, with the checkpoint when it was read on the way."""
        for checkpoint_id in sorted(self._unconfirmed_carrying_saves, reverse=True):
            if checkpoint := await self._fetch_checkpoint_by_id(checkpoint_id):
                return checkpoint_id, checkpoint
        return self._newest_saved_checkpoint_id, None

    @override
    async def aget_tuple(self, config: RunnableConfig) -> Optional[CheckpointTuple]:
        # https://blog.langchain.dev/langgraph-v0-2/
        # thread_ts and parent_ts have been renamed to checkpoint_id and parent_checkpoint_id , respectively
        checkpoint_id = config.get("configurable", {}).get("checkpoint_id")
        checkpoint_ns = _requested_checkpoint_ns(config)

        # Three "latest" values live here. `latest_checkpoint` in the workflow config is the tip from before the run.
        # `_newest_saved_checkpoint_id` is the newest checkpoint GitLab confirmed storing in this run.
        # `_unconfirmed_carrying_saves` are newer saves that named rows and got no answer, so GitLab may hold them.
        reads_saved_latest = (
            not checkpoint_id
            and checkpoint_ns == TOP_LEVEL_CHECKPOINT_NS
            and self.saved_a_checkpoint
        )
        held: Any = None
        if reads_saved_latest:
            # The latest checkpoint is the newest one this run saved, when it saved one. It is read back from GitLab
            # by its ID, like any checkpoint that is asked for by ID. So a state update after the run, such as the
            # error entry of a failed run, builds on what GitLab stored, with the writes GitLab holds for it, and
            # not on the tip from before the run or on an object that the graph can still change. A save that named
            # mailbox rows and got no clear answer counts when GitLab holds it, because its rows are then consumed.
            checkpoint_id, held = await self._newest_checkpoint_gitlab_holds()
            reads_saved_latest = checkpoint_id is not None

        # execution path with checkpoint_id present is triggered when LangGraph needs to fetch specific checkpoint
        # (instead of a most recent one), this happens in following situations:
        # graph is being replayed from specific snapshot (see:
        # https://langchain-ai.github.io/langgraph/concepts/time-travel/#replaying)
        # specific checkpoint is being requested in `aget_state`
        # in both case grahp_config looks like: {'configurable': {'thread_id': '1', 'checkpoint_id': 'xyz'}}
        if checkpoint_id:
            checkpoint: Any = held or await self._fetch_checkpoint_by_id(checkpoint_id)
            if not checkpoint and reads_saved_latest:
                # GitLab accepted this checkpoint, so "none" would be wrong: a state update would then build on an
                # empty checkpoint and drop the whole session state.
                raise CheckpointFetchError(
                    f"The checkpoint this run saved last was not found: {checkpoint_id}"
                )
            if checkpoint:
                self._hydrate_incremental_state(
                    checkpoint, checkpoint["checkpoint"], checkpoint_ns
                )
        else:
            # If the latest checkpoint is fetch, we don't need to refetch it on initialization.
            # The cached `latest_checkpoint` only ever describes the top-level lineage.
            if checkpoint_ns == TOP_LEVEL_CHECKPOINT_NS and self._workflow_config.get(
                "latest_checkpoint"
            ):
                checkpoint = self._workflow_config["latest_checkpoint"]
                if checkpoint:
                    checkpoint_tuple = self.decode_graphql_checkpoint(checkpoint)
                    if checkpoint_tuple:
                        # LangGraph resumes from this checkpoint, so it is the
                        # write-side delta baseline: hydrate explicitly here
                        # (decoding itself is side-effect free).
                        self._hydrate_incremental_state(
                            checkpoint, checkpoint_tuple.checkpoint
                        )
                    return checkpoint_tuple

            # If the first checkpoint is None, it means that a flow just started and checkpoints are empty anyway —
            # for any namespace, since nested lineages only branch off an already-checkpointed flow.
            if self._workflow_config.get("first_checkpoint") is None:
                return None

            # If a flow is resumed and the latest checkpoint couldn't be fetched (<18.8 version of GitLab), fetch it.
            # This is also the only way to resolve a nested namespace's own latest checkpoint.
            checkpoint = await self._fetch_most_recent_checkpoint(checkpoint_ns)

            if checkpoint:
                self._hydrate_incremental_state(
                    checkpoint, checkpoint["checkpoint"], checkpoint_ns
                )

        if checkpoint:
            return self._convert_gitlab_checkpoint_to_checkpoint_tuple(
                checkpoint, checkpoint_ns
            )
        return None

    @override
    async def alist(
        self,
        config: Optional[RunnableConfig],
        *,
        filter: Optional[Dict[str, Any]] = None,
        before: Optional[RunnableConfig] = None,
        limit: Optional[int] = None,
    ) -> AsyncIterator[CheckpointTuple]:
        endpoint = add_compression_param(
            f"/api/v4/ai/duo_workflows/workflows/{self._workflow_id}/checkpoints"
        )
        with duo_workflow_metrics.time_gitlab_response(
            endpoint="/api/v4/ai/duo_workflows/workflows/:id/checkpoints", method="GET"
        ):
            response = await self._client.aget(
                path=endpoint,
                object_hook=checkpoint_decoder,
            )

            if not response.is_success():
                self._logger.error(
                    "Failed to fetch checkpoints for list",
                    workflow_id=self._workflow_id,
                    status_code=response.status_code,
                    response_body=response.body,
                )

            gl_checkpoints = response.body
        for gl_checkpoint in gl_checkpoints:
            try:
                if "compressed_checkpoint" in gl_checkpoint:
                    gl_checkpoint["checkpoint"] = uncompress_checkpoint(
                        gl_checkpoint["compressed_checkpoint"]
                    )
                # else: gl_checkpoint["checkpoint"] already exists from old instance, use as-is

                # Deliberately unfiltered by checkpoint_ns, as before: every lineage
                # mixed together, each tuple reporting its own namespace.
                yield self._convert_gitlab_checkpoint_to_checkpoint_tuple(
                    gl_checkpoint, _checkpoint_ns_of(gl_checkpoint)
                )
            except ValueError as e:
                log_exception(e, extra={"context": "Skipping malformed checkpoint"})
                continue

    async def _iter_checkpoint_pages(
        self,
        *,
        per_page: int = 20,
        raise_on_error: bool = False,
        channels: Optional[Sequence[str]] = None,
        # `List`, not `list`: inside the class body the bare name `list` resolves
        # to the `list()` checkpoint-saver method defined above, not the builtin.
    ) -> AsyncIterator[List[Dict[str, Any]]]:
        """Fetch raw checkpoint pages from Rails, newest-first, one HTTP request per page.

        Stops requesting further pages as soon as the caller stops iterating (e.g. once a match is found downstream) —
        this is the mechanism that makes the backwards walk cheap even for long checkpoint chains. Uses the same
        ``checkpoints`` REST endpoint as ``alist()`` / ``_fetch_most_recent_checkpoint``, following the ``X-Next-Page``
        pagination convention already used in ``duo_workflow_service/tools/duo_base_tool.py``.

        On a failed request the walk stops early: callers that treat a short walk as "nothing more to see"
        (best-effort scans) get that for free, while callers for which an incomplete walk would be a wrong
        answer pass ``raise_on_error=True`` and get an exception instead of a truncated iteration.

        A page's byte size isn't bounded — it grows with both ``per_page`` and how much state each
        checkpoint carries — and Workhorse aborts (rather than truncates) any single action response
        that can't fit in one gRPC message (see ``is_response_size_limit_error``). When that happens,
        this halves ``per_page`` and resumes after the last checkpoint yielded instead of treating it as a
        failed request, since on workflows with large checkpoints even the default ``per_page=20`` can exceed
        the limit. Only once ``per_page`` can't shrink any further does it fall through to the same
        stop-or-raise handling as any other unrecoverable page fetch failure.

        ``channels`` asks Rails to return only these channels in each checkpoint's ``channel_values``. Rails
        versions without the filter ignore it and return every channel.
        """
        page = 1
        current_per_page = per_page
        # Checkpoints already yielded, to re-derive the page when a shrink moves page boundaries.
        offset = 0
        channel_params = [("channels[]", channel) for channel in channels or []]
        while True:
            query = urlencode(
                [("per_page", current_per_page), ("page", page), *channel_params]
            )
            endpoint = add_compression_param(
                f"/api/v4/ai/duo_workflows/workflows/{self._workflow_id}/checkpoints?{query}"
            )
            try:
                with duo_workflow_metrics.time_gitlab_response(
                    endpoint="/api/v4/ai/duo_workflows/workflows/:id/checkpoints",
                    method="GET",
                ):
                    response = await self._client.aget(
                        path=endpoint, object_hook=checkpoint_decoder
                    )
            except ToolException as e:
                if (
                    is_response_size_limit_error(e)
                    and current_per_page > _MIN_CHECKPOINT_PAGE_SIZE
                ):
                    current_per_page = max(
                        _MIN_CHECKPOINT_PAGE_SIZE, current_per_page // 2
                    )
                    page = offset // current_per_page + 1
                    self._logger.warning(
                        "Checkpoint page exceeded the gRPC message size limit; "
                        "retrying with a smaller page size",
                        workflow_id=self._workflow_id,
                        page=page,
                        per_page=current_per_page,
                    )
                    continue
                self._logger.error(
                    "Failed to fetch checkpoint page",
                    workflow_id=self._workflow_id,
                    page=page,
                    per_page=current_per_page,
                    error=str(e),
                )
                if raise_on_error:
                    raise Exception(f"Failed to fetch checkpoints: {e}") from e
                return

            if not response.is_success():
                self._logger.error(
                    "Failed to fetch checkpoint page",
                    workflow_id=self._workflow_id,
                    status_code=response.status_code,
                    page=page,
                )
                if raise_on_error:
                    # Same contract as _fetch_most_recent_checkpoint: callers that cannot tell
                    # "fetch failed" from "nothing there" must not be handed an empty result.
                    raise Exception(f"Failed to fetch checkpoints: {response.body}")
                return
            if not response.body:
                return

            # After a shrink the page can start before the last checkpoint yielded.
            checkpoints = response.body[offset - (page - 1) * current_per_page :]
            offset += len(checkpoints)
            yield checkpoints

            next_page = response.headers.get("X-Next-Page")
            if not next_page:
                return
            page = int(next_page)

    async def checkpoints_reversed(
        self,
        *,
        matches: Callable[[Mapping[str, Any]], bool] = lambda _: True,
        per_page: int = 20,
        channels: Optional[Sequence[str]] = None,
    ) -> AsyncIterator[CheckpointTuple]:
        """Yield checkpoints newest-first, optionally filtered, fetched page-by-page.

        Public data-access primitive intentionally free of any "recovery" or "boundary" domain knowledge.
        ``matches`` is applied to each checkpoint's ``channel_values`` purely as a predicate; what "matching"
        means is entirely the caller's concern. Because fetching is paginated (see ``_iter_checkpoint_pages``),
        a caller that stops iterating after the first match never requests pages beyond the one containing the match.

        Args:
            matches: Predicate applied to each checkpoint's ``channel_values``; only checkpoints for which
                this returns ``True`` are yielded. Defaults to accepting all checkpoints.
            per_page: Number of checkpoints to request per HTTP page. Defaults to 20.
            channels: Only request these channels of each checkpoint's ``channel_values``. Defaults to every
                channel. Rails versions without the filter return every channel.

        Yields:
            CheckpointTuple: Decompressed, converted checkpoints in newest-first order.
        """
        async for gl_checkpoints in self._iter_checkpoint_pages(
            per_page=per_page, channels=channels
        ):
            for gl_checkpoint in gl_checkpoints:
                try:
                    if "compressed_checkpoint" in gl_checkpoint:
                        gl_checkpoint["checkpoint"] = uncompress_checkpoint(
                            gl_checkpoint["compressed_checkpoint"]
                        )
                    # Unfiltered by checkpoint_ns, as before; see `alist`.
                    checkpoint_tuple = (
                        self._convert_gitlab_checkpoint_to_checkpoint_tuple(
                            gl_checkpoint, _checkpoint_ns_of(gl_checkpoint)
                        )
                    )
                except ValueError as e:
                    log_exception(e, extra={"context": "Skipping malformed checkpoint"})
                    continue
                channel_values = checkpoint_tuple.checkpoint.get("channel_values", {})
                if matches(channel_values):
                    yield checkpoint_tuple

    def _client_save_error(
        self,
        error: ToolExceptionWithResponse,
        thread_ts: str,
    ) -> CheckpointSaveError:
        """Log a checkpoint save that failed in the executor, and return the error to raise.

        The executor reported that the request failed, after any retries, and why. Counted as status 0, and logged as
        a warning like the other ``CHECKPOINT_SAVE_EXPECTED_FAILURE_STATUSES``: usually a network failure on the user's
        side kept the executor from getting a response (Workhorse reports status 0 too when its own request times out),
        so there is nothing in our payload to fix.
        """
        duo_workflow_metrics.count_checkpoints(
            endpoint="/api/v4/ai/duo_workflows/workflows/:id/checkpoints",
            status_code=0,
            method="POST",
        )
        self._logger.warning(
            "Failed to save checkpoint",
            workflow_id=self._workflow_id,
            thread_ts=thread_ts,
            client_error=strip_url_query_strings(error.server_error or str(error)),
        )
        return CheckpointSaveError(
            f"Failed to save checkpoint: {strip_url_query_strings(str(error))}"
        )

    async def _post_checkpoint(
        self, endpoint: str, payload: Dict[str, Any], thread_ts: str
    ) -> Any:
        """Send a checkpoint save to GitLab, raising :class:`CheckpointSaveError` if it fails in the executor."""
        try:
            # Idempotent: Rails stores a re-sent checkpoint as one more header
            # row, which readers skip in favour of the latest, and skips blobs
            # it already has. So a save that got no response from GitLab is
            # retried, rather than losing the turn to a short network failure.
            return await self._client.apost(
                path=endpoint,
                body=dumps_checkpoint(payload),
                idempotent=True,
            )
        # A DWS-side timeout (ExecutorRequestTimeoutError) is not caught: the
        # executor never answered and may still have saved the checkpoint, so
        # it reaches __aexit__ as itself and a pending FINISH still finishes the
        # session. A failure the executor reports, after its retries, means it
        # knows the request got no response, or the user cancelled it, so it is
        # raised as CheckpointSaveError and __aexit__ drops the session instead
        # of finishing one whose answer may be missing.
        except ToolExceptionWithResponse as error:
            raise self._client_save_error(error, thread_ts) from error

    @override
    async def aput(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        # new_versions is an optional parameter
        # it carry information onto which channels was updated
        # it can be used to normalise checkpoints storage in db
        # and save storage space
        new_versions: ChannelVersions,
    ) -> RunnableConfig:
        configurable = config.get("configurable", {})
        self._refuse_a_write_before_admission()
        checkpoint_ns = _requested_checkpoint_ns(config)

        if not self._orbit_called:
            self._orbit_called = _get_orbit_tool_calls(checkpoint)

        incremental_enabled = self._workflow_config.get(
            "incremental_checkpoints_enabled", False
        )
        # The instance advertises that it keeps only the slim header and the blobs,
        # so channel_values in the payload are waste. Instances that don't advertise
        # it (older, or still shadow-writing) keep the full payload.
        incremental_only = write_incremental_only(incremental_enabled)
        if incremental_only:
            checkpoint_strategy = "incremental_only"
        elif incremental_enabled:
            checkpoint_strategy = "incremental"
        else:
            checkpoint_strategy = "full"

        # https://blog.langchain.dev/langgraph-v0-2/
        # thread_ts and parent_ts have been renamed to checkpoint_id and parent_checkpoint_id , respectively
        # checkpoint_strategy is a query param (not read by Rails) so it appears in
        # request logs and is searchable in Kibana for strategy monitoring.
        endpoint = (
            f"/api/v4/ai/duo_workflows/workflows/{self._workflow_id}/checkpoints"
            f"?checkpoint_strategy={checkpoint_strategy}"
        )

        payload: Dict[str, Any] = {
            "thread_ts": checkpoint["id"],
            "parent_ts": configurable.get("checkpoint_id"),
            "metadata": metadata,
        }
        # Omitted rather than sent blank for the top-level lineage, keeping the common
        # path's payload identical to what instances predating `checkpoint_ns` accept.
        if checkpoint_ns != TOP_LEVEL_CHECKPOINT_NS:
            payload["checkpoint_ns"] = checkpoint_ns

        if incremental_only:
            # The skeleton (id, ts, v, channel_versions, versions_seen,
            # updated_channels) is what Rails stores as the header and what LangGraph
            # needs to rebuild a CheckpointTuple; the blobs carry the state itself.
            payload["checkpoint"] = {
                key: value
                for key, value in checkpoint.items()
                if key != "channel_values"
            }
            # Rails filters the blob fold by this list: blobs are append-only and
            # cannot express a deletion. It normally derives it from channel_values.
            payload["channel_keys"] = list(checkpoint.get("channel_values", {}).keys())
        else:
            payload["compressed_checkpoint"] = compress_checkpoint(checkpoint)

        if incremental_enabled:
            state = self._incremental_state_for(checkpoint_ns)
            parent_checkpoint_id = configurable.get("checkpoint_id")
            stale_cache = (
                state.prev_checkpoint_id is not None
                and parent_checkpoint_id != state.prev_checkpoint_id
            )
            if stale_cache:
                # No cache reset needed: force_rewrite below skips delta
                # computation, and the baseline is only committed on success.
                self._logger.warning(
                    "Stale incremental checkpoint cache detected; writing all channels as a full group",
                    expected_prev_checkpoint_id=parent_checkpoint_id,
                    cached_prev_checkpoint_id=state.prev_checkpoint_id,
                    checkpoint_ns=checkpoint_ns,
                )

            channel_blobs, rewritten = _serialize_channel_blobs(
                checkpoint,
                new_versions,
                state.prev_channel_values,
                force_rewrite=stale_cache,
            )
            rewrote_history = not rewritten.isdisjoint(_GROUP_START_CHANNELS)
            # A genuine group boundary: the workflow's first checkpoint, a stale-cache
            # reset, or a history rewrite.
            is_group_start = (
                state.prev_checkpoint_id is None or stale_cache or rewrote_history
            )
            if is_group_start:
                # A group must be self-contained (issue 605653): re-seed EVERY channel
                # as a full snapshot so this group reconstructs without a prior group or
                # the checkpoint header. Otherwise keep the per-channel deltas above.
                step_blobs = channel_blobs
                channel_blobs = _serialize_all_channels_full(checkpoint)
                # Also keep the step's ui_chat_log delta, which has the snapshot's version.
                # Rails reads it instead of the snapshot to rebuild the message history.
                channel_blobs.extend(
                    blob
                    for blob in step_blobs
                    if blob["channel"] == "ui_chat_log"
                    and blob["step_action"] == "conversation"
                )
            next_current_thread = state.current_thread + (
                1 if stale_cache or rewrote_history else 0
            )
            payload["channel_blobs"] = channel_blobs
            payload["current_thread"] = next_current_thread
            self._logger.info(
                "Incremental checkpoint sizes",
                thread_ts=checkpoint["id"],
                current_thread=next_current_thread,
                checkpoint_ns=checkpoint_ns,
                compressed_checkpoint_bytes=(
                    len(payload["compressed_checkpoint"])
                    if "compressed_checkpoint" in payload
                    else None
                ),
                channel_blobs_total_bytes=sum(len(b["data"]) for b in channel_blobs),
                channel_blob_count=len(channel_blobs),
                write_incremental_only=incremental_only,
            )

        if (model_metadata := current_model_metadata_context.get()) is not None:
            # Exclude `api_key`: this JSON is persisted by GitLab Rails and later
            # echoed back verbatim as a gRPC header for provider-stickiness replay
            # (see ModelMetadataInterceptor), so it must never carry a live secret.
            payload["model_metadata_json"] = model_metadata.model_dump_json(
                exclude={"llm_definition", "friendly_name", "api_key"}
            )

        if flow_metadata := current_monitoring_context.get().flow_versioning_fields():
            payload["flow_metadata_json"] = json.dumps(flow_metadata)

        consumed_message_ids = self._name_consumed_messages(
            payload, checkpoint_ns, configurable.get("checkpoint_id"), metadata
        )

        with duo_workflow_metrics.time_gitlab_response(
            endpoint="/api/v4/ai/duo_workflows/workflows/:id/checkpoints", method="POST"
        ):
            response = await self._post_checkpoint(endpoint, payload, checkpoint["id"])
            duo_workflow_metrics.count_checkpoints(
                endpoint="/api/v4/ai/duo_workflows/workflows/:id/checkpoints",
                status_code=(
                    response.status_code
                    if isinstance(response, GitLabHttpResponse)
                    else "unknown"
                ),
                method="POST",
            )

        if not response.is_success():
            # GitLab answers 409 when a named message is not a queued or consumed message of the session. The saver
            # names only rows it listed for this session, so a stop handed one back. Any other cause would be a bug,
            # and the end of the session's pipeline then reconciles its status.
            if response.status_code == HTTPStatus.CONFLICT and consumed_message_ids:
                raise self._refuse_save(
                    checkpoint["id"], consumed_message_ids, response
                )
            log_method = (
                self._logger.warning
                if response.status_code in CHECKPOINT_SAVE_EXPECTED_FAILURE_STATUSES
                else self._logger.error
            )
            log_method(
                "Failed to save checkpoint",
                workflow_id=self._workflow_id,
                thread_ts=checkpoint["id"],
                status_code=response.status_code,
                response_body=response.body,
            )
            error_class = (
                CheckpointAccessDeniedError
                if response.status_code in CHECKPOINT_SAVE_ACCESS_DENIED_STATUSES
                else CheckpointSaveError
            )
            # Status 0: the executor got no response from GitLab and gave no
            # reason, so the empty body says nothing.
            detail = (
                "the executor got no response from GitLab (status 0)"
                if response.status_code == 0
                else response.body
            )
            raise error_class(f"Failed to save checkpoint: {detail}")

        # Before anything below can raise: GitLab stored the save, so the rows it named are consumed.
        self._mailbox_ledger.settle(checkpoint_ns, consumed_message_ids)

        if checkpoint_ns == TOP_LEVEL_CHECKPOINT_NS:
            # Only a checkpoint GitLab stored can be the latest one. A nested run has its own lineage. IDs sort by
            # time (`InMemorySaver` answers "latest" with `max` too), so the order saves finish in doesn't matter.
            self._newest_saved_checkpoint_id = max(
                filter(None, (self._newest_saved_checkpoint_id, checkpoint["id"]))
            )
            # An unconfirmed save older than this one is its ancestor, so only a newer one can be the latest.
            self._unconfirmed_carrying_saves = [
                unconfirmed
                for unconfirmed in self._unconfirmed_carrying_saves
                if unconfirmed > checkpoint["id"]
            ]

        if incremental_enabled:
            # Advance the delta bookkeeping only for a checkpoint the server
            # accepted; state pointing past an unsaved checkpoint corrupts every
            # later delta and desyncs current_thread from what the server has.
            state.prev_channel_values = dict(checkpoint.get("channel_values", {}))
            state.prev_checkpoint_id = checkpoint["id"]
            state.current_thread = next_current_thread

        self._logger.info(
            "Checkpoint saved",
            thread_ts=checkpoint["id"],
            parent_ts=configurable.get("checkpoint_id"),
            checkpoint_strategy=checkpoint_strategy,
        )

        # Only the checkpoint saved on top of the id the deferring aput_writes
        # saw can carry its payload, so only that save may release the status.
        await self._flush_deferred_statuses(
            _FlushPoint.ON_NEXT_CHECKPOINT,
            checkpoint_id=configurable.get("checkpoint_id"),
        )

        return {
            "configurable": {
                "thread_id": self._workflow_id,
                "checkpoint_id": checkpoint["id"],
                # Required: LangGraph's `patch_checkpoint_map` reads it for any
                # checkpoint with parents, i.e. for every nested run.
                "checkpoint_ns": checkpoint_ns,
            }
        }

    def _holds_resolved_interrupts(self, step: str) -> bool:
        """Whether the resolved interrupts of a step are held back for now, not stored.

        A step in which no task paused in this request may finish, and then nothing reads its interrupts again, so
        storing the resolved ones would be a wasted write. They stay in `_resolved_tasks`, and the next pause of the
        step stores them with its own batch. A step with a pause stays open, so they are stored at once.

        Args:
            step: The ID of the checkpoint the step's writes belong to.
        """
        return step not in self._steps_with_a_pause

    @override
    async def aput_writes(
        self,
        config: RunnableConfig,
        writes: Sequence[Tuple[str, Any]],
        task_id: str,
        task_path: str = "",
        # We are ignoring this parameter for now since we don't care for the order the pending writes are fetched in
    ) -> None:
        self._refuse_a_write_before_admission()
        configurable = config.get("configurable", {})
        checkpoint_ns = _requested_checkpoint_ns(config)

        # Before the first `await`, so the rows are parked when the save built on this checkpoint starts (a guard
        # test holds that order).
        self._mailbox_ledger.park(
            checkpoint_ns, configurable.get("checkpoint_id"), task_id, writes
        )

        status = self._get_workflow_status_event(writes)

        # A nested run writes the same top-level `status` channel as the flow, so reaching
        # its terminal node must not end the session the user is still in. Only the
        # session-ending events are filtered: "blocked awaiting the user" is true of the
        # whole session whichever lineage discovered it, and suppressing it would hang the
        # flow instead of prompting.
        if (
            status in TERMINAL_WORKFLOW_STATUS_EVENTS
            and checkpoint_ns != TOP_LEVEL_CHECKPOINT_NS
        ):
            self._logger.debug(
                "Ignoring session-ending status write from a nested checkpoint lineage",
                status_event=status,
                checkpoint_ns=checkpoint_ns,
            )
            status = None

        checkpoint_id = configurable.get("checkpoint_id")
        workflow_id = configurable.get("thread_id")

        # Park the status until the checkpoint carrying its writes is durable:
        # only the aput arriving with this same checkpoint id builds on them, so
        # only it may release the status. (An __interrupt__ write never carries a
        # status — LangGraph drops the task's channel writes on GraphInterrupt —
        # so the path below has nothing to defer.)
        if status:
            self._defer_status(status, _flush_point_for(status), checkpoint_id)

        # Only interrupts are stored, and the mailbox ledger rests on that (see `MailboxLedger`).
        if not writes:
            return None
        step = str(checkpoint_id)
        if writes[0][0] == INTERRUPT:
            self._paused_tasks[step].add(task_id)
            self._steps_with_a_pause.add(step)
        elif task_id in self._paused_tasks[step] and all(
            channel != ERROR for channel, _ in writes
        ):
            # A task that paused and then writes anything but an error is not waiting any more.
            # An error leaves it waiting: a retry asks again.
            self._paused_tasks[step].discard(task_id)
            self._resolved_tasks[step].add(task_id)
            writes = []
            if self._holds_resolved_interrupts(step):
                return None
        else:
            return None

        # A task whose interrupt was resolved is stored as an interrupt write with no
        # interrupts in it, which replaces the one it paused on.
        cleared_tasks = [
            (resolved_task, [(INTERRUPT, ())])
            for resolved_task in sorted(self._resolved_tasks.pop(step, ()))
        ]
        encoded_writes = []
        for writer, task_writes in [(task_id, writes), *cleared_tasks]:
            for idx, (channel, val) in enumerate(task_writes):
                t, bval = self.serde.dumps_typed(val)
                encoded_writes.append(
                    {
                        "task": writer,
                        "channel": channel,
                        "data": base64.b64encode(bval).decode("utf-8"),
                        "write_type": t,
                        "idx": idx,
                    }
                )

        endpoint = (
            f"/api/v4/ai/duo_workflows/workflows/{workflow_id}/checkpoint_writes_batch"
        )
        # GitLab refuses a batch over its row limit, so a task's rows go out first, which keeps its pause safe if a
        # later chunk of clears is refused, and the clears follow in chunks.
        for start in range(0, len(encoded_writes), _MAX_CHECKPOINT_WRITES_PER_BATCH):
            with duo_workflow_metrics.time_gitlab_response(
                endpoint="/api/v4/ai/duo_workflows/workflows/:id/checkpoint_writes_batch",
                method="POST",
            ):
                result = await self._client.apost(
                    path=endpoint,
                    body=json.dumps(
                        {
                            "thread_ts": checkpoint_id,
                            "checkpoint_writes": encoded_writes[
                                start : start + _MAX_CHECKPOINT_WRITES_PER_BATCH
                            ],
                        }
                    ),
                )
            self._logger.info(
                "Checkpoint updated with pending writes",
                thread_ts=checkpoint_id,
                parent_ts=configurable.get("checkpoint_id"),
                result=result,
            )
        return None

    def _convert_gitlab_checkpoint_to_checkpoint_tuple(
        self,
        gl_checkpoint: Dict[str, Any],
        checkpoint_ns: str = TOP_LEVEL_CHECKPOINT_NS,
    ) -> CheckpointTuple:
        """Convert a fetched checkpoint (REST- or GraphQL-shaped) into a ``CheckpointTuple``.

        ``checkpoint_ns`` is echoed into both ``config`` and ``parent_config``: a parent checkpoint always belongs to
        the same lineage as its child.
        """
        pending_writes = None
        if "checkpoint_writes" in gl_checkpoint:
            pending_writes = _latest_interrupts(
                [
                    (
                        w.get("id", 0),
                        w["task"],
                        w["channel"],
                        self.serde.loads_typed(
                            (w["write_type"], base64.b64decode(w["data"]))
                        ),
                    )
                    for w in gl_checkpoint["checkpoint_writes"]
                ]
            )
            self._paused_tasks[gl_checkpoint["thread_ts"]].update(
                task for task, channel, _ in pending_writes if channel == INTERRUPT
            )

        return CheckpointTuple(
            config={
                "configurable": {
                    "thread_id": self._workflow_id,
                    "checkpoint_id": gl_checkpoint["thread_ts"],
                    "checkpoint_ns": checkpoint_ns,
                }
            },
            checkpoint=gl_checkpoint["checkpoint"],
            metadata=gl_checkpoint["metadata"],
            pending_writes=pending_writes,
            parent_config={
                "configurable": {
                    "thread_id": self._workflow_id,
                    "checkpoint_id": gl_checkpoint["parent_ts"],
                    "checkpoint_ns": checkpoint_ns,
                }
            },
        )

    def _get_workflow_status_event(
        self,
        writes: Sequence[Tuple[str, Any]],
    ) -> Optional[WorkflowStatusEventEnum]:
        """Status events are accepted by GitLab Rails API to change a workflow status from one to another, using a state
        machine.

        For example, `drop` status event changes a workflow status from
        `created`, `running` or `paused` to `failed`.
        For workflow status `not started`, there is no status event
        Resume, Retry and start workflow events are handled with  self._get_initial_status_event method
        """
        status_event = None
        is_changed, value = _attribute_dirty("status", writes)
        if is_changed:
            if value is None or value in NOOP_WORKFLOW_STATUSES:
                return status_event
            checkpoint_status = WORKFLOW_STATUS_TO_CHECKPOINT_STATUS.get(value)
            if checkpoint_status:
                status_event = CHECKPOINT_STATUS_TO_STATUS_EVENT.get(checkpoint_status)

        return status_event

    def log_if_finished_due_to_stopped(self, status: str):
        if status == "stopped":
            self._logger.warning("Marking session successful because it's stopped")
