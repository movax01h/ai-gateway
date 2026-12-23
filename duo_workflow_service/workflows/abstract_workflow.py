# pylint: disable=direct-environment-variable-reference,unknown-option-value,too-many-instance-attributes,dangerous-default-value
import asyncio
import json
import os
from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import (
    Any,
    Callable,
    Dict,
    Literal,
    Mapping,
    NoReturn,
    Optional,
    Sequence,
    get_args,
)
from uuid import uuid4

import structlog
from dependency_injector.wiring import Provide, inject
from gitlab_cloud_connector import (
    CloudConnectorConfig,
    CloudConnectorUser,
    NoServiceNameError,
)
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.runnables import RunnableConfig

# pylint disable are going to be fixed via
# https://gitlab.com/gitlab-org/duo-workflow/duo-workflow-service/-/issues/78
from langgraph.checkpoint.base import (  # pylint: disable=no-langgraph-langchain-imports
    BaseCheckpointSaver,
    CheckpointTuple,
)
from langgraph.errors import (  # pylint: disable=no-langgraph-langchain-imports
    GraphRecursionError,
)
from langgraph.types import Command
from langsmith import traceable, tracing_context
from pydantic import BaseModel, ConfigDict, field_validator

from ai_gateway.container import ContainerApplication
from ai_gateway.prompts import BasePromptRegistry
from ai_gateway.structured_logging import request_data_logging_suppressed
from contract import contract_pb2
from duo_workflow_service.agent_platform.constants import (
    METADATA_ONLY_FLOWS,
    RECURSION_LIMIT,
    SYNC_CHECKPOINT_FLOWS,
)
from duo_workflow_service.agent_platform.utils.exceptions import (
    NotifiableAgentException,
)
from duo_workflow_service.audit_events.callback_handler import AuditEventCallbackHandler
from duo_workflow_service.audit_events.client import AuditEventClient
from duo_workflow_service.audit_events.collector import AuditEventCollector
from duo_workflow_service.audit_events.context import (
    audit_collector_context,
)
from duo_workflow_service.audit_events.event_types import (
    SessionStartedEvent,
)
from duo_workflow_service.audit_events.session_model import resolved_session_model
from duo_workflow_service.checkpointer.content_retention import ERROR_NOTICE_ID_PREFIX
from duo_workflow_service.checkpointer.gitlab_workflow import GitLabWorkflow
from duo_workflow_service.checkpointer.gitlab_workflow_utils import (
    SUCCESSFUL_WORKFLOW_EXECUTION_STATUSES,
    CheckpointSourceEnum,
    WorkflowStatusEventEnum,
)
from duo_workflow_service.checkpointer.node_lifecycle import (
    NodeEventLog,
    NodeLifecycleCallbackHandler,
)
from duo_workflow_service.checkpointer.notifier import UserInterface
from duo_workflow_service.checkpointer.write_mode import (
    incremental_checkpoints_enabled,
)
from duo_workflow_service.client_capabilities import (
    AUTO_MODE_CAPABILITY,
    is_client_capable,
)
from duo_workflow_service.components import ToolsRegistry
from duo_workflow_service.components.tools_registry import (
    ceiling_exempt_tool_names,
    pre_approved_tool_names,
)
from duo_workflow_service.entities import DuoWorkflowStateType, WorkflowStatusEnum
from duo_workflow_service.entities.server_tool_blocks import web_search_denied_domains
from duo_workflow_service.entities.state import (
    ApprovalSource,
    MessageTypeEnum,
    ToolStatus,
    UiChatLog,
    policy_ref_to_log_dict,
)
from duo_workflow_service.errors.typing import (
    BOUNDARY_TOKEN_EXPIRED_MESSAGE,
    GENERIC_WORKFLOW_ERROR_MESSAGE,
    CheckpointRefusedError,
    InvalidRequestException,
    ModelBoundaryRejectedError,
    NamespaceLevelWorkflowNotSupportedException,
    NotifiableException,
    WorkflowAlreadyFinishedException,
    WorkflowTokenRejectedError,
    find_model_boundary_refusal,
)
from duo_workflow_service.executor.outbox import Outbox, OutboxSignal
from duo_workflow_service.gitlab.events import get_event
from duo_workflow_service.gitlab.executor_http_client import ExecutorGitLabHttpClient
from duo_workflow_service.gitlab.gitlab_api import (
    Namespace,
    Project,
    WorkflowConfig,
    empty_workflow_config,
    fetch_workflow_and_container_data,
)
from duo_workflow_service.gitlab.help_links import (
    gitlab_relative_url_root,
    gitlab_web_url,
)
from duo_workflow_service.gitlab.http_client import GitlabHttpClient
from duo_workflow_service.gitlab.schema import PromptInjectionProtectionLevel
from duo_workflow_service.gitlab.url_parser import (
    SESSION_URL_PATH,
    sanitize_url_credentials,
)
from duo_workflow_service.model_routing import (
    RoutingOutcome,
    route_default_model,
    track_routing_decision,
)
from duo_workflow_service.monitoring import duo_workflow_metrics
from duo_workflow_service.status_updater.gitlab_status_updater import (
    GitLabStatusUpdater,
    SessionAlreadyStopped,
)
from duo_workflow_service.tools.mcp_tools import (
    FirstPartyVerdict,
    McpToolConfig,
    convert_mcp_tools_to_configs,
)
from duo_workflow_service.tools.toolset import OnApprovalNeeded
from duo_workflow_service.tools.version_compatibility import (
    strips_client_mcp_trust,
    supports_tool_access_policies_field,
)
from duo_workflow_service.tracking import (
    MonitoringContext,
    current_monitoring_context,
    log_exception,
    tag_current_run,
)
from duo_workflow_service.workflows.type_definitions import (
    AIO_CANCEL_BOUNDARY_TOKEN_EXPIRED,
    AIO_CANCEL_INFRA_STOP_WORKFLOW_REQUEST,
    AIO_CANCEL_STOP_WORKFLOW_REQUEST,
    BOUNDARY_TOKEN_EXPIRED_DROP_REASON,
    AdditionalContext,
    cancel_message,
)
from lib.context import agent_mode, client_type
from lib.context.model import current_model_metadata_context, model_boundary_note_ctx
from lib.context.orbit import is_orbit_tool
from lib.events import GLReportingEventContext
from lib.feature_flags.context import FeatureFlag, is_feature_enabled
from lib.internal_events import InternalEventAdditionalProperties, InternalEventsClient
from lib.internal_events.context import current_event_context
from lib.internal_events.event_enum import EventEnum, EventLabelEnum
from lib.langsmith_tracing import get_langsmith_trace_headers
from lib.language_server import LanguageServerVersion
from lib.session_owner import set_session_owner_username
from lib.verbose_ai_logs import is_extended_logging_enabled

# Constants
QUEUE_MAX_SIZE = 1
STREAMING_QUEUE_MAX_SIZE = 10
MAX_TOKENS_TO_SAMPLE = 8192
DEBUG = os.getenv("DEBUG")
MAX_MESSAGES_TO_DISPLAY = 5
# Same bound the executor HTTP client puts on a GraphQL round trip.
SESSION_DROP_TIMEOUT_S = 10.0
# Modes this build knows. Any other value falls back to the auto_mode capability.
_KNOWN_AGENT_MODES = frozenset(
    {
        contract_pb2.AGENT_MODE_BUILD,
        contract_pb2.AGENT_MODE_PLAN,
        contract_pb2.AGENT_MODE_AUTO,
    }
)


_STANDARD_CONTEXT_CATEGORY = "agent_platform_standard_context"


def _flow_inputs(
    additional_context: Optional[Sequence[AdditionalContext]],
) -> dict[str, Mapping[str, Any]]:
    """Parse only the flow's standard-context envelope into ``{category: content}``.

    Other envelopes can carry user text, such as the triggering comment, and no tool needs them. An envelope whose
    content is not a JSON object is skipped. When a category arrives in several versions, the last one wins: tools read
    stable keys, so they need no version negotiation.
    """
    inputs: dict[str, Mapping[str, Any]] = {}
    for item in additional_context or []:
        if item.category != _STANDARD_CONTEXT_CATEGORY or not item.content:
            continue
        try:
            content = json.loads(item.content)
        except json.JSONDecodeError:
            continue
        if isinstance(content, dict):
            inputs[item.category] = content
    return inputs


def _claim_requests_ceiling(raw: Any) -> bool:
    """Whether an unparsable claim still asks for the ceiling, so it can fail closed."""
    try:
        data = json.loads(raw) if isinstance(raw, str) else raw
    except (TypeError, ValueError):
        return False
    # Any value other than absent or false fails closed, matching how leniently it parses.
    return isinstance(data, dict) and data.get("ceiling") not in (None, False)


def _request_origin_known() -> bool:
    """Whether this service knows its own issuer, so a self-issued token can be recognised."""
    try:
        _ = CloudConnectorConfig().service_name
    except NoServiceNameError:
        return False
    return True


def _token_issued_by_dws(user: CloudConnectorUser) -> bool:
    claims = getattr(user, "claims", None)
    if not claims:
        return False

    try:
        self_issued_by = CloudConnectorConfig().service_name
    except NoServiceNameError:
        # Unknown origin must not widen the carve-out, so fall back to the field.
        return False

    return claims.issuer == self_issued_by


TOOL_ACCESS_POLICIES_UNAVAILABLE_MESSAGE = (
    "GitLab Duo could not load the tool rules for this session. Try again later."
)
TOOL_ACCESS_POLICIES_DROP_REASON = "tool_rules_unavailable"
_TOOL_ACCESS_POLICY_KEYS = {"allow", "ask", "deny"}


class ToolAccessPolicies(BaseModel):
    model_config = ConfigDict(extra="ignore")

    allow: list[str] = []
    ask: list[str] = []
    deny: list[str] = []
    # Set by Rails when the governance ceiling is enabled, only on a policy it resolved. It is
    # inside the signed claim, so a client cannot drop it. Older GitLab omits it and the
    # ceiling stays off. With it, empty lists mean governance ran and allowed nothing, so only
    # the registry baseline and start_flows stay pre-approved, not the read-only exemption.
    # The same holds whenever allow is empty.
    ceiling: bool = False
    # Names Rails owns as first-party, with their verdict. Sent on ungoverned surfaces too, so it never counts towards
    # whether governance is active.
    first_party_tools: dict[str, FirstPartyVerdict] = {}
    # Tools left at the built-in default of ask that Rails lets auto mode run without a
    # prompt. Applied only on a turn whose client declared auto mode and can prompt.
    promote: list[str] = []
    # How a call that needs approval is handled in this session. Rails signs the first value, `dont_ask`, only for a
    # client-executed session that cannot ask: deny a tool approval nobody can answer instead of halting. Any other
    # value is ignored, so the run keeps halting. Later iterations add values, see
    # https://gitlab.com/gitlab-org/gitlab/-/work_items/613544.
    approval_mode: Optional[Literal["dont_ask"]] = None

    @field_validator("approval_mode", mode="before")
    @classmethod
    def _coerce_approval_mode(cls, value: Any) -> Optional[str]:
        """Accept only the values this service knows, and degrade anything else to none.

        Rails and this service skew on self-managed instances, so a value this service does not know (one a later GitLab
        adds, or a wrong type) must keep the run halting, not fail the rest of the claim closed.
        """
        if value is None or value == "dont_ask":
            return value
        structlog.stdlib.get_logger("workflow").warning(
            "Ignoring an approval_mode value this service does not know",
            value_type=type(value).__name__,
            value=value if isinstance(value, str) else None,
        )
        return None

    @field_validator("promote", mode="before")
    @classmethod
    def _coerce_promote(cls, value: Any) -> list[str]:
        """Degrade a malformed list to none.

        Promotion only ever adds pre-approvals, so dropping it is the safe direction and must not fail the rest of the
        claim closed.
        """
        if value is None:
            return []
        if not isinstance(value, list):
            structlog.stdlib.get_logger("workflow").warning(
                "Ignoring a promote list that is not a list",
                value_type=type(value).__name__,
            )
            return []
        if not all(isinstance(name, str) for name in value):
            structlog.stdlib.get_logger("workflow").warning(
                "Ignoring a promote list with entries that are not tool names",
            )
            return []
        return value

    @field_validator("first_party_tools", mode="before")
    @classmethod
    def _drop_unknown_verdicts(cls, value: Any) -> Any:
        """Drop entries with a verdict this service does not know, keeping the rest of the claim in force.

        Rails and this service skew on self-managed instances, so a verdict added later must cost only that tool its
        exemption, not fail the whole claim closed. A null map means no exemptions, like an absent one. A list, string
        or other shape breaks the contract and fails the claim closed.
        """
        if value is None:
            return {}
        if not isinstance(value, dict):
            return value

        known = {
            name: verdict
            for name, verdict in value.items()
            if verdict in get_args(FirstPartyVerdict)
        }
        if len(known) != len(value):
            structlog.stdlib.get_logger("workflow").warning(
                "Ignoring first-party tools with unknown verdicts",
                dropped=sorted(str(name) for name in value.keys() - known.keys()),
            )
        return known


@dataclass(frozen=True)
class _UnparsableClaim:
    error: Exception
    # The claim still asks for the ceiling, so the ceiling fails closed too.
    requests_ceiling: bool


def _parse_tool_access_policies(
    user: CloudConnectorUser,
) -> ToolAccessPolicies | _UnparsableClaim | None:
    """Parse the tool_access_policies claim; None when the claim is absent or empty."""
    claims = getattr(user, "claims", None)
    if not claims or not claims.extra:
        return None

    raw = claims.extra.get("tool_access_policies")
    if not raw:
        return None

    try:
        if isinstance(raw, str):
            return ToolAccessPolicies.model_validate_json(raw)
        return ToolAccessPolicies.model_validate(raw)
    except Exception as error:
        return _UnparsableClaim(
            error=error, requests_ceiling=_claim_requests_ceiling(raw)
        )


_SLACK_TOOL_NAME_PREFIX = "slack_"


def _runs_without_external_mcp_setting(llm_name: str) -> bool:
    """Whether a trusted tool runs without "Allow external MCP tools": Orbit's and the GitLab for Slack app's.

    Other trusted tools, such as GitLab MCP's, stay behind the setting. ADR-005's bridge rule: replace this with the
    tool's origin once tools carry one (https://gitlab.com/gitlab-org/gitlab/-/work_items/635112).
    """
    return is_orbit_tool(llm_name) or llm_name.startswith(_SLACK_TOOL_NAME_PREFIX)


# The client type the Duo CLI and Language Server websocket send; only their releases reserve
# the `duo` MCP server name for the first-party server.
_FIRST_PARTY_CLIENT_TYPE = "node-websocket"


def _first_party_untrusted_reason(
    user: CloudConnectorUser,
    request_client_type: Optional[str],
    language_server_version: Optional[LanguageServerVersion],
) -> Optional[str]:
    """Why the client cannot be trusted with first-party tool names, or None when it can.

    The claim names a first-party tool, but the client picks its tool names. Only a client that reserves the `duo`
    server name can be held to the claim. A DWS-issued token reaches runner flows too, where every MCP tool counts as
    client-injected.
    """
    if _token_issued_by_dws(user):
        return "dws_issued_token"
    if request_client_type != _FIRST_PARTY_CLIENT_TYPE:
        return "client_type"
    if not (
        language_server_version
        and language_server_version.supports_first_party_mcp_tools()
    ):
        return "language_server_version"
    return None


@dataclass(frozen=True)
class GraphInvocation:
    """The input, config and runtime context one run of the compiled graph streams from."""

    graph_input: Any
    graph_config: RunnableConfig
    # Handed to every node as `runtime.context`.
    context: Any = None

    @property
    def context_kwargs(self) -> dict[str, Any]:
        """The keyword argument that hands the graph its runtime context.

        Empty when there is none, so a run without one streams with the arguments it always has.
        """
        return {} if self.context is None else {"context": self.context}


class AbstractWorkflow(ABC):
    """Abstract base class for workflow implementations.

    Provides a structure for creating workflow classes with common functionality.
    """

    _outbox: Outbox
    _workflow_id: str
    _project: Project | None
    _namespace: Namespace | None
    _workflow_config: WorkflowConfig
    _http_client: GitlabHttpClient
    _workflow_metadata: dict[str, Any]
    is_done: bool = False
    # True once the graph stream has ended, however it ended; only teardown remains.
    graph_ended: bool = False
    routing_replaced_default: bool = False
    last_error: BaseException | None = None
    # GitLab stopped the session while the run was going: a save that names a handed-back message was refused.
    _stopped_by_gitlab: bool = False
    # Set by the server when the token does not authorize this workflow; the run
    # then fails loudly instead of the stream aborting before Rails hears of it.
    token_rejection: WorkflowTokenRejectedError | None = None
    checkpoint_notifier: Optional[UserInterface] = None
    # Whether the run got inside GitLabWorkflow, whose __aexit__ then owns the session's final status.
    _checkpointer_entered: bool = False
    _workflow_type: GLReportingEventContext
    _stream: bool = False
    _additional_context: list[AdditionalContext] | None
    _mcp_tools: list[McpToolConfig]
    _approval: Optional[contract_pb2.Approval]
    _prompt_registry: BasePromptRegistry
    _language_server_version: Optional[LanguageServerVersion]

    @inject
    def __init__(
        self,
        workflow_id: str,
        workflow_metadata: Dict[str, Any],
        workflow_type: GLReportingEventContext,
        user: CloudConnectorUser,
        mcp_tools: list[contract_pb2.McpTool] = [],
        additional_context: Optional[list[AdditionalContext]] = None,
        approval: Optional[contract_pb2.Approval] = None,
        prompt_registry: BasePromptRegistry = Provide[
            ContainerApplication.pkg_prompts.prompt_registry
        ],
        internal_event_client: InternalEventsClient = Provide[
            ContainerApplication.internal_event.client
        ],
        language_server_version: Optional[LanguageServerVersion] = None,
        preapproved_tools: Optional[list[str]] = [],
        streaming: bool = False,  # pylint: disable=unused-argument
        audit_event_enabled: bool = Provide[
            ContainerApplication.audit_event.config.enabled  # type: ignore[attr-defined]
        ],
        audit_event_buffer_size: int = Provide[
            ContainerApplication.audit_event.config.buffer_size  # type: ignore[attr-defined]
        ],
        audit_event_flush_interval: float = Provide[
            ContainerApplication.audit_event.config.flush_interval_seconds  # type: ignore[attr-defined]
        ],
        audit_event_max_retries: int = Provide[
            ContainerApplication.audit_event.config.max_retries  # type: ignore[attr-defined]
        ],
        resume_checkpoint_ts: Optional[str] = None,
    ):
        self._outbox = Outbox(
            exact_http_responses=supports_tool_access_policies_field()
        )
        self._workflow_id = workflow_id
        # Strip any embedded userinfo from git_url at the boundary: executors
        # may forward an origin URL carrying the workflow OAuth token, and the
        # value must not live on the workflow for the whole session.
        if git_url := workflow_metadata.get("git_url"):
            workflow_metadata["git_url"] = sanitize_url_credentials(git_url)
        self._workflow_metadata = workflow_metadata
        self._user = user
        self._resume_checkpoint_ts = resume_checkpoint_ts
        self.log = structlog.stdlib.get_logger("workflow").bind(workflow_id=workflow_id)
        self._http_client = ExecutorGitLabHttpClient(self._outbox)
        self._workflow_type = workflow_type
        self._additional_context = additional_context
        # Parsed once here because tool conversion needs the first-party names before
        # _merge_jwt_governance_claims runs.
        self._claimed_tool_access_policies = _parse_tool_access_policies(user)
        self._language_server_version = language_server_version
        self._raw_mcp_tools = mcp_tools
        self._first_party_untrusted_reason = _first_party_untrusted_reason(
            user, client_type.get(), language_server_version
        )
        self._use_first_party_tools(
            self._claimed_tool_access_policies.first_party_tools
            if isinstance(self._claimed_tool_access_policies, ToolAccessPolicies)
            else {}
        )
        self._approval = approval
        if approval is not None and approval.HasField("approval"):
            approved = approval.approval
            self.log.info(
                "Received tool call approval from client",
                tool_name=approved.tool_name,
                remember_approval=approved.remember_approval,
                # None distinguishes clients that never sent the field from
                # ones that explicitly sent APPROVAL_SOURCE_UNSPECIFIED.
                approval_source=(
                    ApprovalSource.from_proto(approved.approval_source)
                    if approved.HasField("approval_source")
                    else None
                ),
                # Same presence rule for the provenance submessage: None means
                # the client never sent policy_ref.
                policy_ref=(
                    policy_ref_to_log_dict(approved.policy_ref)
                    if approved.HasField("policy_ref")
                    else None
                ),
            )
        self._prompt_registry = prompt_registry
        self._workflow_config = empty_workflow_config()
        self._internal_event_client = internal_event_client
        self._preapproved_tools = preapproved_tools
        self._denied_tools: list[str] = []
        self._ask_tools: list[str] = []
        # Admin per-tool `allow` verdicts from the JWT, kept apart from the client's
        # own preapproved_tools so v1 flows honour governance without also adopting
        # client-declared pre-approvals they never accepted before.
        self._governance_allowed_tools: list[str] = []
        # `None` means the ceiling is off; an empty set means it is on and permits nothing.
        self._admin_allowed_preapprovals: Optional[set[str]] = None
        # Kept apart from _preapproved_tools: chat state checkpoints that list, and
        # promotion holds for this turn only.
        self._promoted_tools: list[str] = []
        # What promotion would cover whatever this turn's mode, to check a replayed auto_mode receipt.
        self._promotable_tools: list[str] = []
        self._ceiling_claim_unparsable = False
        # Whether Rails' policy governs this session, a claim that failed closed included.
        self._governance_applied = False
        self._session_url: Optional[str] = None
        self._last_gitlab_status: WorkflowStatusEventEnum | None = None
        self._first_response_metric_recorded = False
        self._audit_event_enabled = audit_event_enabled
        self._audit_event_buffer_size = audit_event_buffer_size
        self._audit_event_flush_interval = audit_event_flush_interval
        self._audit_event_max_retries = audit_event_max_retries

    async def run(self, goal: str) -> None:
        with duo_workflow_metrics.time_workflow(
            workflow_type=self._workflow_type.value
        ):
            extended_logging = is_extended_logging_enabled()
            monitoring_context: MonitoringContext = current_monitoring_context.get()

            tracing_metadata = {
                # Defense in depth: sanitize again at the sink so a git_url set
                # after __init__ can never leak credentials to LangSmith.
                "git_url": sanitize_url_credentials(
                    self._workflow_metadata.get("git_url", "")
                ),
                "git_sha": self._workflow_metadata.get("git_sha", ""),
                "workflow_type": self._workflow_type.value,
                "thread_id": self._workflow_id,
                # Flow versioning identifiers, populated for registry/inline flows only
                # (legacy flows leave these unset, so they are omitted).
                **monitoring_context.flow_versioning_fields(),
            }

            # By default, tracing follows extended_logging. Only disable if LANGSMITH_TRACING_V2 is explicitly "false"
            langsmith_tracing_v2_env = os.getenv("LANGSMITH_TRACING_V2", "").lower()
            # A metadata-only flow sends no trace and logs no LLM request body, whatever the logging settings.
            metadata_only = self._is_metadata_only()
            tracing_enabled = (
                extended_logging
                and (langsmith_tracing_v2_env != "false")
                and not metadata_only
            )

            monitoring_context.tracing_enabled = str(tracing_enabled)
            monitoring_context.use_ai_prompt_scanning = is_feature_enabled(
                FeatureFlag.AI_PROMPT_SCANNING
            )

            # Setup langsmith parent tracing headers if any
            parent_trace = get_langsmith_trace_headers()

            suppress_token = request_data_logging_suppressed.set(metadata_only)
            try:
                with tracing_context(parent=parent_trace, enabled=tracing_enabled):
                    try:
                        # pylint: disable=unexpected-keyword-arg
                        await self._compile_and_run_graph(
                            goal=goal,
                            langsmith_extra={"metadata": tracing_metadata},
                        )
                    except TraceableException:
                        # Intentionally suppressing the exception here after it has been
                        # properly traced in Langsmith via the TraceableException
                        pass
                    finally:
                        self._outbox.close()
            finally:
                try:
                    request_data_logging_suppressed.reset(suppress_token)
                except ValueError:
                    # When the coroutine is closed by garbage collection (GeneratorExit),
                    # this finally block can run in a different Context than the one
                    # that created the token, and reset() raises ValueError.
                    pass

    @abstractmethod
    async def _handle_workflow_failure(
        self, error: BaseException, compiled_graph, graph_config
    ):
        pass

    @abstractmethod
    def _compile(
        self,
        goal: str,
        tools_registry: ToolsRegistry,
        checkpointer: BaseCheckpointSaver,
    ) -> Any:
        pass

    @property
    def last_gitlab_status(self) -> WorkflowStatusEventEnum | None:
        return self._last_gitlab_status

    def successful_execution(self) -> bool:
        """Return if the workflow task execution was successful."""
        if self.last_error:
            return False

        return self._last_gitlab_status in SUCCESSFUL_WORKFLOW_EXECUTION_STATUSES

    async def get_from_outbox(self) -> contract_pb2.Action | OutboxSignal:
        return await self._outbox.get()

    def fail_outbox_action(self, request_id: str, error: Exception):
        self._outbox.fail_action(request_id=request_id, error=error)

    def mark_client_stream_closed(self) -> None:
        self._outbox.mark_client_stream_closed()

    def set_action_response(self, event: contract_pb2.ClientEvent):
        self._outbox.set_action_response(event)

    def _recursion_limit(self):
        return RECURSION_LIMIT

    def _registry_flow_id(self) -> Optional[str]:
        """The Flow Registry id of the config this workflow runs.

        ``None`` unless the workflow runs a config loaded from the registry, so an inline config cannot claim one.
        """
        return None

    def _auto_mode_classifier_reviews(self) -> bool:
        """Whether the auto mode classifier reviews the calls auto mode promotes in this workflow."""
        return False

    def _is_metadata_only(self) -> bool:
        """Whether the session exposes only run metadata: no model or user text in the live stream or audit events."""
        return self._registry_flow_id() in METADATA_ONLY_FLOWS

    def _checkpoint_durability(self) -> Optional[Literal["sync"]]:
        """When LangGraph saves each step's checkpoint; ``None`` keeps its default asynchronous saves.

        ``"sync"`` waits for each save before the next step starts, so a checkpoint GitLab refuses stops the run at the
        next step instead of when the graph exits. Subgraphs inherit the mode.

        No flow may use ``"exit"``, and the return type makes mypy refuse it: LangGraph then saves one checkpoint when
        the run ends, before it hands the saver the tasks' writes, so the save names no mailbox message and the
        message of a turn that finished stays queued (see ``MailboxLedger``).
        """
        return "sync" if self._registry_flow_id() in SYNC_CHECKPOINT_FLOWS else None

    async def _tag_langsmith_hard_limit(self) -> None:
        """Attach a LangSmith tag and metadata to the current trace when the hard recursion limit is hit.

        This is a no-op when LangSmith tracing is disabled or no active run tree exists.
        """
        await tag_current_run(
            "hard_limit_reached",
            {"recursion_limit": self._recursion_limit()},
        )

    def _record_first_response_metric(self):
        """Record the time to first response ready metric."""
        if not self._first_response_metric_recorded:
            duo_workflow_metrics.record_time_to_first_response(
                flow_type=self._workflow_type.value,
            )
            self._first_response_metric_recorded = True

    def _use_first_party_tools(
        self, claimed_first_party_tools: dict[str, FirstPartyVerdict]
    ) -> None:
        """Take the policy's first-party verdicts, if the client can be held to them, and convert the MCP tools."""
        untrusted_reason = self._first_party_untrusted_reason
        self._first_party_tools: dict[str, FirstPartyVerdict] = (
            {} if untrusted_reason else claimed_first_party_tools
        )
        if claimed_first_party_tools and untrusted_reason:
            self.log.info(
                "Ignoring first-party MCP tools from tool_access_policies",
                reason=untrusted_reason,
                client_type=client_type.get(),
                language_server_version=(
                    str(self._language_server_version.version)
                    if self._language_server_version
                    else None
                ),
                first_party_tools=sorted(claimed_first_party_tools),
            )
        self._mcp_tools = convert_mcp_tools_to_configs(
            mcp_tools=self._raw_mcp_tools,
            force_client_injected=_token_issued_by_dws(self._user),
            first_party_tools=self._first_party_tools,
        )
        if self._first_party_tools:
            self.log.info(
                "Recognised first-party MCP tools from tool_access_policies",
                first_party_tools=self._first_party_tools,
                recognised_tool_names=sorted(
                    tool["llm_name"]
                    for tool in self._mcp_tools
                    if tool.get("first_party", False)
                ),
            )

    def _mcp_enabled(self) -> bool:
        """Whether the root namespace allows MCP tools (``duo_workflow_mcp_enabled``).

        When it does not, GitLab MCP server tools are withheld from the session, so callers must not assume they are
        available even if Rails advertises them.
        """
        return bool(self._workflow_config.get("mcp_enabled", False))

    def _permitted_mcp_tools(self) -> list[McpToolConfig]:
        if self._mcp_enabled():
            return self._mcp_tools

        orbit_permitted = strips_client_mcp_trust()
        permitted = [
            tool
            for tool in self._mcp_tools
            if tool.get("first_party", False)
            or (
                orbit_permitted
                and tool.get("trusted", False)
                and _runs_without_external_mcp_setting(tool["llm_name"])
            )
        ]
        withheld = [
            tool["llm_name"] for tool in self._mcp_tools if tool not in permitted
        ]
        if withheld:
            # Without this line the withheld tools leave no trace in the logs.
            self.log.info(
                "MCP tools withheld: duo_workflow_mcp_enabled is off for the root namespace",
                withheld=len(withheld),
                withheld_tools=sorted(withheld),
            )
        return permitted

    def _allow_client_injected_mcp_tools(self) -> bool:
        allowed = bool(
            self._workflow_config.get("allow_client_injected_mcp_tools", False)
        )
        if _token_issued_by_dws(self._user):
            return False
        # An unparsable ceiling claim has lost its ask and deny lists, so treat it like an
        # unknown origin.
        if self._admin_allowed_preapprovals is not None and (
            self._ceiling_claim_unparsable or not _request_origin_known()
        ):
            return False
        return allowed

    def _cap_client_preapprovals(self, tools_registry: ToolsRegistry) -> ToolsRegistry:
        """Chat reads this list by name, so with the ceiling on drop what it does not permit.

        That includes a client tool that borrows an allowed name. Returns the registry unchanged.
        """
        if self._admin_allowed_preapprovals is not None and self._preapproved_tools:
            permitted = tools_registry.pre_approvals_allowed_by_policy(
                self._preapproved_tools
            )
            self._preapproved_tools = [
                name for name in self._preapproved_tools if name in permitted
            ]
        return tools_registry

    def _record_container_urls(self) -> None:
        """Keep the session link and the browser URL that user-facing links are built from.

        Both come from the container's web URL, which is the address the user's browser opened. The service may reach
        GitLab through an internal address instead.
        """
        project_url = self._project.get("web_url", "") if self._project else ""
        if project_url:
            self._session_url = f"{project_url}{SESSION_URL_PATH}{self._workflow_id}"
        namespace_url = self._namespace.get("web_url", "") if self._namespace else ""
        gitlab_web_url.set(project_url or namespace_url)
        gitlab_relative_url_root.set(
            self._workflow_config.get("gitlab_relative_url_root", "")
        )

    def _publish_config_to_context(self) -> None:
        """Set the context variables the checkpointer and nodes read."""
        incremental_checkpoints_enabled.set(
            self._workflow_config.get("incremental_checkpoints_enabled", False)
        )
        web_search_denied_domains.set(
            self._workflow_config.get("web_search_denied_domains", [])
        )

    def _merge_jwt_governance_claims(self) -> bool:
        """Apply the policy claim, and return whether the token carried one."""
        policies = self._claimed_tool_access_policies
        if policies is None:
            return False
        if isinstance(policies, _UnparsableClaim):
            # Fail closed: a present-but-unparsable claim must not leave the
            # client-supplied preapproved_tools in effect. Log it -- a malformed
            # governance claim is security-relevant and operators need visibility.
            self.log.warning(
                "tool_access_policies claim present but unparsable; "
                "failing closed and clearing client preapproved_tools",
                exc_info=policies.error,
            )
            self._preapproved_tools = []
            self._governance_applied = True
            if policies.requests_ceiling:
                self._admin_allowed_preapprovals = set()
                self._ceiling_claim_unparsable = True
            return True

        self._apply_tool_access_policies(policies)
        return True

    def _on_approval_needed(self) -> OnApprovalNeeded:
        """Ask when the session can, else deny only when the signed claim says so, else halt.

        Reads the parsed JWT claim, never the workflow query, which a client can proxy.
        """
        if self._workflow_config.get("allow_agent_to_request_user", False):
            return OnApprovalNeeded.ASK
        claim = self._claimed_tool_access_policies
        if isinstance(claim, ToolAccessPolicies) and claim.approval_mode == "dont_ask":
            return OnApprovalNeeded.DENY
        return OnApprovalNeeded.HALT

    @staticmethod
    def _requested_project_id() -> Optional[int]:
        event_context = current_event_context.get()
        return event_context.project_id if event_context else None

    def _loads_tool_access_policies(self) -> bool:
        return (
            self._claimed_tool_access_policies is None
            and supports_tool_access_policies_field()
        )

    async def _merge_governance_policies(self) -> None:
        """Merge the policy Rails resolved, then the default policy for the classifier when none governs."""
        await self._merge_rails_policies()
        self._apply_default_policy_for_classifier()

    async def _merge_rails_policies(self) -> None:
        """Merge the policy claim, or the policy Rails returned when the token has none."""
        if (
            self._merge_jwt_governance_claims()
            or not supports_tool_access_policies_field()
        ):
            return

        loaded = self._workflow_config.get("tool_access_policies")
        try:
            # A null or partial answer would otherwise apply as "no governance".
            if (
                not isinstance(loaded, dict)
                or not _TOOL_ACCESS_POLICY_KEYS <= loaded.keys()
            ):
                raise ValueError("tool access policies missing from the workflow query")
            policies = ToolAccessPolicies.model_validate(loaded)
        except Exception as error:
            self.log.error(
                "Stopping the session: tool access policies could not be loaded",
                workflow_id=self._workflow_id,
                error_type=type(error).__name__,
            )
            # The stop comes before GitLabWorkflow is entered, so nothing else
            # moves a new session out of `created`. A resumed session keeps its
            # status, since a failed fetch is often temporary.
            if (
                self._workflow_config.get("workflow_status")
                == WorkflowStatusEnum.CREATED
            ):
                await self._drop_session(TOOL_ACCESS_POLICIES_DROP_REASON)
            raise NotifiableException(
                TOOL_ACCESS_POLICIES_UNAVAILABLE_MESSAGE
            ) from error

        self._use_first_party_tools(policies.first_party_tools)
        self._apply_tool_access_policies(policies)

    def _apply_tool_access_policies(self, policies: ToolAccessPolicies) -> None:
        can_ask_user = self._workflow_config.get("allow_agent_to_request_user", False)
        ask = set(policies.ask)
        deny = set(policies.deny) if can_ask_user else set(policies.deny) | ask
        self._ask_tools = list(ask) if can_ask_user else []
        # The JWT allow-list is the ceiling: client-supplied preapproved_tools
        # cannot widen it, else a custom container bypasses Ask/Deny governance.
        # `ask` counts as active so an "ask everything" policy (empty allow and
        # deny) still enforces the ceiling.
        # A ceiling claim is active even when empty: Rails resolved the policy and it
        # allowed nothing.
        governance_active = (
            policies.ceiling
            or bool(policies.allow)
            or bool(deny)
            or bool(self._ask_tools)
        )
        self._governance_applied = governance_active
        if governance_active:
            # deny > ask > allow, matching Rails' resolution order, so a tool
            # named in both allow and ask still reaches the user.
            # Sorted so the order is stable across processes. A reorder makes the
            # checkpointer treat the list as a full replacement (compaction).
            self._preapproved_tools = sorted(set(policies.allow) - ask)
            self._governance_allowed_tools = list(self._preapproved_tools)
        # An ungoverned claim leaves the client's own list in force, and the CLI pre-approves
        # its first-party server there. Chat skips approval for any name on it, so an `ask`
        # verdict would never reach the user.
        first_party_ask = {
            name
            for name, verdict in self._first_party_tools.items()
            if verdict == "ask"
        }
        if first_party_ask and self._preapproved_tools:
            self._preapproved_tools = [
                name for name in self._preapproved_tools if name not in first_party_ask
            ]
        # Uses the raw ask list: `_ask_tools` is emptied for sessions that cannot ask,
        # and an ask rule must still keep a tool out of pre-approval there.
        if policies.ceiling:
            # Rails keeps first-party tools out of every privilege group, so a rule on one
            # cannot have demoted a read-only group and must not cost those tools their exemption.
            # That holds whatever the client, so this reads the signed map, not the gated one:
            # it only keeps an exemption Rails' groups allow and marks no client tool first-party.
            ruled = (set(policies.ask) | set(policies.deny)) - set(
                policies.first_party_tools
            )
            # An empty allow means Rails' read-only groups did not resolve to allow.
            self._admin_allowed_preapprovals = (
                set(policies.allow) - set(policies.ask)
            ) | ceiling_exempt_tool_names(ruled, keep_read_only=bool(policies.allow))
        # The registry folds a first-party ask nobody can answer into deny. List it here too,
        # so the prompt names it as unavailable. Kept out of `deny` above: a first-party map
        # alone must not make the claim count as governance.
        if not can_ask_user:
            deny = deny | first_party_ask
        if deny:
            # Sorted for the same stable-order reason as _preapproved_tools above.
            self._denied_tools = sorted(set(self._denied_tools) | deny)
        self._apply_auto_mode_promotion(policies, governance_active, can_ask_user)

    def _apply_auto_mode_promotion(
        self,
        policies: ToolAccessPolicies,
        governance_active: bool,
        can_ask_user: bool,
    ) -> None:
        """Pre-approve the claim's `promote` list for this turn when the user engaged auto mode.

        Rails decides which tools may be promoted; only the client knows whether this turn is in auto mode. A session
        that cannot prompt keeps halting on those tools instead.
        """
        requested = set(policies.promote) - set(policies.ask) - set(policies.deny)
        if not requested:
            return
        if governance_active:
            self._promotable_tools = sorted(requested)
        engaged = self._auto_mode_engaged()
        if not (governance_active and can_ask_user and engaged):
            self.log.debug(
                "Not promoting default-ask tools for this turn",
                governance_active=governance_active,
                can_ask_user=can_ask_user,
                auto_mode_engaged=engaged,
            )
            return
        self._promoted_tools = sorted(requested)
        self.log.info(
            "Promoting default-ask tools for this auto mode turn",
            promoted_count=len(self._promoted_tools),
        )
        self.log.debug("Promoted default-ask tools", tool_names=self._promoted_tools)

    def _apply_default_policy_for_classifier(self) -> None:
        """Apply Rails' no-rules policy to an ungoverned auto mode turn, so the classifier reviews it.

        In auto mode the client pre-approves every privilege group, so without a policy no call would reach the
        classifier. This policy keeps the read-only tools and start_flows pre-approved and promotes the rest of the
        client's pre-approvals. A policy Rails resolved, or a claim that failed closed, is left as it is.
        """
        can_ask_user = self._workflow_config.get("allow_agent_to_request_user", False)
        if self._governance_applied or not (
            can_ask_user
            and self._auto_mode_classifier_reviews()
            and self._auto_mode_engaged()
        ):
            return

        allow = ceiling_exempt_tool_names(())
        pre_approved = pre_approved_tool_names(
            self._workflow_config.get("pre_approved_agent_privileges_names", []),
            self._permitted_mcp_tools(),
        ) | set(self._preapproved_tools or ())
        self.log.info(
            "No tool governance: applying the default policy for the classifier"
        )
        self._apply_tool_access_policies(
            ToolAccessPolicies(
                allow=sorted(allow), ceiling=True, promote=sorted(pre_approved - allow)
            )
        )

    def _auto_mode_engaged(self) -> bool:
        """Whether this turn runs in auto mode.

        Falls back to the deprecated `auto_mode` capability for a client or Workhorse
        that predates `agent_mode`.
        """
        capability = is_client_capable(AUTO_MODE_CAPABILITY)
        mode = agent_mode.get()
        if mode not in _KNOWN_AGENT_MODES:
            return capability
        engaged = mode == contract_pb2.AGENT_MODE_AUTO
        # A missing capability is the expected shape once clients stop sending it. Only a
        # capability that claims auto against another mode is a real conflict.
        if capability and not engaged:
            self.log.info(
                "agent_mode and the auto_mode capability disagree, using agent_mode",
                agent_mode=contract_pb2.AgentMode.Name(mode),
                auto_mode_capability=capability,
            )
        return engaged

    def _extract_trace_output(self, state: dict | None) -> str | None:
        """Extract the final response content from ui_chat_log for LangSmith tracing.

        Args:
            state: The final state dictionary from the graph execution

        Returns:
            The content of the last ui_chat_log entry, or None if not available
        """
        if not state:
            return None

        ui_chat_log = state.get("ui_chat_log", [])
        if not ui_chat_log:
            return None

        return ui_chat_log[-1].get("content")

    async def _init_audit_events(self, goal: str) -> Optional[AuditEventCollector]:
        if not self._audit_event_enabled:
            return None

        audit_client = AuditEventClient(
            http_client=self._http_client,
            workflow_id=self._workflow_id,
            max_retries=self._audit_event_max_retries,
        )
        audit_collector = AuditEventCollector(
            client=audit_client,
            workflow_id=self._workflow_id,
            buffer_size=self._audit_event_buffer_size,
            flush_interval_seconds=self._audit_event_flush_interval,
            metadata_only=self._is_metadata_only(),
        )
        await audit_collector.start()
        audit_collector_context.set(audit_collector)
        # Model routing can replace the default model after this point. The per-call LLM events carry the model that
        # answered.
        model_name, model_identifier = resolved_session_model()
        audit_collector.capture(
            SessionStartedEvent(
                workflow_id=self._workflow_id,
                workflow_type=self._workflow_type.value,
                goal=goal,
                model_name=model_name,
                model_identifier=model_identifier,
            )
        )
        return audit_collector

    async def _handle_non_values_stream_event(
        self, event_type: str, state: Any
    ) -> None:
        if event_type == "updates":
            for step in state:
                self.log.info(f"step: {step}")
        else:
            assert self.checkpoint_notifier is not None
            await self.checkpoint_notifier.send_event(
                type=event_type, state=state, stream=self._stream
            )

    async def _build_run_config(
        self, goal: str, node_event_log: NodeEventLog
    ) -> tuple[Optional[AuditEventCollector], RunnableConfig]:
        """Open the audit session and assemble the LangGraph run config.

        Called only after the token-rejection check, so a rejected run opens no audit session.

        Args:
            goal: The run goal, recorded on the audit session's start event.
            node_event_log: The node-lifecycle log the returned callback drains into checkpoints.

        Returns:
            The audit collector (``None`` when audit events are disabled) and the run config.
        """
        audit_collector = await self._init_audit_events(goal)
        callbacks: list[BaseCallbackHandler] = [
            *(
                [
                    AuditEventCallbackHandler(
                        collector=audit_collector, workflow_id=self._workflow_id
                    )
                ]
                if audit_collector
                else []
            ),
            NodeLifecycleCallbackHandler(node_event_log),
        ]
        graph_config: RunnableConfig = {
            "recursion_limit": self._recursion_limit(),
            "configurable": {"thread_id": self._workflow_id},
            "callbacks": callbacks,
        }
        return audit_collector, graph_config

    @traceable
    async def _compile_and_run_graph(self, goal: str) -> str | None:
        # Append-only log of node-lifecycle events for live flow visualization.
        # Fed by the node-lifecycle callback handler and drained by the checkpoint
        # notifier when composing checkpoints.
        node_event_log = NodeEventLog()
        # The notifier is the only channel back to a client that has no workflow
        # yet, so it must exist before the token-rejection check can raise.
        self.checkpoint_notifier = UserInterface(
            outbox=self._outbox,
            goal=goal,
            node_event_log=node_event_log,
            metadata_only=self._is_metadata_only(),
        )

        last_state = compiled_graph = None
        audit_collector: Optional[AuditEventCollector] = None
        graph_config: RunnableConfig = {}

        try:
            # A rejected token drops the run before any audit session opens, so it
            # records no SessionStartedEvent for a goal it never executes.
            await self._fail_if_token_rejected()

            audit_collector, graph_config = await self._build_run_config(
                goal, node_event_log
            )

            resume_checkpoint_ts = self._resolve_resume_checkpoint_ts()
            if resume_checkpoint_ts:
                # Resume at the requested checkpoint instead of the latest one.
                # The client picks an earlier checkpoint to retry a turn, or the tip
                # of an existing branch to continue that branch.
                graph_config["configurable"]["checkpoint_id"] = resume_checkpoint_ts
                self.log.info(
                    "Resuming at client-requested checkpoint instead of the latest",
                    workflow_id=self._workflow_id,
                    resume_checkpoint_ts=resume_checkpoint_ts,
                )

            (
                self._project,
                self._namespace,
                self._workflow_config,
            ) = await fetch_workflow_and_container_data(
                client=self._http_client,
                workflow_id=self._workflow_id,
                tool_access_policies_project_id=self._requested_project_id(),
                with_tool_access_policies=self._loads_tool_access_policies(),
            )

            # A client with a DWS-issued token runs the GitLab API request itself, so it could forge the owner.
            set_session_owner_username(
                None
                if _token_issued_by_dws(self._user)
                else self._workflow_config.get("session_owner_username")
            )

            await self._merge_governance_policies()

            self._publish_config_to_context()

            # Update monitoring context with prompt injection protection level
            monitoring_context = current_monitoring_context.get()
            monitoring_context.prompt_injection_protection_level = (
                self._workflow_config.get(
                    "prompt_injection_protection_level",
                    PromptInjectionProtectionLevel.LOG_ONLY,
                )
            )

            self._record_container_urls()

            if self._namespace and self._support_namespace_level_workflow() is False:
                raise NamespaceLevelWorkflowNotSupportedException()

            tools_registry = self._cap_client_preapprovals(
                await ToolsRegistry.configure(
                    outbox=self._outbox,
                    workflow_config=self._workflow_config,
                    gl_http_client=self._http_client,
                    project=self._project,
                    workflow_id=self._workflow_id,
                    mcp_tools=self._permitted_mcp_tools(),
                    language_server_version=self._language_server_version,
                    denied_tools=self._denied_tools,
                    ask_tools=self._ask_tools,
                    allow_client_injected_mcp_tools=self._allow_client_injected_mcp_tools(),
                    allowed_tools=self._governance_allowed_tools,
                    admin_allowed_preapprovals=self._admin_allowed_preapprovals,
                    promoted_tools=self._promoted_tools,
                    promotable_tools=self._promotable_tools,
                    registry_flow_id=self._registry_flow_id(),
                    first_party_tools=self._first_party_tools,
                    on_approval_needed=self._on_approval_needed(),
                    flow_inputs=_flow_inputs(self._additional_context),
                )
            )

            def on_gitlab_status_update(status: WorkflowStatusEventEnum):
                self._last_gitlab_status = status

            async with GitLabWorkflow(
                self._http_client,
                self._workflow_id,
                self._workflow_type,
                self._workflow_config,
                gitlab_status_update_callback=on_gitlab_status_update,
                on_session_stopped=self._cancel_as_a_stop_request(
                    asyncio.current_task()
                ),
            ) as checkpointer:
                self._checkpointer_entered = True
                status_event = getattr(checkpointer, "initial_status_event", None)
                checkpoint_tuple = (
                    self._workflow_config.get("latest_checkpoint", None)
                    or self._workflow_config["first_checkpoint"]
                )
                if not status_event:
                    status_event = (
                        "" if checkpoint_tuple else WorkflowStatusEventEnum.START
                    )

                # A missing pinned checkpoint makes LangGraph silently discard the thread.
                # This duplicates its fetch, but it is best to keep the error logic here.
                resume_tuple = (
                    await checkpointer.aget_tuple(graph_config)
                    if resume_checkpoint_ts
                    else None
                )
                if resume_checkpoint_ts and resume_tuple is None:
                    self.log.warning(
                        "Requested resume checkpoint was not found",
                        workflow_id=self._workflow_id,
                        resume_checkpoint_ts=resume_checkpoint_ts,
                    )
                    raise InvalidRequestException(
                        f"Checkpoint {resume_checkpoint_ts} was not found in this session."
                    )

                if status_event == WorkflowStatusEventEnum.STOP_RECOVERY:
                    # Resolve the DWS-internal STOP_RECOVERY signal into a concrete
                    # event *before* get_graph_input runs, so get_graph_input never
                    # sees STOP_RECOVERY. Dispatch is polymorphic: Flow overrides
                    # _resolve_stop_recovery with the real boundary walk; legacy
                    # subclasses keep the trivial (None, RETRY) default.
                    # Note: only GitLabWorkflow ever reports STOP_RECOVERY (offline
                    # mode yields a MemorySaver with no initial_status_event).
                    if resume_checkpoint_ts:
                        # A client-requested checkpoint supersedes stop recovery entirely.
                        status_event = WorkflowStatusEventEnum.RESUME
                    else:
                        boundary, status_event = await self._resolve_stop_recovery(
                            checkpointer
                        )
                        if boundary is not None:
                            # Pin LangGraph to the boundary checkpoint so it resumes
                            # there, discarding all work done after the boundary.
                            graph_config["configurable"]["checkpoint_id"] = (
                                boundary.config["configurable"]["checkpoint_id"]
                            )

                # Retrying the session's first turn pins the pre-run input checkpoint,
                # which holds the run's input as a still-unapplied `__start__` write
                # rather than as state. Forking it with a `Command` update leaves that
                # write pending, so the replayed `__start__` task and the resumed node
                # both write `status` in the same step and LangGraph raises
                # InvalidUpdateError. Starting fresh applies the input exactly once, and
                # is what retrying the first turn means anyway. `checkpoint_id` stays
                # pinned, so the run still forks a branch instead of appending.
                if resume_tuple is not None and self._is_pre_run_input_checkpoint(
                    resume_tuple
                ):
                    self.log.info(
                        "Resume checkpoint holds only the pending graph input; starting fresh",
                        workflow_id=self._workflow_id,
                        resume_checkpoint_ts=resume_checkpoint_ts,
                    )
                    status_event = WorkflowStatusEventEnum.START
                # A plain retry resumes from the latest checkpoint. When the session's
                # first run ended before its first step was saved, that is the first
                # input checkpoint, and resuming it with no input streams its empty
                # state, so the first `values` event has no `status`. Start fresh here too.
                elif (
                    status_event == WorkflowStatusEventEnum.RETRY
                    and not resume_checkpoint_ts
                    and await self._latest_checkpoint_is_first_runs_input(
                        checkpointer, graph_config
                    )
                ):
                    self.log.info(
                        "Latest checkpoint holds only the pending graph input; starting fresh",
                        workflow_id=self._workflow_id,
                    )
                    status_event = WorkflowStatusEventEnum.START

                await self._route_default_model(goal, status_event)
                await self._prepare_compile()

                # Compile is CPU-bound process hence we're using a thread to avoid interrupting the gRPC server.
                # See https://gitlab.com/gitlab-org/modelops/applied-ml/code-suggestions/ai-assist/-/issues/1468
                # for more info.
                compiled_graph = await asyncio.to_thread(
                    self._compile, goal, tools_registry, checkpointer
                )
                invocation = await self._admitted_invocation(
                    checkpointer,
                    compiled_graph=compiled_graph,
                    # A flow derives its limit from the graph, so it is known only after compile.
                    graph_config={
                        **graph_config,
                        "recursion_limit": self._recursion_limit(),
                    },
                    goal=goal,
                    status_event=status_event,
                    checkpoint_tuple=checkpoint_tuple,
                )
                # The failure handlers write through the config the graph ran with.
                graph_config = invocation.graph_config

                last_state = await self._stream_graph(
                    compiled_graph, invocation, graph_config
                )

                # No further graph event can supersede a deferred checkpoint.
                await self.checkpoint_notifier.flush_deferred_checkpoint()

                return self._extract_trace_output(last_state)
        except BaseException as e:
            # Detect the hard recursion limit on the *original* exception, here,
            # before dispatching to _handle_compile_and_run_exception: every real
            # workflow subclass overrides that method to translate
            # GraphRecursionError into a user-facing NotifiableAgentException
            # before calling super(), so by the time it would reach this class's
            # own isinstance check the type information is already gone.
            if isinstance(e, GraphRecursionError):
                await self._handle_graph_recursion_limit(e)
            await self._handle_compile_and_run_exception(
                e, compiled_graph, graph_config
            )
        finally:
            self.is_done = True
            if audit_collector:
                await audit_collector.close()

    async def _stream_graph(
        self,
        compiled_graph: Any,
        invocation: GraphInvocation,
        graph_config: RunnableConfig,
    ) -> Any:
        """Stream the compiled graph to the client and return its last `values` state.

        `graph_ended` is set however the stream ends, so only teardown remains afterwards.
        """
        last_state = None
        try:
            async for type, state in compiled_graph.astream(
                input=invocation.graph_input,
                config=graph_config,
                stream_mode=["values", "messages", "updates"],
                durability=self._checkpoint_durability(),
                **invocation.context_kwargs,
            ):
                if type == "values":
                    self._record_first_response_metric()
                    last_state = state
                    assert self.checkpoint_notifier is not None
                    await self.checkpoint_notifier.send_event(
                        type=type,
                        state=state,
                        stream=self._stream,
                        allow_defer=True,
                    )
                else:
                    await self._handle_non_values_stream_event(type, state)
        finally:
            self.graph_ended = True
        return last_state

    async def _handle_graph_recursion_limit(self, e: GraphRecursionError) -> None:
        """Log and tag the hard recursion limit being hit."""
        self.log.error(
            "Workflow hit hard recursion limit; session terminated",
            recursion_limit=self._recursion_limit(),
        )
        await self._tag_langsmith_hard_limit()

    def _cancel_as_a_stop_request(
        self, cancellable: Optional[asyncio.Task[Any]]
    ) -> Callable[[], None]:
        """What the run does when the saver reports that the session was stopped: it ends as a stop request ends it.

        ``cancellable`` is the task running this coroutine, not the ``workflow_task`` ``server.py`` cancels:
        ``@traceable`` runs the body in a LangSmith child task. Cancelling it raises into this run either way.
        """

        def on_session_stopped() -> None:
            self._stopped_by_gitlab = True
            if cancellable is not None:
                cancellable.cancel(AIO_CANCEL_STOP_WORKFLOW_REQUEST)

        return on_session_stopped

    async def _handle_compile_and_run_exception(
        self,
        e: BaseException,
        compiled_graph,
        graph_config: RunnableConfig,
    ) -> NoReturn:
        is_notifiable = isinstance(e, NotifiableException)
        is_notifiable_agent = isinstance(e, NotifiableAgentException)
        # GitLab stopped the session, so a cancel that came after it doesn't change how the run ends. Under "sync"
        # durability the run gets the refusal itself instead of the cancel.
        stopped_by_gitlab = self._stopped_by_gitlab and isinstance(
            e, (asyncio.CancelledError, CheckpointRefusedError)
        )
        is_cancel = (
            stopped_by_gitlab or cancel_message(e) == AIO_CANCEL_STOP_WORKFLOW_REQUEST
        )
        is_infra_cancel = (
            not stopped_by_gitlab
            and cancel_message(e) == AIO_CANCEL_INFRA_STOP_WORKFLOW_REQUEST
        )
        is_token_expired = cancel_message(e) == AIO_CANCEL_BOUNDARY_TOKEN_EXPIRED
        is_invalid_request = isinstance(e, InvalidRequestException)
        is_already_finished = isinstance(e, WorkflowAlreadyFinishedException)
        is_already_stopped = isinstance(e, SessionAlreadyStopped)

        # A notifiable error raised with `from` stands for its cause. One raised without a
        # cause, such as ToolApprovalUnavailableError, is the error itself: the server maps
        # the RPC status from last_error, and a run that failed without one ends as UNKNOWN.
        self.last_error = (
            (e.__cause__ or e) if (is_notifiable or is_notifiable_agent) else e
        )
        if stopped_by_gitlab:
            # The server answers from this, so a later infrastructure stop must not make it a resumable end.
            self.last_error = asyncio.CancelledError(AIO_CANCEL_STOP_WORKFLOW_REQUEST)

        # The run is ending, so any deferred checkpoint must be sent now.
        if self.checkpoint_notifier:
            await self.checkpoint_notifier.flush_deferred_checkpoint()

        # InvalidRequestException: the input itself was invalid (e.g. an empty goal
        # on resume).  We must NOT transition the workflow to FAILED — the Rails state
        # must remain unchanged so the user can correct their input and retry.  We also
        # must NOT send an error UI event to the client (that would corrupt the chat
        # log).  The gRPC status is set to INVALID_ARGUMENT by the server layer so the
        # caller gets a clear signal that the input was wrong.  Skip all side-effects
        # and terminate.
        if is_invalid_request:
            raise TraceableException(e)

        # The session was already `finished` in Rails, so the graph never ran and no
        # status event was sent.  Same reasoning as InvalidRequestException: leave the
        # Rails state alone (a `drop` would move a completed session to `failed`) and
        # write no error entry into the ui_chat_log.  The server layer maps this to an
        # OK gRPC status from `last_error`, assigned above.
        if is_already_finished:
            self.log.info(
                "Session already finished; nothing to execute",
                workflow_id=self._workflow_id,
            )
            raise TraceableException(e)

        # Rails stopped the session, e.g. a newer session superseded it, and rejected
        # this run's status event. Same reasoning as above: the session ended the way
        # Rails wants, so leave it `stopped` and write no error entry into the
        # ui_chat_log. The server layer maps this to an OK gRPC status.
        if is_already_stopped:
            self.log.info(
                "Session already stopped; ending the run",
                workflow_id=self._workflow_id,
            )
            raise TraceableException(e)

        # Infrastructure-initiated cancellation (e.g. Workhorse pod rotation, WebSocket
        # ping failure). Unlike a user stop, the session is NOT finished: Rails keeps it
        # `running` (see GitLabWorkflow.__aexit__) and the client reconnects on the
        # WebSocket 1001 to replay from the last checkpoint. So skip every terminal
        # side-effect:
        #   - no _handle_workflow_failure, which would persist a spurious "something
        #     went wrong" entry into the ui_chat_log of a session that is about to
        #     resume;
        #   - no status notification, because both CANCELLED (-> STOPPED) and ERROR
        #     (-> FAILED) look terminal to the client and can suppress its automatic
        #     reconnect.
        # The gRPC status (UNAVAILABLE for a Workhorse drain, so its stop-handshake ack
        # is preserved) is set by the server layer from `last_error`, which is assigned
        # above. See gitlab-org/modelops/applied-ml/code-suggestions/ai-assist#2641.
        # GitLabWorkflow.__aexit__ drops a session whose token expires inside it. Before that, and while its
        # __aenter__ runs (which gets no __aexit__), nothing else drops the session, so the handler does.
        if is_token_expired and not self._checkpointer_entered:
            await self._drop_session(BOUNDARY_TOKEN_EXPIRED_DROP_REASON)

        if is_infra_cancel:
            self.log.info(
                "Infrastructure-initiated cancellation; skipping failure handling and "
                "status notification so the session can resume on reconnect.",
                workflow_id=self._workflow_id,
            )
            raise TraceableException(e)

        # NotifiableException is chat-specific and carries its own UI semantics; the
        # send_event below surfaces str(e) directly so subclass _handle_workflow_failure
        # is skipped to avoid duplicating UI side-effects. NotifiableAgentException, on
        # the other hand, is delegated to _handle_workflow_failure so the subclass can
        # log internal_detail server-side and persist the safe ui_message to the UI
        # chat log via aupdate_state.
        # This needs to come before the send_event so we don't mess up the ui_chat_log.
        # An expired token is the boundary doing its job, so it writes no failure to the chat log. GitLabWorkflow's
        # __aexit__ logs it at info and audits the session as stopped.
        if not is_notifiable and not is_cancel and not is_token_expired:
            await self._handle_workflow_failure(e, compiled_graph, graph_config)

        if is_cancel:
            # when workflow is cancelled with AIO_CANCEL_STOP_WORKFLOW_REQUEST, a new checkpoint is not created and
            # internal workflow state is not updated, thus the clients don't receive a newCheckpoint notification
            # here we send a notification with stopped status for clients to react accordingly
            status = WorkflowStatusEnum.CANCELLED
            ui_chat_log: list[UiChatLog] = []
        else:
            status = WorkflowStatusEnum.ERROR
            # Only surface the explicit ui_message from NotifiableAgentException or the
            # str() of a NotifiableException; all other exceptions fall back to the generic
            # message to avoid leaking internal details (stack traces, tokens, infra hints)
            # to end users.
            # Only text the service writes itself is marked as a notice, which metadata-only
            # sessions still show; any branch that does not opt in keeps the plain prefix.
            message_id_prefix = "error-"
            if is_token_expired:
                content = BOUNDARY_TOKEN_EXPIRED_MESSAGE
                message_id_prefix = ERROR_NOTICE_ID_PREFIX
            elif boundary_refusal := find_model_boundary_refusal(e):
                content = boundary_refusal.message
                message_id_prefix = ERROR_NOTICE_ID_PREFIX
            elif isinstance(e, NotifiableAgentException):
                content = e.ui_message
                message_id_prefix = ERROR_NOTICE_ID_PREFIX
            elif isinstance(e, NotifiableException):
                content = str(e)
            else:
                content = GENERIC_WORKFLOW_ERROR_MESSAGE
                message_id_prefix = ERROR_NOTICE_ID_PREFIX
            ui_chat_log = [
                UiChatLog(
                    message_type=MessageTypeEnum.AGENT,
                    message_sub_type=None,
                    content=content,
                    timestamp=datetime.now(timezone.utc).isoformat(),
                    status=ToolStatus.FAILURE,
                    correlation_id=None,
                    tool_info=None,
                    additional_context=None,
                    message_id=f"{message_id_prefix}{uuid4()!s}",
                )
            ]

        if self.checkpoint_notifier:
            await self.checkpoint_notifier.send_event(
                type="values",
                state={"status": status, "ui_chat_log": ui_chat_log},
                stream=self._stream,
            )
        else:
            self.log.warning(
                "checkpoint_notifier is None; error status event not sent to client",
                workflow_id=self._workflow_id,
            )

        raise TraceableException(e)

    def _resolve_resume_checkpoint_ts(self) -> Optional[str]:
        """Resolve the checkpoint this run resumes at, or None to continue from the latest.

        Raise error when not implemented. The resume_checkpoint_ts (retry functionality) cannot be implemented in flows
        as they pass Command(resume=) as the graph input, which makes LangGraph skip time travel entirely. Blocked by
        https://gitlab.com/gitlab-org/modelops/applied-ml/code-suggestions/ai-assist/-/work_items/2678
        """
        if self._resume_checkpoint_ts:
            self.log.warning(
                "Requested resume checkpoint is not supported by this workflow type",
                workflow_id=self._workflow_id,
                workflow_class=self.__class__.__name__,
                resume_checkpoint_ts=self._resume_checkpoint_ts,
            )
            raise InvalidRequestException(
                f"{self.__class__.__name__} does not support resuming at a checkpoint."
            )

        return None

    @staticmethod
    def _is_pre_run_input_checkpoint(checkpoint_tuple: CheckpointTuple) -> bool:
        """Whether the checkpoint is LangGraph's step -1 input checkpoint.

        LangGraph writes it before any node runs, so it carries no channel state: only the run's input, queued as a
        pending `__start__` write.
        """
        metadata = checkpoint_tuple.metadata or {}
        return metadata.get("source") == CheckpointSourceEnum.INPUT

    async def _latest_checkpoint_is_first_runs_input(
        self, checkpointer: BaseCheckpointSaver, graph_config: RunnableConfig
    ) -> bool:
        """Whether an unpinned run would resume from the session's first input checkpoint, which holds no state yet.

        A later run's input checkpoint carries the state its run started from, and a workflow that classifies its own
        entry resumes it as it sees fit, so only one without any state is restarted.
        """
        latest_tuple = await checkpointer.aget_tuple(graph_config)
        return (
            latest_tuple is not None
            and self._is_pre_run_input_checkpoint(latest_tuple)
            and "status" not in latest_tuple.checkpoint.get("channel_values", {})
        )

    async def _resolve_stop_recovery(
        self,
        checkpointer: BaseCheckpointSaver,  # pylint: disable=unused-argument
    ) -> tuple[Optional[CheckpointTuple], WorkflowStatusEventEnum]:
        """Resolve a STOP_RECOVERY signal into a concrete status event.

        Base implementation: legacy (non-Flow) workflow types don't support the checkpoint-boundary walk this
        requires, so a stop-recovery is treated exactly as it was before this fix existed — as a plain RETRY, resuming
        from the latest checkpoint with no input. Only ``Flow`` overrides this to perform the real boundary walk and
        resolve to RESUME/START.
        """
        return None, WorkflowStatusEventEnum.RETRY

    async def _prepare_compile(self) -> None:
        """Fetch what the graph needs before it is built.

        ``_compile`` runs in a thread and is synchronous, so a subclass that needs GitLab data for the build fetches it
        here. The default fetches nothing.

        Runs on every turn, not only START, unlike model routing: the graph is rebuilt per turn, and what it is built
        from can change between turns.
        """

    async def _route_default_model(self, goal: str, status_event: str) -> None:
        # Route once, before the flow is built, so every turn uses the same model.
        if status_event != WorkflowStatusEventEnum.START:
            return
        decision = await route_default_model(
            goal,
            self._http_client,
            self._project,
            self._additional_context,
            self._user,
            self._prompt_registry,
        )
        if decision:
            # Routing can replace the default model, so record the model that runs.
            current_monitoring_context.get().set_model_identifier(
                current_model_metadata_context.get()
            )
            if decision.outcome == RoutingOutcome.ROUTED:
                self.routing_replaced_default = True
                # The model boundary note names the default that routing replaced, so it would name a model that
                # doesn't answer.
                model_boundary_note_ctx.set(None)
            track_routing_decision(
                decision,
                self._workflow_id,
                self._internal_event_client,
                source_type=self._workflow_config.get("source_type"),
            )

    async def _admitted_invocation(
        self, checkpointer: BaseCheckpointSaver, **resolve_kwargs: Any
    ) -> GraphInvocation:
        """Resolve how the graph is invoked, then admit the run, so Rails hears the entry's status event only now.

        An entry the flow refuses raises while it is resolved, so it is never admitted and Rails is left as it was. The
        offline saver has nothing to send. Without ``dap_send_entry_status_on_admission`` the checkpointer admitted the
        run on entry, and this sends nothing.
        """
        invocation = await self._resolve_graph_invocation(**resolve_kwargs)
        if admit := getattr(checkpointer, "admit", None):
            await admit()
        return invocation

    async def _resolve_graph_invocation(
        self,
        *,
        compiled_graph: Any,
        graph_config: RunnableConfig,
        goal: str,
        status_event: str,
        checkpoint_tuple: Any,
    ) -> GraphInvocation:
        """Resolve what this run streams from, once the graph is compiled.

        The default streams ``get_graph_input`` with ``graph_config`` unchanged and no runtime context. Override this to
        decide with the compiled graph in hand, for example to read the checkpoint tip through ``aget_state``, to point
        the run at another checkpoint, or to hand the nodes a runtime context such as the run's inbox. An override hands
        the entries it does not handle to ``super()``, and derives any config it returns from ``graph_config`` so the
        callbacks and the recursion limit carry over. The failure handlers receive the returned config.
        """
        graph_input = await self.get_graph_input(goal, status_event, checkpoint_tuple)
        return GraphInvocation(graph_input=graph_input, graph_config=graph_config)

    async def get_graph_input(
        self, goal: str, status_event: str, checkpoint_tuple: Any
    ) -> Any:
        match status_event:
            case WorkflowStatusEventEnum.START:
                return self.get_workflow_state(goal)
            case WorkflowStatusEventEnum.RESUME:
                event = await get_event(self._http_client, self._workflow_id)
                if not event:
                    return None
                return Command(resume=event)
            case WorkflowStatusEventEnum.RETRY:
                if checkpoint_tuple is None:
                    return self.get_workflow_state(
                        goal
                    )  # no saved checkpoints from last run
                return None  # retry from last checkpoint
            case _:
                return None

    @abstractmethod
    def get_workflow_state(self, goal: str) -> DuoWorkflowStateType:
        pass

    async def cleanup(self, workflow_id: str):
        try:
            self.is_done = True

            self._outbox.check_empty()

            self.log.info("Workflow cleanup completed.")
        except BaseException as cleanup_err:
            log_exception(
                cleanup_err,
                extra={
                    "workflow_id": workflow_id,
                    "context": "Workflow cleanup failed",
                },
            )
            raise

    async def _fail_if_token_rejected(self) -> None:
        """Fail the run before any work when the server recorded a token rejection.

        Counts the rejection and records the reject event, then drops the Rails session with the rejection's reason
        and raises for the client. The count and event come first so a client disconnect during the drop cannot skip
        them. The drop goes straight to Rails instead of through ``GitLabWorkflow``, which has not been entered, so the
        session never passes through ``running``. It runs before any audit session is opened, so a rejected run records
        no audit session events. A failed or timed-out drop is logged and does not mask the rejection.

        Returns:
            None when no rejection is recorded, so the run proceeds.

        Raises:
            NotifiableException: When a rejection is recorded, with it as the cause so the server maps the run to
                ``PERMISSION_DENIED`` while the client shows the safe message.
        """
        error = self.token_rejection
        if error is None:
            return None

        # Count the rejection before the drop below: that await is cancelled if the
        # client disconnects, and CancelledError is a BaseException the drop's
        # `except Exception` does not catch, so a later count would be skipped.
        duo_workflow_metrics.count_agent_platform_session_reject(
            flow_type=self._workflow_type.value
        )
        self._track_internal_event(
            event_name=EventEnum.WORKFLOW_REJECT,
            additional_properties=InternalEventAdditionalProperties(
                label=EventLabelEnum.WORKFLOW_REJECT_LABEL.value,
                property=(
                    error.refusal.rule
                    if isinstance(error, ModelBoundaryRejectedError)
                    else repr(error)
                ),
                value=self._workflow_id,
                error_type=type(error).__name__,
            ),
            category=self._workflow_type,
        )

        await self._drop_session(error.drop_reason)

        # A client-disconnect cancel raises CancelledError (a BaseException) from the
        # drop above; the drop does not catch it, so it skips this raise by design.
        # The client is gone so the terminal status is moot, the reject count+event
        # above already recorded the rejection, and catching the cancel would suppress
        # cooperative cancellation.
        raise NotifiableException(error.user_message) from error

    async def _drop_session(self, drop_reason: str) -> None:
        """Drop the Rails session straight away, for a run that stops before ``GitLabWorkflow`` is entered.

        A failed or timed-out drop is logged and does not mask the caller's error.
        """
        # The timeout bounds the drop against an executor (CI) client that never
        # answers its action stream; a Workhorse session runs the HTTP action
        # itself, so the drop there does not depend on the client.
        try:
            await asyncio.wait_for(
                GitLabStatusUpdater(self._http_client).update_workflow_status(
                    self._workflow_id,
                    WorkflowStatusEventEnum.DROP,
                    drop_reason=drop_reason,
                ),
                timeout=SESSION_DROP_TIMEOUT_S,
            )
        except Exception as status_error:
            log_exception(
                status_error,
                extra={"workflow_id": self._workflow_id, "source": __name__},
            )

    def _track_internal_event(
        self,
        event_name: EventEnum,
        additional_properties: InternalEventAdditionalProperties,
        category: GLReportingEventContext,
    ):
        self.log.info("Tracking Internal event %s", event_name.value)
        self._internal_event_client.track_event(
            event_name=event_name.value,
            additional_properties=additional_properties,
            category=category.value if category else self.__class__.__name__,
        )

    def _support_namespace_level_workflow(self) -> bool:
        """Indicate if a workflow class supports namespace-level workflows.

        To support namespace-level workflows, make sure that the subclass of AbstractWorkflow
        handle both self._project and self._namespace fields properly, then override this method to return `True`.
        By default, namespace support is disabled in workflow classes.
        """
        return False


TypeWorkflow = type[AbstractWorkflow]


class TraceableException(Exception):
    def __init__(self, original_exception: BaseException):
        self.original_exception = original_exception
        super().__init__(str(original_exception))

    def __repr__(self):
        return f"<TraceableException wrapping {self.original_exception!r}>"
