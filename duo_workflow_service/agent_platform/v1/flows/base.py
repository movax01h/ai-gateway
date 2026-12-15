import json
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from enum import StrEnum
from typing import Any, Callable, Dict, NoReturn, Optional, Sequence, cast, override
from uuid import uuid4

import jsonschema
from dependency_injector.wiring import Provide, inject
from gitlab_cloud_connector import CloudConnectorUser
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import BaseCheckpointSaver, CheckpointTuple
from langgraph.errors import GraphRecursionError
from langgraph.types import Command, Overwrite

from ai_gateway.container import ContainerApplication
from ai_gateway.prompts import BasePromptRegistry, InMemoryPromptRegistry
from ai_gateway.response_schemas import InlineResponseSchemaRegistry
from ai_gateway.response_schemas.base import BaseResponseSchemaRegistry
from contract import contract_pb2
from duo_workflow_service.agent_platform.core.inbox import (
    Answer,
    InvalidInput,
    Reply,
    RunInbox,
    TaskId,
    answers_to,
    has_steps_left,
    waiting_questions,
)
from duo_workflow_service.agent_platform.core.inbox.message import (
    InboundMessage,
    InboxItem,
    Message,
    User,
    UserDirective,
    inbound_message,
)
from duo_workflow_service.agent_platform.utils.exceptions import (
    NotifiableAgentException,
)
from duo_workflow_service.agent_platform.v1.catalog import (
    CatalogItems,
    CatalogItemSource,
    default_prompts,
)
from duo_workflow_service.agent_platform.v1.catalog.loader import load_catalog_items
from duo_workflow_service.agent_platform.v1.flows.flow_config import FlowConfig
from duo_workflow_service.agent_platform.v1.flows.graph_builder import (
    FlowGraphBuilder,
    auto_mode_classifier_reviews,
)
from duo_workflow_service.agent_platform.v1.flows.inputs import (
    CANCELLED_TURN_CATEGORY,
    cancelled_turn_context,
)
from duo_workflow_service.agent_platform.v1.flows.prompt_format import (
    opts_into_chat_engine,
)
from duo_workflow_service.agent_platform.v1.state import FlowState
from duo_workflow_service.agent_platform.v1.state.base import (
    FlowEvent,
    FlowEventType,
    FlowStateKeys,
)
from duo_workflow_service.audit_events.context import get_audit_collector
from duo_workflow_service.audit_events.event_types import UserInputReceivedEvent
from duo_workflow_service.checkpointer.content_retention import ERROR_NOTICE_ID_PREFIX
from duo_workflow_service.checkpointer.gitlab_workflow import (
    TOP_LEVEL_CHECKPOINT_NS,
    GitLabWorkflow,
)
from duo_workflow_service.checkpointer.gitlab_workflow_utils import (
    AT_REST_STATUSES,
    WorkflowStatusEventEnum,
)
from duo_workflow_service.client_capabilities import is_client_capable
from duo_workflow_service.components.tools_registry import ToolsRegistry
from duo_workflow_service.entities.agent_user_environment import _AGENT_SKILLS_ID
from duo_workflow_service.entities.rules import build_rules, is_memory, rule_kind
from duo_workflow_service.entities.state import (
    MessageTypeEnum,
    ToolStatus,
    UiChatLog,
    WorkflowStatusEnum,
    resolve_approval_attribution,
)
from duo_workflow_service.errors.typing import (
    GENERIC_WORKFLOW_ERROR_MESSAGE,
    CheckpointFetchError,
    EnvelopeVersionMismatchException,
    InvalidRequestException,
    RunNotAdmittedError,
    find_model_boundary_refusal,
)
from duo_workflow_service.gitlab.gitlab_service_context import GitLabServiceContext
from duo_workflow_service.gitlab.mailbox import (
    MAILBOX_CAPABILITY,
    queued_mailbox_messages,
)
from duo_workflow_service.interceptors.route import support_self_hosted_billing
from duo_workflow_service.tracking.errors import log_workflow_failure
from duo_workflow_service.workflows.abstract_workflow import (
    AbstractWorkflow,
    GraphInvocation,
)
from duo_workflow_service.workflows.type_definitions import AdditionalContext
from lib.events import GLReportingEventContext
from lib.internal_events.client import InternalEventsClient
from lib.internal_events.context import (
    merge_request_url_context,
    pipeline_source_context,
)
from lib.version import resolve_version

__all__ = ["Flow", "MailboxRows", "persist_error_to_ui_chat_log"]

_ENVELOPE_DEFAULT_VERSION = "1.0.0"
_ENVELOPE_DEFAULT_CONSTRAINT = "^1.0.0"

_EXECUTOR_CONTEXT = [
    "os_information",
    "shell_information",
    "agent_user_environment",
    "user_rule",
]


class UserDecision(StrEnum):
    APPROVE = "approval"
    REJECT = "rejection"


# The IDs of the rows a task claimed, by task ID.
RowsClaimedBy = Callable[[str], Sequence[str]]


@dataclass(frozen=True)
class MailboxRows:
    """The session's queued mailbox messages, for a run that takes its messages from them."""

    # Oldest first, each with its row's ID as the message ID.
    messages: Sequence[InboundMessage]
    # Tells the run's saver which rows each task claimed.
    report_consumed: Callable[[RowsClaimedBy], None]


def _config_for_the_error_entry(compiled_graph: Any, graph_config: Any) -> Any:
    """The config the error entry of a failed run is saved with.

    A run pinned to a checkpoint (``resume_checkpoint_ts``, or the boundary of a stopped turn) names it in
    ``checkpoint_id``, and ``aupdate_state`` builds on the checkpoint the config names. Once the run has saved a
    checkpoint of its own, the pin is dropped, so the entry builds on the newest checkpoint the run saved, as it does
    for a run that is not pinned. A run that saved nothing keeps the pin, so its entry still goes on the branch the
    run forked and never on the tip from before the run.
    """
    configurable = (graph_config or {}).get("configurable") or {}
    checkpointer = getattr(compiled_graph, "checkpointer", None)
    if (
        not configurable.get("checkpoint_id")
        or not isinstance(checkpointer, GitLabWorkflow)
        or not checkpointer.saved_a_checkpoint
    ):
        return graph_config
    unpinned = {
        key: value for key, value in configurable.items() if key != "checkpoint_id"
    }
    return {**graph_config, "configurable": unpinned}


async def persist_error_to_ui_chat_log(
    compiled_graph: Any,
    graph_config: Any,
    existing_logs: list,
    log: Any,
    workflow_id: str,
    error: BaseException | None = None,
) -> None:
    """Persist an error entry to the UI chat log via aupdate_state.

    Appends a ``WORKFLOW_END`` / ``FAILURE`` log entry to *existing_logs* and
    writes the combined list to the graph checkpoint using ``Overwrite`` so
    that the reducer is bypassed entirely.  If ``aupdate_state`` raises, the
    exception is caught and a warning is logged instead of propagating. A run
    that was never admitted may not write to the session, so its
    ``RunNotAdmittedError`` is logged at info level, and its error isn't
    recorded in the session: Rails keeps the status the entry found, or the
    run dropped the session to ``failed``.

    When *error* is or was caused by a model boundary refusal, the refusal's sentence is
    surfaced to the UI. When it is a :class:`NotifiableAgentException`, the safe ``ui_message``
    is surfaced. Any other exception (or ``None``) falls back to the
    generic catch-all message to avoid leaking internal details.

    Args:
        compiled_graph: The compiled LangGraph instance (must not be ``None``).
        graph_config: The graph configuration dict passed to ``aupdate_state``.
        existing_logs: The current ``ui_chat_log`` entries to preserve.
        log: A structlog logger (or any object with ``info`` and ``warning`` methods).
        workflow_id: The workflow identifier used in the warning log.
        error: The exception that caused the failure, used to extract a safe
            user-facing message when available.
    """
    # Only text the service writes itself is marked as a notice, which metadata-only
    # sessions still show; any branch that does not opt in keeps the plain prefix.
    message_id_prefix = "error-"
    if boundary_refusal := find_model_boundary_refusal(error):
        error_message = boundary_refusal.message
        message_id_prefix = ERROR_NOTICE_ID_PREFIX
    elif isinstance(error, NotifiableAgentException):
        error_message = error.ui_message
        message_id_prefix = ERROR_NOTICE_ID_PREFIX
    elif isinstance(error, ValueError):
        error_str = str(error)
        error_message = GENERIC_WORKFLOW_ERROR_MESSAGE + f"\n```\n{error_str}\n```"
    else:
        typestr = type(error).__name__
        error_message = GENERIC_WORKFLOW_ERROR_MESSAGE + f"\n```\nError: {typestr}\n```"
        message_id_prefix = ERROR_NOTICE_ID_PREFIX

    error_log = UiChatLog(
        message_type=MessageTypeEnum.AGENT,
        message_sub_type=None,
        content=error_message,
        timestamp=datetime.now(timezone.utc).isoformat(),
        message_id=f"{message_id_prefix}{uuid4()!s}",
        status=ToolStatus.FAILURE,
        correlation_id=None,
        tool_info=None,
        additional_context=None,
    )

    settled_logs = [
        (
            {**entry, "status": ToolStatus.FAILURE}
            if entry.get("status") == ToolStatus.PENDING
            else entry
        )
        for entry in existing_logs
    ]

    try:
        # We pass the full ui_chat_log list (existing + error)
        # because aupdate_state does not reliably apply the
        # _ui_chat_log_reducer after a graph failure.
        await compiled_graph.aupdate_state(
            _config_for_the_error_entry(compiled_graph, graph_config),
            {"ui_chat_log": Overwrite(value=settled_logs + [error_log])},
        )
    except RunNotAdmittedError:
        # Expected, see `RunNotAdmittedError`: a run that was never admitted may not move the session's tip.
        log.info(
            "Error not persisted to ui_chat_log: the run was never admitted",
            workflow_id=workflow_id,
        )
    except Exception as exc:
        log.warning(
            "Failed to persist error ui_chat_log to checkpoint",
            workflow_id=workflow_id,
            exc_info=exc,
        )


@support_self_hosted_billing(class_schema="flow/v1")
class Flow(AbstractWorkflow):
    _config: FlowConfig
    _flow_prompt_registry: BasePromptRegistry
    _flow_schema_registry: BaseResponseSchemaRegistry
    # Set by _resolve_stop_recovery during stop-recovery; read by get_graph_input.
    # Absent on non-stop-recovery paths (get_graph_input uses getattr with default []).
    _discarded_ui_chat_log: list[UiChatLog]
    # Set by `_compile`: the graph is only known then, so the limit is too.
    _graph_recursion_limit: int | None = None

    # pylint: disable=dangerous-default-value
    @inject
    def __init__(
        self,
        workflow_id: str,
        workflow_metadata: Dict[str, Any],
        workflow_type: GLReportingEventContext,
        user: CloudConnectorUser,
        config: Optional[FlowConfig],
        streaming: bool = False,
        mcp_tools: list[contract_pb2.McpTool] = [],
        additional_context: Optional[list[AdditionalContext]] = None,
        approval: Optional[contract_pb2.Approval] = None,
        prompt_registry: BasePromptRegistry = Provide[
            ContainerApplication.pkg_prompts.prompt_registry
        ],
        schema_registry: BaseResponseSchemaRegistry = Provide[
            ContainerApplication.pkg_schemas.schema_registry
        ],
        internal_event_client: InternalEventsClient = Provide[
            ContainerApplication.internal_event.client
        ],
        catalog_items: Optional[CatalogItems] = None,
        **kwargs,
    ):
        super().__init__(
            workflow_id=workflow_id,
            workflow_metadata=workflow_metadata,
            workflow_type=workflow_type,
            mcp_tools=mcp_tools,
            user=user,
            additional_context=additional_context,
            approval=approval,
            prompt_registry=prompt_registry,
            internal_event_client=internal_event_client,
            **kwargs,
        )
        self._stream = streaming
        self._catalog_items = catalog_items or CatalogItems()
        self._flow_prompt_registry = InMemoryPromptRegistry(prompt_registry)
        self._flow_schema_registry = InlineResponseSchemaRegistry(schema_registry)
        # None only for a flow that fetches its config before the graph is compiled.
        if config is not None:
            self._use_config(config)

        self._set_tracking_context_from_additional_context()

    # pylint: enable=dangerous-default-value

    def _use_config(self, config: FlowConfig) -> None:
        """Set the flow config and register its prompts and response schemas."""
        self._config = config
        # Both are the in-memory registries made in __init__. Self-hosted billing may wrap
        # the prompt registry, and the wrapper forwards these calls to it.
        prompt_registry = cast(InMemoryPromptRegistry, self._flow_prompt_registry)
        schema_registry = cast(InlineResponseSchemaRegistry, self._flow_schema_registry)

        if self._config.prompts:
            for prompt_config in self._config.prompts:
                prompt_id = prompt_config.prompt_id
                prompt_registry.register_prompt(
                    prompt_id=prompt_id,
                    prompt_data=prompt_config.to_prompt_data(),
                )

        # Prompts the platform ships for catalog items, registered for every flow so a
        # flow includes items without declaring anything for them. Registered after the
        # flow's own, so one of these cannot be shadowed; overriding them is a later
        # phase. Written in the flow's own format, so an item on a `template` flow gets
        # its delegation as a message.
        for catalog_prompt in default_prompts(
            renders_messages=self._delivers_through_inbox()
        ):
            prompt_registry.register_prompt(
                prompt_id=catalog_prompt.prompt_id,
                prompt_data=catalog_prompt.to_prompt_data(),
            )

        if self._config.response_schemas:
            for schema_config in self._config.response_schemas:
                schema_registry.register_schema(
                    schema_config.schema_id, schema_config.to_schema_dict()
                )

    def _set_tracking_context_from_additional_context(self) -> None:
        """Set merge_request_url and pipeline_source ContextVars from additional context."""
        context_mappings = [
            ("merge_request", "url", merge_request_url_context),
            ("pipeline", "source", pipeline_source_context),
        ]
        for item in self._additional_context or []:
            for category, key, context_var in context_mappings:
                if item.category == category and item.content:
                    try:
                        value = json.loads(item.content).get(key)
                        if value:
                            context_var.set(value)
                    except (json.JSONDecodeError, AttributeError) as e:
                        self.log.warning(
                            "Failed to parse additional context for tracking",
                            category=category,
                            error=str(e),
                        )

    @override
    def _registry_flow_id(self) -> Optional[str]:
        return self._config.config_id

    @override
    def _auto_mode_classifier_reviews(self) -> bool:
        return auto_mode_classifier_reviews(self._config)

    @override
    def get_workflow_state(  # type: ignore[override]
        self,
        goal: str,
        discarded_ui_chat_log: Optional[list[UiChatLog]] = None,
    ) -> FlowState:
        initial_ui_chat_log = UiChatLog(
            message_type=MessageTypeEnum.TOOL,
            content=f"Starting Flow: {goal}",
            message_id=f"tool-{uuid4()!s}",
            timestamp=datetime.now(timezone.utc).isoformat(),
            status=ToolStatus.SUCCESS,
            correlation_id=None,
            tool_info=None,
            additional_context=None,
            message_sub_type=None,
        )

        if self._config.environment == "chat":
            initial_ui_chat_log["message_type"] = MessageTypeEnum.USER
            initial_ui_chat_log["content"] = goal

        gitlab_instance_info = GitLabServiceContext.get_current_instance_info()
        gitlab_service_context = {
            "gitlab_instance_type": (
                gitlab_instance_info.instance_type
                if gitlab_instance_info
                else "Unknown"
            ),
            "gitlab_instance_url": (
                gitlab_instance_info.instance_url if gitlab_instance_info else "Unknown"
            ),
            "gitlab_instance_version": (
                gitlab_instance_info.instance_version
                if gitlab_instance_info
                else "Unknown"
            ),
        }

        state = FlowState(
            status=WorkflowStatusEnum.NOT_STARTED,
            conversation_history={},
            ui_chat_log=[initial_ui_chat_log],
            context={
                "project_id": self._project.get("id") if self._project else None,
                "project_http_url_to_repo": (
                    self._project.get("http_url_to_repo") if self._project else None
                ),
                "project_default_branch": (
                    self._project.get("default_branch") if self._project else None
                ),
                "namespace": self._namespace,
                "goal": goal,
                "current_date": datetime.now().strftime("%Y-%m-%d"),
                "workflow_id": self._workflow_id,
                "session_url": self._session_url,
                "inputs": self._process_additional_context(
                    self._additional_context or [],
                    discarded_ui_chat_log=discarded_ui_chat_log,
                ),
                **gitlab_service_context,
            },
            agent_context_limits={},
        )
        if (saved := self._catalog_items.saved_state) is not None:
            state[FlowStateKeys.AI_CATALOG] = saved

        return state

    def _delivers_through_inbox(self) -> bool:
        """Whether this flow's runs get a run inbox to take their input from.

        A version opts in by declaring its prompts in the `template` format, which has no `user` part to render the
        input from. Any other version renders `goal` itself and gets no inbox.
        """
        return opts_into_chat_engine(self._config)

    @override
    async def _resolve_graph_invocation(
        self,
        *,
        compiled_graph: Any,
        graph_config: RunnableConfig,
        goal: str,
        status_event: str,
        checkpoint_tuple: Any,
    ) -> GraphInvocation:
        """Hand a run that delivers through an inbox its inbox, holding what the run is entered with.

        On a resume the client's reply is resolved to the questions it answers, and the answers go into the inbox. The
        graph gets no resume value: the resume only wakes the paused gates, which claim their answers. Any other run
        gets no inbox and takes its input as it did before.

        A run that takes its messages from the session's mailbox also gets the queued rows, on a resume beside the
        answers, so a run that died before saving a message finds it again.

        A reply can arrive for a run that recorded no question: it stopped before its gates paused, or it paused
        before gates asked questions. That reply answers nothing. The run is retried to its pauses, as it is for a
        reconnect, so its gates record their questions, and the reply is answered when it's sent again.

        Raises:
            InvalidRequestException: If the reply answers no waiting question. The run stays paused.
        """
        if (
            not self._delivers_through_inbox()
            or status_event != WorkflowStatusEventEnum.RESUME
        ):
            invocation = await super()._resolve_graph_invocation(
                compiled_graph=compiled_graph,
                graph_config=graph_config,
                goal=goal,
                status_event=status_event,
                checkpoint_tuple=checkpoint_tuple,
            )
            return self._with_inbox(
                invocation, rows=await self._mailbox_rows(compiled_graph)
            )

        answers = await self._answers_to_the_reply(compiled_graph, graph_config, goal)
        discarded = getattr(self, "_discarded_ui_chat_log", None) or []
        state_update = self._resume_state_update(discarded)
        return self._with_inbox(
            GraphInvocation(
                Command(update=state_update) if state_update else None, graph_config
            ),
            answers,
            rows=await self._mailbox_rows(compiled_graph),
        )

    async def _mailbox_rows(self, compiled_graph: Any) -> Optional[MailboxRows]:
        """The session's queued mailbox messages when this run takes its messages from them, else ``None``.

        It does when it delivers through an inbox, GitLab declares the mailbox, and the saver can report a row as
        consumed. A saver that can't (offline mode) would leave the rows queued for every run to deliver again. A list
        that fails, or a row that can't be delivered, raises ``InvalidRequestException``: no run starts, and the rows
        stay queued.
        """
        report_consumed = getattr(
            getattr(compiled_graph, "checkpointer", None), "report_consumed_rows", None
        )
        if not (
            self._delivers_through_inbox()
            and is_client_capable(MAILBOX_CAPABILITY)
            and callable(report_consumed)
        ):
            return None

        listed = await queued_mailbox_messages(self._http_client, self._workflow_id)
        messages: list[InboundMessage] = []
        for row in listed:
            message = inbound_message(
                id=row.id,
                content=[{"type": "text", "text": row.text}],
                sender=User(),
            )
            if isinstance(message, InvalidInput):
                # Every entry lists this row again and stops here, until GitLab removes it.
                self.log.error(
                    "A queued mailbox message can't be delivered",
                    workflow_id=self._workflow_id,
                    correlation_id=row.id,
                    reason=message.reason,
                )
                raise InvalidRequestException(
                    f"A message that waits for this session can't be delivered: {message.reason}"
                )
            messages.append(message)

        # Only once all of them are known to be deliverable.
        if collector := get_audit_collector():
            for row in listed:
                collector.capture(
                    UserInputReceivedEvent(
                        workflow_id=self._workflow_id,
                        input_type="mailbox_message",
                        content=row.text,
                        content_length=len(row.text),
                    )
                )
        return MailboxRows(messages, report_consumed)

    def _with_inbox(
        self,
        invocation: GraphInvocation,
        messages: Sequence[InboxItem] = (),
        *,
        rows: Optional[MailboxRows] = None,
    ) -> GraphInvocation:
        """Hand `invocation` the run's inbox, for a run that delivers through one.

        Every invocation a flow resolves goes through here, whichever class decided what the run streams from, so input
        enters the inbox in one place: the session's mailbox rows, or what the request brought, and never both,
        because the same message would be rendered twice.

        Args:
            invocation: What the run streams from.
            messages: What the request brought for this run, in the order it arrived. Beside rows, only items that
                aren't the turn's message: an answer, a notice, or an internal directive.
            rows: The session's queued mailbox messages, from `_mailbox_rows`, for a run that takes its messages
                from them.

        Raises:
            ValueError: When `messages` are given to a run with no inbox, which would drop them, or when a run that
                takes mailbox rows also gets the request's message.
        """
        if not self._delivers_through_inbox():
            if messages:
                raise ValueError(
                    "A run with no inbox can't take messages. Its flow renders the goal itself."
                )
            return invocation

        inbox = RunInbox()
        if rows is None:
            for message in messages:
                inbox.put(message)
            return replace(invocation, context=inbox)

        # The rows take the place of the request's message only. An answer or an internal directive, such as a
        # recovery's ``Recovery``, goes beside them.
        if any(isinstance(message, (Message, UserDirective)) for message in messages):
            raise ValueError(
                "A run that takes mailbox rows can't take a message from the request too."
            )
        for row in rows.messages:
            inbox.put(row, row=True)
        for message in messages:
            inbox.put(message)
        # The saver was made before the inbox, so it gets the claims, by task ID, only now.
        rows.report_consumed(lambda task_id: inbox.rows_claimed_by(TaskId(task_id)))

        return replace(invocation, context=inbox)

    async def _answers_to_the_reply(
        self, compiled_graph: Any, graph_config: RunnableConfig, goal: str
    ) -> list[Answer]:
        """Resolve what the client sent to a paused run to the questions it answers.

        Returns:
            The answers, or none for a run that recorded no question and has steps left: the run is retried to its
            pauses, and a reply the request carried answers nothing.

        Raises:
            InvalidRequestException: If the reply answers no waiting question.
        """
        reply = self._reply(goal)
        waiting = await waiting_questions(compiled_graph, graph_config)
        if not waiting and await has_steps_left(compiled_graph, graph_config):
            # No question is recorded for a reply to answer. Whatever the request carries, the run is retried to its
            # pauses, where its gates record their questions and ask again.
            if not reply.says_nothing:
                self.log.info(
                    "A reply to a run that recorded no question answers nothing",
                    workflow_id=self._workflow_id,
                )
            return []

        answers = answers_to(reply, waiting)
        if isinstance(answers, InvalidInput):
            raise InvalidRequestException(answers.reason)

        return list(answers)

    @override
    def _support_namespace_level_workflow(self) -> bool:
        return True

    def _resolve_envelope_content(
        self,
        category: str,
        envelopes: list[AdditionalContext],
        schema: Any,
        constraint: Optional[str],
    ) -> Any:
        # Flows without an explicit constraint implicitly require ^1.0.0: they
        # were authored against the 1.x series and must not silently receive a
        # breaking v2.x envelope.
        if constraint is None:
            self.log.warning(
                "No version_constraint declared for envelope category; falling back to default constraint",
                category=category,
                default_constraint=_ENVELOPE_DEFAULT_CONSTRAINT,
            )
        effective_constraint = (
            constraint if constraint is not None else _ENVELOPE_DEFAULT_CONSTRAINT
        )
        try:
            versioned: list[tuple[str, Any]] = []
            for item in envelopes:
                if not item.content:
                    raise ValueError(
                        f"content must be specified for input '{category}'."
                    )
                obj = json.loads(item.content)
                raw = (item.metadata or {}).get("version")
                if not isinstance(raw, str):
                    self.log.warning(
                        "Envelope payload does not declare a version; falling back to default version",
                        category=category,
                        default_version=_ENVELOPE_DEFAULT_VERSION,
                    )
                versioned.append(
                    (raw if isinstance(raw, str) else _ENVELOPE_DEFAULT_VERSION, obj)
                )

            versions = [v for v, _ in versioned]
            try:
                best = resolve_version(versions, effective_constraint)
            except ValueError:
                detail = (
                    f"No envelope for '{category}' satisfies constraint "
                    f"'{effective_constraint}'. Available versions: {versions}."
                )
                raise NotifiableAgentException(
                    "Your GitLab instance sent additional context in an incompatible "
                    "version. Please upgrade your GitLab instance to a compatible version "
                    "and try again.",
                    internal_detail=detail,
                ) from EnvelopeVersionMismatchException(detail)

            # resolve_version returns a string from its input list, so this
            # lookup is always safe. On duplicate version strings, last wins.
            content = dict(versioned)[best]

            jsonschema.validate(content, schema)
            return content
        except jsonschema.ValidationError as e:
            raise ValueError(f"input '{category}' does not match specified schema: {e}")
        except json.JSONDecodeError as e:
            raise ValueError(f"Invalid JSON in input item, {e}")

    def _process_additional_context(
        self,
        additional_context: list[AdditionalContext],
        discarded_ui_chat_log: Optional[list[UiChatLog]] = None,
    ) -> Dict:
        processed_additional_context: Dict[str, Any] = {}

        jsonschemas_by_category = self._config.input_json_schemas_by_category()
        version_constraints_by_category = self._config.version_constraints_by_category()

        # Group non-executor envelopes by category, handling executor context inline.
        grouped: dict[str, list[AdditionalContext]] = {}
        rule_items: list[AdditionalContext] = []
        for item in additional_context:
            if (
                item.category in _EXECUTOR_CONTEXT
            ):  # This category is passed in from the executor
                if rule_kind(item):
                    rule_items.append(item)
                if item.id == _AGENT_SKILLS_ID:
                    processed_additional_context["workspace_agent_skills"] = (
                        item.content
                    )
                elif not is_memory(item):
                    # Memory is only in `rules`, so it never joins the AGENTS.md text.
                    existing = processed_additional_context.get(item.category)
                    if existing and item.content:
                        processed_additional_context[item.category] = (
                            existing + "\n" + item.content
                        )
                    elif item.content:
                        processed_additional_context[item.category] = item.content
                continue

            if item.category not in jsonschemas_by_category.keys():
                self.log.warn(
                    f"Unknown additional context envelope {item.category} has been skipped",
                    additional_context_category=item.category,
                )
                continue

            grouped.setdefault(item.category, []).append(item)

        # Set on every request that carries context, so memory the user cleared is gone; see `build_rules`. A
        # request without context changes nothing, so it still resumes or retries the run as it is.
        if additional_context:
            processed_additional_context["rules"] = build_rules(rule_items)

        for category, envelopes in grouped.items():
            schema = jsonschemas_by_category.get(category)
            constraint = version_constraints_by_category.get(category)
            processed_additional_context[category] = self._resolve_envelope_content(
                category, envelopes, schema, constraint
            )

        # Inject the cancelled-turn context as a built-in engine-level envelope.
        # This is handled like executor-context categories: no flow-config
        # declaration is required, and the value is the raw list of UiChatLog
        # entries (not a versioned JSON envelope) because it is produced
        # internally by the engine, not sent by an external caller.
        if discarded_ui_chat_log:
            processed_additional_context[CANCELLED_TURN_CATEGORY] = (
                discarded_ui_chat_log
            )

        return processed_additional_context

    def _resume_context_update(
        self,
        discarded_ui_chat_log: Optional[list[UiChatLog]] = None,
    ) -> Optional[dict[str, Any]]:
        """Resume seam: the ``context`` state update applied when a run resumes."""
        # `context.inputs` is populated once, at workflow START
        # (`get_workflow_state`). Re-process the additional context sent with
        # this turn so per-turn inputs (e.g. `plan_context.plan_enabled` from the
        # Duo CLI plan/build picker) refresh the flow state on resume. `context`
        # uses a deep-merge reducer, so this updates only the inputs that changed
        # and leaves the rest of the context intact.
        refreshed_inputs = self._process_additional_context(
            self._additional_context or [],
            discarded_ui_chat_log=discarded_ui_chat_log,
        )
        if refreshed_inputs:
            return {"inputs": refreshed_inputs}
        return None

    def _resume_state_update(
        self, discarded_ui_chat_log: Optional[list[UiChatLog]] = None
    ) -> dict[str, Any]:
        context_update = self._resume_context_update(
            discarded_ui_chat_log=discarded_ui_chat_log,
        )
        return ({"context": context_update} if context_update else {}) | (
            self._catalog_items_update()
        )

    def _catalog_items_update(self) -> dict[str, Any]:
        """Return the state update that saves the session's catalog items, or an empty one.

        Every entry saves them, so a branch forked from a checkpoint without them keeps them too.
        """
        saved = self._catalog_items.saved_state
        return {} if saved is None else {FlowStateKeys.AI_CATALOG: saved}

    def _resume_command(
        self,
        goal: str,
        discarded_ui_chat_log: Optional[list[UiChatLog]] = None,
    ) -> Command:
        state_update = self._resume_state_update(discarded_ui_chat_log)

        event = FlowEvent(event_type=FlowEventType.RESPONSE, message=goal)
        if not self._approval or self._approval.WhichOneof("user_decision") is None:
            # No approval — forward the goal as a RESPONSE event to the graph.
            # If the goal is empty (e.g. a websocket-drop auto-retry), the
            # recipient component (e.g. FetchNode) is responsible for detecting
            # the bad input and raising InvalidRequestException so the workflow
            # state is preserved and the caller receives INVALID_ARGUMENT.
            return Command(resume=event, update=state_update or None)

        match self._approval.WhichOneof("user_decision"):
            case UserDecision.APPROVE:
                event = FlowEvent(event_type=FlowEventType.APPROVE)
                source, policy_ref = resolve_approval_attribution(
                    self._approval.approval
                )
                event["approval_source"] = source
                if policy_ref is not None:
                    event["policy_ref"] = policy_ref
            case UserDecision.REJECT:
                if message := self._approval.rejection.message:
                    # Rejection with feedback. The user's message is written to
                    # `ui_chat_log` by whichever component owns the interrupt
                    # (`HumanInputComponent`'s FetchNode, `ToolApprovalFetchNode`),
                    # so it is recorded exactly once and carries that component's
                    # attribution. Emitting it here as well would duplicate it.
                    event = FlowEvent(
                        event_type=FlowEventType.MODIFY,
                        message=message,
                    )
                else:
                    event = FlowEvent(
                        event_type=FlowEventType.REJECT,
                    )
            case _:
                # This should never happen according to contract.proto
                raise ValueError(
                    f"Unexpected approval decision: {self._approval.WhichOneof('user_decision')}"
                )

        return Command(resume=event, update=state_update or None)

    def _decode_tip_checkpoint(
        self, checkpointer: BaseCheckpointSaver
    ) -> Optional[CheckpointTuple]:
        """Decode the cached ``latest_checkpoint`` into a ``CheckpointTuple``.

        Returns the ``CheckpointTuple`` or ``None`` when no cached checkpoint is
        available, the checkpointer is not a ``GitLabWorkflow``, or decoding fails.
        Failures are logged as warnings so the caller can degrade gracefully.
        """
        if not isinstance(checkpointer, GitLabWorkflow):
            return None
        raw_latest = self._workflow_config.get("latest_checkpoint")
        if not raw_latest:
            return None
        try:
            return checkpointer.decode_graphql_checkpoint(raw_latest)
        except Exception as exc:  # pylint: disable=broad-exception-caught
            self.log.warning(
                "cancelled_turn: failed to decode latest_checkpoint for tip; delta will be empty",
                exc_info=exc,
            )
            return None

    @override
    async def _resolve_stop_recovery(
        self, checkpointer: BaseCheckpointSaver
    ) -> tuple[Optional[CheckpointTuple], WorkflowStatusEventEnum]:
        """Walk the checkpoint chain backwards to the nearest stable boundary and resolve what kind of resume this stop-
        recovery actually is.

        The walk looks for the newest ``interrupt()`` pause (INPUT_REQUIRED) or chat engine turn boundary (IDLE) and
        resolves to RESUME at that checkpoint. When no pause exists anywhere in the chain, the boundary falls back to
        the **oldest** checkpoint — the session start — and resolves to START: the stopped session's work is discarded
        and the goal starts a fresh chain from there. Checkpoint statuses other than INPUT_REQUIRED and IDLE are
        deliberately not trusted as boundary markers: components do not consistently write EXECUTION while working,
        so every checkpoint of a first turn still carries NOT_STARTED and a status-based match would stop at the
        newest mid-turn checkpoint instead of the session start.

        Returns the boundary CheckpointTuple (or None when the chain is empty) alongside the resolved
        WorkflowStatusEventEnum.

        Also collects the ``ui_chat_log`` delta between the pre-rollback tip and the boundary and stores it on
        ``self._discarded_ui_chat_log`` so that ``get_graph_input`` can surface it as a ``cancelled_turn`` context
        envelope for the model.  The delta is the human-visible transcript of exactly what was cancelled — the
        antecedent for references like "it" in the user's follow-up message.
        """

        # When the checkpointer is not a ``GitLabWorkflow`` (e.g. a ``MemorySaver`` used in offline mode),
        # the boundary walk is not possible and the method falls back to the base-class behaviour: treat the
        # stop-recovery as a plain RETRY.
        if not isinstance(checkpointer, GitLabWorkflow):
            return None, WorkflowStatusEventEnum.RETRY

        # When Rails can serve the boundary alone by id, the walk pages only each checkpoint's status.
        status_only = self._workflow_config.get(
            "incremental_checkpoints_enabled", False
        )
        boundary: Optional[CheckpointTuple] = None
        oldest: Optional[CheckpointTuple] = None
        async for candidate in checkpointer.checkpoints_reversed(
            channels=["status"] if status_only else None
        ):
            # `checkpoints_reversed` returns every checkpoint lineage mixed together, but
            # the boundary is pinned into the top-level graph's own config, so only its
            # own lineage can supply one: a nested subagent's pause is not a boundary for
            # the flow.
            candidate_ns = (candidate.config.get("configurable") or {}).get(
                "checkpoint_ns", TOP_LEVEL_CHECKPOINT_NS
            )
            if candidate_ns != TOP_LEVEL_CHECKPOINT_NS:
                continue

            status = candidate.checkpoint.get("channel_values", {}).get("status")
            if status in AT_REST_STATUSES:
                boundary = candidate
                break
            # Track the last checkpoint yielded: when the walk exhausts the
            # chain without finding a pause, this is the oldest checkpoint —
            # the session start. The full iteration only happens for chains
            # without a single pause, i.e. first-turn stops, which are short.
            oldest = candidate

        resolved_event = (
            WorkflowStatusEventEnum.RESUME
            if boundary is not None
            else WorkflowStatusEventEnum.START
        )
        if boundary is None:
            boundary = oldest
        elif status_only:
            # START needs only the boundary's id, but the RESUME delta below reads its ui_chat_log.
            boundary_id = boundary.config["configurable"]["checkpoint_id"]
            boundary = await checkpointer.fetch_checkpoint(boundary_id)
            if boundary is None:
                # The list just returned it; resuming unpinned would skip the rollback.
                raise CheckpointFetchError(
                    f"Stop-recovery boundary checkpoint {boundary_id} was not found"
                )

        tip_tuple = self._decode_tip_checkpoint(checkpointer)
        # Rollback anchor and delta baseline are two different questions: in
        # the START resolution the whole visible exchange is the cancelled turn
        # — including the cancelled instruction itself, which lives in the
        # session-start checkpoint's ui_chat_log (the chat-env USER goal
        # entry). Feeding that checkpoint as the delta baseline would exclude
        # the instruction from the envelope, so the baseline is empty instead.
        delta_boundary = (
            boundary if resolved_event == WorkflowStatusEventEnum.RESUME else None
        )
        self._discarded_ui_chat_log = cancelled_turn_context(
            latest=tip_tuple,
            boundary=delta_boundary,
            log=self.log,
        )

        return boundary, resolved_event

    def _reply(self, goal: str) -> Reply:
        """What the client sent to a paused run, from the request's goal and approval."""
        match self._approval.WhichOneof("user_decision") if self._approval else None:
            case UserDecision.APPROVE:
                approved = self._approval.approval  # type: ignore[union-attr]
                source, policy_ref = resolve_approval_attribution(approved)
                return Reply(
                    choice="approve",
                    approval_source=source,
                    policy_ref=policy_ref,
                )
            case UserDecision.REJECT:
                message = self._approval.rejection.message  # type: ignore[union-attr]
                return Reply(choice="reject", text=message or None)
            case _:
                return Reply(text=goal or None)

    @override
    async def get_graph_input(
        self, goal: str, status_event: str, checkpoint_tuple: Any
    ) -> Any:
        discarded = getattr(self, "_discarded_ui_chat_log", None) or []
        match status_event:
            case WorkflowStatusEventEnum.START:
                return self.get_workflow_state(goal, discarded_ui_chat_log=discarded)
            case WorkflowStatusEventEnum.RESUME:
                return self._resume_command(goal, discarded_ui_chat_log=discarded)
            case WorkflowStatusEventEnum.RETRY:
                if checkpoint_tuple is None:
                    return self.get_workflow_state(
                        goal
                    )  # no saved checkpoints from last run
                return None  # retry from last checkpoint
            case _:
                return None

    @override
    async def _prepare_compile(self) -> None:
        """Load the catalog items the flow binds, on every turn, before the graph is built from them."""
        self._catalog_items = await load_catalog_items(
            self._catalog_items,
            outbox=self._outbox,
            http_client=self._http_client,
            workflow_id=self._workflow_id,
            include=self._config.include or [],
            registry_flow=self._registry_flow_id() is not None,
            latest_checkpoint=self._workflow_config.get("latest_checkpoint"),
        )

    def _references_ai_catalog(self) -> bool:
        return any(
            ref.source == CatalogItemSource.AI_CATALOG
            for ref in self._config.include or []
        )

    @override
    def _compile(
        self,
        goal: str,
        tools_registry: ToolsRegistry,
        checkpointer: BaseCheckpointSaver,
    ) -> Any:
        builder = self._graph_builder(tools_registry)
        graph = builder.build(self._config)
        self._graph_recursion_limit = builder.derived_recursion_limit()
        self.log.info(
            "Flow recursion limit derived", recursion_limit=self._graph_recursion_limit
        )

        return graph.compile(checkpointer=checkpointer)

    @override
    def _recursion_limit(self) -> int:
        """Return the limit derived from the compiled graph, or the flat limit before the first compile."""
        return self._graph_recursion_limit or super()._recursion_limit()

    def _graph_builder(self, tools_registry: ToolsRegistry) -> FlowGraphBuilder:
        """Build the graph builder carrying this run's dependencies.

        The builder takes the config per call rather than holding it. Nothing
        retains the builder yet, so that shape is groundwork: it is what would let a
        nested flow be built from this same instance, resolving its toolset against
        the parent run's ``ToolsRegistry`` and so never exceeding the privileges the
        session was granted.
        """
        return FlowGraphBuilder(
            tools_registry=tools_registry,
            prompt_registry=self._flow_prompt_registry,
            schema_registry=self._flow_schema_registry,
            workflow_id=self._workflow_id,
            workflow_type=self._workflow_type,
            user=self._user,
            internal_event_client=self._internal_event_client,
            catalog_items=self._catalog_items,
            allow_agent_to_request_user=self._workflow_config.get(
                "allow_agent_to_request_user", False
            ),
            web_search_blocked_domains=self._workflow_config.get(
                "web_search_denied_domains", []
            ),
        )

    @override
    async def _handle_compile_and_run_exception(
        self,
        e: BaseException,
        compiled_graph: Any,
        graph_config: Any,
    ) -> NoReturn:
        if isinstance(e, GraphRecursionError):
            e = NotifiableAgentException(
                "The workflow reached its maximum step limit and could not complete. "
                "Please try again with a more focused goal, or break the task into smaller steps.",
                internal_detail=f"GraphRecursionError: recursion limit of {self._recursion_limit()} steps exceeded.",
            )
        await super()._handle_compile_and_run_exception(e, compiled_graph, graph_config)

    @override
    async def _handle_workflow_failure(
        self, error: BaseException, compiled_graph: Any, graph_config: Any
    ):
        log_extra: dict[str, Any] = {
            "workflow_id": self._workflow_id,
            "source": __name__,
        }
        if isinstance(error, NotifiableAgentException) and error.internal_detail:
            log_extra["internal_detail"] = error.internal_detail

        log_workflow_failure(error, extra=log_extra)

        if compiled_graph is not None:
            existing_logs = (
                list(self.checkpoint_notifier.ui_chat_log)
                if self.checkpoint_notifier
                else []
            )
            await persist_error_to_ui_chat_log(
                compiled_graph=compiled_graph,
                graph_config=graph_config,
                existing_logs=existing_logs,
                log=self.log,
                workflow_id=self._workflow_id,
                error=error,
            )
