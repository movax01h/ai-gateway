# pylint: disable=attribute-defined-outside-init
import json
from datetime import datetime, timezone
from enum import StrEnum
from typing import Any, Dict, List, Mapping, NoReturn, Optional, cast, override
from uuid import uuid4

from dependency_injector.wiring import Provide, inject
from gitlab_cloud_connector import CloudConnectorUser
from jinja2 import DebugUndefined
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langgraph.checkpoint.memory import BaseCheckpointSaver
from langgraph.errors import (
    GraphRecursionError,
)
from langgraph.graph import END, StateGraph
from langgraph.types import Command, Overwrite
from structlog import get_logger

from ai_gateway.container import ContainerApplication
from ai_gateway.prompts.base import PromptSandboxedEnvironment as _JinjaEnv
from ai_gateway.prompts.base import jinja_env
from ai_gateway.prompts.registry import LocalPromptRegistry
from contract import contract_pb2
from duo_workflow_service.agent_platform.utils.tool_event_tracker import (
    ToolEventTracker,
)
from duo_workflow_service.agents.chat_agent import ChatAgent
from duo_workflow_service.agents.chat_agent_factory import create_agent
from duo_workflow_service.agents.tools_executor import ToolsExecutor
from duo_workflow_service.checkpointer.gitlab_workflow_utils import (
    WorkflowStatusEventEnum,
    decode_gitlab_checkpoint_payload,
)
from duo_workflow_service.components.tools_registry import (
    ToolSelector,
    ToolsRegistry,
)
from duo_workflow_service.conversation.history_optimizer.schema import (
    CompactionConfig,
)
from duo_workflow_service.entities.attachments import (
    Attachment,
    AttachmentsNotAllowedError,
    attachment_content_blocks,
    attachment_rejection_block,
    partition_attachment_envelopes,
    reinline_session_files,
    resolve_attachment_envelopes,
    session_file_records,
    split_attachment_envelopes,
    with_attachment_references,
)
from duo_workflow_service.entities.message_ingestion import assemble_user_message
from duo_workflow_service.entities.rules import build_rules, is_memory
from duo_workflow_service.entities.state import (
    MAX_TOOL_CALLS_PER_USER_MESSAGE,
    ApprovalStateRejection,
    ChatWorkflowState,
    MessageTypeEnum,
    ToolCallBudget,
    ToolStatus,
    UiChatLog,
    WorkflowStatusEnum,
    remaining_tool_calls,
    resolve_approval_attribution,
)
from duo_workflow_service.errors.typing import (
    NotifiableAgentException,
    NotifiableException,
)
from duo_workflow_service.gitlab.gitlab_api import Checkpoint as GitLabCheckpoint
from duo_workflow_service.interceptors.route import support_self_hosted_billing
from duo_workflow_service.monitoring import duo_workflow_metrics
from duo_workflow_service.policies.tool_call_policy import (
    ToolCallVerdict,
    record_tool_call_policy_verdict,
)
from duo_workflow_service.tracking.errors import log_workflow_failure
from duo_workflow_service.workflows.abstract_workflow import AbstractWorkflow
from duo_workflow_service.workflows.chat.commands import (
    ForcedToolCall,
    forced_tool_call_message_id,
    is_forced_tool_call_message,
    parse_forced_tool_call,
    strip_command_context,
)
from duo_workflow_service.workflows.type_definitions import AdditionalContext
from lib.context import record_approval_policy_ref, record_approval_source
from lib.context.model import model_boundary_note_ctx
from lib.events import GLReportingEventContext
from lib.feature_flags.context import FeatureFlag, is_feature_enabled
from lib.internal_events.client import InternalEventsClient
from lib.internal_events.event_enum import EventEnum, EventPropertyEnum
from lib.mcp_server_tools.context import get_enabled_mcp_server_tools

logger = get_logger("chat.workflow")

_INPUTS_PREFIX = "context:inputs."

# The chat log entry that says what ran and why when the model boundary changed it.
MODEL_BOUNDARY_NOTE_SUB_TYPE = "model_boundary_note"


def _resolve_additional_context_vars(
    component_inputs: list[dict],
    additional_context: list,
) -> dict[str, Any]:
    """Resolve Jinja2 template variables from additional_context using component input mappings.

    Handles IOKey entries whose ``from`` path starts with ``context:inputs.``,
    mirroring what V1Flow's _process_additional_context + IOKey resolution does
    for ambient flows — but evaluated at template-render time rather than at
    graph-execution time.
    """
    parsed: dict[str, Any] = {}
    for item in additional_context:
        if item.content:
            try:
                parsed[item.category] = json.loads(item.content)
            except (json.JSONDecodeError, AttributeError):
                pass

    template_vars: dict[str, Any] = {}
    for spec in component_inputs:
        if not isinstance(spec, dict):
            continue
        from_key = spec.get("from", "")
        if not from_key.startswith(_INPUTS_PREFIX):
            continue

        path = from_key[len(_INPUTS_PREFIX) :].split(".")
        var_name = spec.get("as") or path[-1]
        optional = spec.get("optional", False)

        try:
            current: Any = parsed
            for key in path:
                current = current[key]
            template_vars[var_name] = current
        except (KeyError, TypeError):
            if optional:
                template_vars[var_name] = None

    return template_vars


_MEMORY_TEMPLATE = "rules/base/1.0.0.jinja"


def _render_memory(
    additional_context: Optional[list[AdditionalContext]],
) -> Optional[str]:
    """Render the session's memory items as one ``<memory>`` block, or None when there are none.

    The block goes into the system prompt, so memory is not repeated in every user message.
    """
    # The prompt registry, which the container builds before this workflow, has registered ai/shared/.
    template = jinja_env.get_template(_MEMORY_TEMPLATE)
    rules = build_rules([item for item in additional_context or [] if is_memory(item)])
    return template.render(rules=rules).strip() or None


def _without_memory(
    additional_context: Optional[list[AdditionalContext]],
) -> Optional[list[AdditionalContext]]:
    """The items for the user message.

    Memory stays in the transcript's context, so web chat keeps its chip.
    """
    return [item for item in additional_context or [] if not is_memory(item)] or None


class Routes(StrEnum):
    CONTINUE = "continue"
    NO_CONVERSATION_HISTORY = "no_conversation_history"
    SHOW_AGENT_MESSAGE = "show_agent_message"
    TOOL_USE = "tool_use"
    STOP = "stop"
    TOOL_CALL_LIMIT = "tool_call_limit"


TOOL_CALL_WRAP_UP_NOTICE = (
    "Skipped: the tool call limit for this user message is reached. Do not call any more tools. "
    "Answer with what you have, say what you did not get to, and tell the user to reply "
    '"continue" so you can finish it.'
)
TOOL_CALL_LIMIT_REACHED_REPLY = (
    "I reached the tool call limit for this message, so I stopped before finishing. "
    'Reply "continue" and I will pick up where I left off.'
)


def _empty_tool_call_budget() -> ToolCallBudget:
    return ToolCallBudget(used=0, wrap_up_notices=0)


# Simple read-only tools that can be replaced by generic gitlab_api_get/gitlab_graphql
_SIMPLE_GITLAB_READ_ONLY_TOOLS = [
    "get_job_logs",
    "get_merge_request",
    "get_pipeline_failing_jobs",
    "get_downstream_pipelines",
    "get_project",
    "list_all_merge_request_notes",
    "get_repository_file",
    "list_repository_tree",
    "get_commit",
    "list_commits",
    "get_commit_diff",
    "get_work_item",
    "get_work_item_notes",
    "list_work_items",
    "get_current_user",
    "get_wiki_page",
]

# Search tools that can be replaced by MCP server tools
_SEARCH_TOOLS = [
    "gitlab_issue_search",  # Advanced search
    "gitlab_blob_search",  # Code search
    "gitlab_merge_request_search",  # MR search
]

# Native chat tools that a GitLab MCP server tool supersedes. Keys are MCP tool
# names as Rails lists them in the x-gitlab-enabled-mcp-server-tools header
# (unprefixed; Workhorse exposes them to the agent as `gitlab_<name>`). When a
# key is enabled for a session that may use MCP tools, its native tools are left
# out so the agent is not offered two tools for the same job.
NATIVE_TOOLS_REPLACED_BY_MCP_SERVER_TOOLS: Mapping[str, tuple[str, ...]] = {
    "search": tuple(_SEARCH_TOOLS),
}

# Tools with special processing that should always be included
_SPECIAL_PROCESSING_TOOLS = [
    "list_merge_request_diffs",  # Has DiffExclusionPolicy
    "gitlab_documentation_search",  # AI-powered search (not covered by MCP)
] + _SEARCH_TOOLS

# Non-GitLab tools that should always be included
_NON_GITLAB_TOOLS = [
    "read_file",
    "read_files",
    "list_dir",
    "find_files",
    "grep",
]

# Generic GitLab API tools
_GENERIC_GITLAB_TOOLS = [
    "gitlab_api_get",
    "gitlab_graphql",
]

# All traditional read-only tools (used when feature flag is disabled)
# This constant is kept for backward compatibility and testing
CHAT_READ_ONLY_TOOLS = (
    _SIMPLE_GITLAB_READ_ONLY_TOOLS + _SPECIAL_PROCESSING_TOOLS + _NON_GITLAB_TOOLS
)


CHAT_GITLAB_MUTATION_TOOLS = [
    "create_merge_request",
    "update_merge_request",
    "create_merge_request_note",
    "create_commit",
    "create_work_item",
    "create_work_item_note",
    "update_work_item",
]


CHAT_MUTATION_TOOLS = [
    "create_file_with_contents",
    "edit_file",
    "mkdir",
]

RUN_COMMAND_TOOLS = ["run_command"]

CHAT_FLOW_TOOLS = ["start_flow"]

CHAT_UTILITY_TOOLS = ["clarification_question"]

# Session context tool for retrieving context from other agent sessions
CHAT_SESSION_CONTEXT_TOOLS = ["get_session_context"]

# Generative-UI tools: the agent composes a declarative ui_tree of catalog
# components. Paving the way only — `render_ui` is registered but intentionally
# NOT offered to the agent this iteration. Tool approval is rendered from the
# trusted backend (see ChatAgent._get_approvals), never model-composed, so the
# model must not be able to compose (or, under prompt injection, fabricate) it.
# The next iteration adds presentational catalog components and re-enables agent
# composition here (`["render_ui"]`), gated behind DUO_CHAT_GENERATIVE_UI.
CHAT_GENUI_TOOLS: list[str] = []

# Web search. The registry offers it only when the session may search, and binding turns it
# into the provider's own search for models that run it.
CHAT_WEB_SEARCH_TOOLS = ["web_search"]


@support_self_hosted_billing(class_schema="legacy")
class Workflow(AbstractWorkflow):
    _stream: bool = True
    _agent: ChatAgent
    _tools_executor: ToolsExecutor
    _tools_override: list[str]
    _tool_selectors_override: Optional[list[ToolSelector]] = None
    _workflow_id: str
    _workflow_type: GLReportingEventContext
    _agent_name_override: Optional[str] = None
    _forced_tool_call: Optional[ForcedToolCall] = None

    # pylint: disable=dangerous-default-value
    @inject
    def __init__(
        self,
        workflow_id: str,
        workflow_metadata: Dict[str, Any],
        workflow_type: GLReportingEventContext,
        mcp_tools: list[contract_pb2.McpTool] = [],
        user: Optional[CloudConnectorUser] = None,
        additional_context: Optional[list[AdditionalContext]] = None,
        approval: Optional[contract_pb2.Approval] = None,
        system_template_override: str | None = None,
        prompt_registry: LocalPromptRegistry = Provide[
            ContainerApplication.pkg_prompts.prompt_registry
        ],
        internal_event_client: InternalEventsClient = Provide[
            ContainerApplication.internal_event.client
        ],
        **kwargs,
    ):
        self._tools_override = kwargs.pop("tools_override", None)
        self._tool_selectors_override = kwargs.pop("tool_selectors_override", None)
        self._agent_name_override = kwargs.pop("agent_name_override", None)
        component_inputs_config = kwargs.pop("component_inputs_config", None)
        kwargs.pop("catalog_items", None)
        self._chat_registry_flow_id: Optional[str] = kwargs.pop(
            "registry_flow_id", None
        )
        self._workflow_id = workflow_id
        self._workflow_type = workflow_type

        if system_template_override and component_inputs_config:
            template_vars = _resolve_additional_context_vars(
                component_inputs_config, additional_context or []
            )
            if template_vars:
                _env = _JinjaEnv(undefined=DebugUndefined)
                system_template_override = _env.from_string(
                    system_template_override
                ).render(**template_vars)

        self.system_template_override = system_template_override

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

        self._tracker = ToolEventTracker(
            flow_id=workflow_id,
            flow_type=workflow_type,
            internal_event_client=self._internal_event_client,
        )

        self._reinlined_session_files: dict[str, Optional[dict[str, Any]]] = {}
        self._forced_tool_call = parse_forced_tool_call(self._additional_context)
        # The envelope is machine addressing rather than user-supplied context, so keep
        # it out of both the prompt and the transcript. Stripped whether or not it
        # parsed: a malformed one is the case that most needs removing, since Rails
        # cannot serialise the category and a persisted one breaks reading the session
        # back.
        self._additional_context = strip_command_context(self._additional_context)
        self._memory_block = _render_memory(self._additional_context)

    @override
    def _registry_flow_id(self) -> Optional[str]:
        """The Flow Registry id of the chat-partial config this workflow runs.

        ``None`` for the default chat and for inline configs, which have no registry identity.
        """
        return self._chat_registry_flow_id

    def _forced_tool_call_message(self, forced: ForcedToolCall) -> AIMessage:
        """An assistant turn carrying the tool call the client chose.

        Append this after the message it answers. Reversed, ChatAgent reads it as a call the user interrupted and
        cancels it before the tools node runs.
        """
        return AIMessage(
            content="",
            id=forced_tool_call_message_id(),
            tool_calls=[
                {
                    "name": forced.name,
                    "args": forced.args,
                    "id": f"call_{uuid4().hex}",
                    "type": "tool_call",
                }
            ],
        )

    def _entry_route(self, state: ChatWorkflowState) -> Routes:
        """Route the first step of a turn.

        A client-forced tool call is seeded into the conversation as an assistant turn, so entry goes straight to the
        tools node and the model never gets to choose which tool runs.
        """
        history: List[BaseMessage] = state["conversation_history"].get(
            self._agent.name, []
        )
        last_message = history[-1] if history else None

        if isinstance(last_message, AIMessage) and last_message.tool_calls:
            return Routes.TOOL_USE

        return Routes.CONTINUE

    def _post_tools_route(self, state: ChatWorkflowState) -> Routes:
        """Route the step after the tools node.

        A call the client forced and that *did the thing* ends the turn there. The model never chose it, so it has
        nothing left to decide, and handing control back costs a turn spent re-deriving what the tool has already done.
        Worse, the transcript does not say the call was the client's -- so the model reads it as its own, and nothing
        but its judgement stops it running the tool a second time. For a ``/flow:`` command that second run is a second
        flow session.

        Anything short of done goes on to the model. A call that failed, and a call that never ran at all, both leave
        the user with no way forward: the turn would end on an error they cannot act on, and retyping the command is
        their only move. The model can at least say what went wrong, and offer to do it itself.
        See ``_turn_completed_a_forced_call``.
        """
        if self._turn_completed_a_forced_call(state):
            return Routes.STOP

        # After the first notice the model gets one more turn to answer without tools.
        budget = state.get("tool_call_budget") or _empty_tool_call_budget()
        if budget["wrap_up_notices"] > 1:
            return Routes.TOOL_CALL_LIMIT

        return Routes.CONTINUE

    async def _run_agent_with_session_files(
        self, state: ChatWorkflowState
    ) -> Dict[str, Any]:
        """Run the agent with the session file images of the latest user message put back.

        A tool approval resumes the turn from a checkpoint, which has stripped them, so the model would otherwise lose
        the image it was asked about once a tool needed approval.
        """
        if not self._workflow_config.get(
            "file_attachments_allowed", False
        ) or self._agent.awaits_user_input(state):
            return await self._agent.run(state)

        history = state.get("conversation_history", {}).get(self._agent.name, [])
        last_human_message_index, latest_human_message = (
            self._last_human_message_with_index(history)
        )
        if last_human_message_index is None or latest_human_message is None:
            return await self._agent.run(state)
        message = await reinline_session_files(
            latest_human_message,
            self._http_client,
            self._workflow_id,
            self._reinlined_session_files,
        )
        if message is latest_human_message:
            return await self._agent.run(state)

        reinlined_history = [
            *history[:last_human_message_index],
            message,
            *history[last_human_message_index + 1 :],
        ]
        result = await self._agent.run(
            cast(
                ChatWorkflowState,
                {
                    **state,
                    "conversation_history": {
                        **state["conversation_history"],
                        self._agent.name: reinlined_history,
                    },
                },
            )
        )
        return self._restore_stripped_message(result, message, latest_human_message)

    def _restore_stripped_message(
        self,
        result: Dict[str, Any],
        reinlined_message: HumanMessage,
        stripped_message: HumanMessage,
    ) -> Dict[str, Any]:
        """Put the stripped message back in a history the agent overwrote, so the channel never holds the image.

        Otherwise the overwritten history differs from the checkpointer's baseline, which forces a full rewrite.
        """
        update = result.get("conversation_history")
        if not isinstance(update, Overwrite):
            return result

        histories = update.value
        restored_history = [
            stripped_message if message is reinlined_message else message
            for message in histories.get(self._agent.name, [])
        ]
        return {
            **result,
            "conversation_history": Overwrite(
                {**histories, self._agent.name: restored_history}
            ),
        }

    async def _run_tools(self, state: ChatWorkflowState) -> list[Any]:
        """Run the requested tool calls, skipping those past the limit ``ChatAgent`` stored for the response."""
        max_tool_calls = state.get("max_tool_calls")
        if max_tool_calls is None:
            return await self._tools_executor.run(state)

        budget = state.get("tool_call_budget") or _empty_tool_call_budget()
        last_message = state["conversation_history"][self._agent.name][-1]
        # Malformed calls never run, so the limit does not count them. A response with only malformed calls
        # is not a wrap-up notice either, so the recursion limit ends that loop.
        requested = len(getattr(last_message, "tool_calls", []))

        skipped = max(requested - max_tool_calls, 0)
        # The user message budget set the limit when it allows no more than the stored one.
        over_user_message_limit = (
            skipped > 0 and max_tool_calls >= remaining_tool_calls(budget)
        )
        if skipped:
            logger.warning(
                "Skipping chat tool calls over the limit",
                workflow_id=self._workflow_id,
                requested=requested,
                limit=max_tool_calls,
                used_this_user_message=budget["used"],
                user_message_limit_reached=over_user_message_limit,
            )

        responses = await self._tools_executor.run(
            state,
            max_tool_calls=max_tool_calls,
            skipped_tool_call_notice=(
                TOOL_CALL_WRAP_UP_NOTICE if over_user_message_limit else None
            ),
        )

        if over_user_message_limit and budget["wrap_up_notices"] == 0:
            duo_workflow_metrics.count_chat_tool_call_budget_exhausted(
                flow_type=self._workflow_type.value
            )
            self._log_tool_call_budget_exhausted(state)
        return [
            *responses,
            Command(
                update={
                    "tool_call_budget": ToolCallBudget(
                        used=budget["used"] + requested - skipped,
                        wrap_up_notices=budget["wrap_up_notices"]
                        + int(over_user_message_limit),
                    )
                }
            ),
        ]

    def _log_tool_call_budget_exhausted(self, state: ChatWorkflowState) -> None:
        """Emit the security event for a user request that ran out of its tool call budget."""
        entity_type, entity = (
            ("Project", state.get("project"))
            if state.get("project")
            else ("Namespace", state.get("namespace"))
        )
        logger.warning(
            "Chat tool call budget exhausted",
            event_type="security.rate_limit.block",
            author_id=self._user.global_user_id,
            entity_id=entity["id"] if entity else None,
            entity_type=entity_type if entity else None,
            workflow_id=self._workflow_id,
            details={"outcome": "failure", "reason": "rate_limited"},
            gitlab={
                "control_name": "chat_tool_call_budget",
                "control_type": "rate_limit",
                "threshold": MAX_TOOL_CALLS_PER_USER_MESSAGE,
            },
        )

    def _tool_call_limit_reached(self, state: ChatWorkflowState) -> dict[str, Any]:
        """End the turn with a reply asking the user to continue."""
        if state["status"] == WorkflowStatusEnum.ERROR:
            return {}

        budget = state.get("tool_call_budget") or _empty_tool_call_budget()
        logger.warning(
            "Ending chat turn at the tool call limit",
            workflow_id=self._workflow_id,
            used_this_user_message=budget["used"],
        )
        message_id = f"tool-call-limit-{uuid4()!s}"
        return {
            "conversation_history": {
                self._agent.name: [
                    AIMessage(content=TOOL_CALL_LIMIT_REACHED_REPLY, id=message_id)
                ]
            },
            "ui_chat_log": [
                UiChatLog(
                    message_type=MessageTypeEnum.AGENT,
                    message_sub_type=None,
                    content=TOOL_CALL_LIMIT_REACHED_REPLY,
                    timestamp=datetime.now(timezone.utc).isoformat(),
                    status=ToolStatus.SUCCESS,
                    correlation_id=None,
                    tool_info=None,
                    additional_context=None,
                    message_id=message_id,
                )
            ],
            "status": WorkflowStatusEnum.INPUT_REQUIRED,
        }

    def _turn_completed_a_forced_call(self, state: ChatWorkflowState) -> bool:
        """Whether the tool results just written answer a call the client chose, and that call succeeded.

        Answered from the assistant turn the tools node ran, not from ``self._forced_tool_call``: that is scoped to the
        session and says only that *some* turn carried a command. Routing on it would make every later turn in a
        session that began with one skip the model too.

        "Succeeded" is read off the chat log rather than the tool results, because the transcript cannot tell the two
        apart: ``ToolsExecutor._process_response`` wraps a handler's error string in a bare ``ToolMessage``, which
        defaults to ``status="success"``. The card is where the distinction survives -- every failure handler builds one
        with ``ToolStatus.FAILURE`` -- and it is also what the user is actually looking at. Matched on ``message_id``,
        which ``_create_tool_ui_chat_log`` sets to the tool call's id, so the log accumulating across turns cannot make
        an earlier card answer for this one.

        Two cases produce no card at all and so fall through to the model. A tool missing from the session's toolset:
        ``ToolsExecutor`` answers an unknown tool with "Tool ... not found" and moves on *before* building a chat log
        entry, reachable in production when a governance deny rule strips the tool. And a tool whose
        ``format_display_message`` renders empty, since ``_create_tool_ui_chat_log`` returns ``None`` rather than an
        empty card. Neither left anything on screen, which is the same position a failure leaves the user in, so both
        take the same route.
        """
        history: List[BaseMessage] = state["conversation_history"].get(
            self._agent.name, []
        )
        answered = next(
            (
                message
                for message in reversed(history)
                if isinstance(message, AIMessage)
            ),
            None,
        )

        if answered is None or not is_forced_tool_call_message(answered):
            return False

        succeeded = {
            entry.get("message_id")
            for entry in state.get("ui_chat_log", [])
            if entry.get("status") == ToolStatus.SUCCESS
        }

        return bool(answered.tool_calls) and all(
            call.get("id") in succeeded for call in answered.tool_calls
        )

    def _forced_call_complete(self, state: ChatWorkflowState) -> dict[str, Any]:
        """End a turn the client dispatched, leaving the reply to the tool's own card.

        The tools node has already written what the user sees -- for ``start_flow``, an entry naming the flow and
        linking the new session -- so a templated sentence on top of it would only say the same thing twice.

        The status is why this is a node and not an edge to ``END``. Ending a chat turn means leaving
        ``INPUT_REQUIRED`` behind, and ``ChatAgent._build_response`` is otherwise the only thing that writes it.
        Skipping the agent without it strands the checkpoint on ``CREATED`` (a fresh thread) or ``RUNNING`` (a resumed
        one), neither of which maps to a Rails status event, so the session stays ``running`` until the stuck-workflow
        reaper fails it.

        A terminal status is left alone. No turn can arrive here already failed today: every turn enters at
        ``NOT_STARTED`` (a fresh thread) or ``EXECUTION`` (``get_graph_input`` sets it on a resumed one), and
        ``ToolsExecutor.run`` only writes ``ERROR`` when a tool result carries a ``status`` key, which none of its
        handlers set. The guard is for the day one does: overwriting ``ERROR`` with ``INPUT_REQUIRED`` would report a
        failed command to Rails as a turn waiting on the user, and the failure would never surface. One comparison is a
        cheaper way to hold that than a docstring promising the call never happens.
        """
        if state["status"] == WorkflowStatusEnum.ERROR:
            return {}

        return {"status": WorkflowStatusEnum.INPUT_REQUIRED}

    def _are_tools_called(self, state: ChatWorkflowState) -> Routes:
        if state["status"] in [WorkflowStatusEnum.CANCELLED, WorkflowStatusEnum.ERROR]:
            return Routes.STOP

        if state["status"] == WorkflowStatusEnum.TOOL_CALL_APPROVAL_REQUIRED:
            return Routes.STOP

        history: List[BaseMessage] = state["conversation_history"][self._agent.name]
        last_message = history[-1]
        if not isinstance(last_message, AIMessage):
            return Routes.STOP

        if len(last_message.tool_calls) > 0 or len(last_message.invalid_tool_calls) > 0:
            return Routes.TOOL_USE

        return Routes.STOP

    def _turn_context(
        self,
    ) -> tuple[Optional[list[AdditionalContext]], list[Attachment], Optional[str]]:
        """Split this turn's additional context into prompt context and attachments.

        Attachments must not travel on inside the additional-context list: that
        list is rendered verbatim into the prompt by the additional-context
        partial and is echoed back to the client on every ``UiChatLog``, either
        of which would turn a base64 payload into prose.

        Returns:
            The context to keep rendering, the turn's attachments, and the reason
            the attachments were rejected (``None`` when they were fine). When the
            turn carries no attachments the context is handed back untouched
            (``None`` included), so the overwhelmingly common path is unchanged.

        A bad attachment rejects the *files*, never the session. Raising here
        would reach ``_handle_compile_and_run_exception``, which sets
        ``WorkflowStatusEnum.ERROR``; that maps to ``FAILED`` and drives a
        ``drop`` event, so Rails would move the whole conversation to ``failed``
        and the user could not fix the file and resend on the same session. A
        thread is far too much to lose over picking an oversized PNG. The turn
        goes ahead without the files instead, and both the user and the model
        are told they are missing (see ``_attachments_rejected_log`` and
        :func:`attachment_rejection_block`).

        Attachments this workflow does not allow are the exception and do raise:
        that is a policy violation rather than a bad file, so the whole turn is
        refused. ``AttachmentsNotAllowedError`` is a ``NotifiableException``, so
        the user is shown why.
        """
        if not self._workflow_config.get("file_attachments_allowed", False):
            _, dropped = partition_attachment_envelopes(self._additional_context)
            if dropped:
                raise AttachmentsNotAllowedError(
                    "File attachments are not allowed for this session."
                )

        try:
            remaining, attachments = split_attachment_envelopes(
                self._additional_context
            )
        except ValueError as exc:
            # Still strip the envelopes: they are unusable, and leaving one in
            # the list would render its base64 into the prompt.
            kept, _ = partition_attachment_envelopes(self._additional_context)
            return kept or None, [], str(exc)

        if not attachments:
            return self._additional_context, [], None

        # Normalise an emptied list back to None so an attachments-only turn
        # looks like a turn that never carried additional context at all.
        return remaining or None, attachments, None

    async def _resolve_attachments(self) -> None:
        """Inline the session files this turn references, for a turn that builds a user message.

        Skipped when the session does not allow attachments: ``_turn_context`` refuses the turn anyway, and
        the user's files should not be read first.
        """
        if not self._workflow_config.get("file_attachments_allowed", False):
            return

        self._additional_context = await resolve_attachment_envelopes(
            self._additional_context, self._http_client, self._workflow_id
        )

    def get_workflow_state(self, goal: str) -> ChatWorkflowState:
        additional_context, attachments, rejection = self._turn_context()

        references = with_attachment_references(additional_context, attachments)

        initial_ui_chat_log = UiChatLog(
            message_sub_type=None,
            message_type=MessageTypeEnum.USER,
            content=goal,
            message_id=f"user-{uuid4()!s}",
            timestamp=datetime.now(timezone.utc).isoformat(),
            status=ToolStatus.SUCCESS,
            correlation_id=None,
            tool_info=None,
            additional_context=references,
        )

        conversation_history: List[BaseMessage] = []

        conversation_history.append(
            assemble_user_message(
                goal,
                _without_memory(additional_context),
                self._attachment_blocks(attachments, rejection),
                session_file_records(attachments),
            ),
        )

        if self._forced_tool_call:
            conversation_history.append(
                self._forced_tool_call_message(self._forced_tool_call)
            )

        ui_chat_log: list[UiChatLog] = []
        if not self._user_entry_would_be_blank(goal, attachments, rejection):
            ui_chat_log.append(initial_ui_chat_log)
        if rejection:
            ui_chat_log.append(self._attachments_rejected_log(rejection, None))
        ui_chat_log.extend(self._model_boundary_note_log(None))

        return ChatWorkflowState(
            # `plan` has a reducer that merges updates, so a fresh start asks for a reset to clear any stored plan.
            plan={"steps": [], "reset": True},
            status=WorkflowStatusEnum.NOT_STARTED,
            conversation_history={self._agent.name: conversation_history},
            ui_chat_log=ui_chat_log,
            last_human_input=None,
            goal=goal,
            project=self._project,
            namespace=self._namespace,
            approval=None,
            preapproved_tools=self._preapproved_tools or [],
            denied_tools=self._denied_tools or [],
            tool_call_budget=_empty_tool_call_budget(),
        )

    async def get_graph_input(
        self, goal: str, status_event: str, checkpoint_tuple: Any
    ) -> Any:
        if goal == "":
            logger.info(
                f"Received empty goal with status_event: {status_event} from frontend."
            )

        match status_event:
            case WorkflowStatusEventEnum.START:
                await self._resolve_attachments()
                return self.get_workflow_state(goal)

            case _ if checkpoint_tuple is None:
                # Every branch below returns a `Command(goto=...)`, which LangGraph can
                # only apply to a thread that already has state. With no checkpoint it
                # takes the Command as the initial input and fails serialising it, so
                # start fresh instead — the same fallback the agent platform flows use.
                logger.info(
                    "No saved checkpoint to continue from; starting the graph fresh",
                    workflow_id=self._workflow_id,
                    status_event=str(status_event),
                )
                await self._resolve_attachments()
                return self.get_workflow_state(goal)

            case _:
                decision = self._approval and self._approval.WhichOneof("user_decision")
                # A decision turn builds no user message, so there is nothing for
                # an attachment to ride on. Drop the envelopes without parsing
                # them: validating a payload we are about to discard would let a
                # malformed file fail an approval the user already gave.
                additional_context: Optional[list[AdditionalContext]]
                attachments: list[Attachment]
                dropped: list[AdditionalContext]
                rejection: Optional[str]
                if decision in ("approval", "rejection"):
                    kept, dropped = partition_attachment_envelopes(
                        self._additional_context
                    )
                    additional_context = kept or None
                    attachments = []
                    rejection = None
                else:
                    await self._resolve_attachments()
                    additional_context, attachments, rejection = self._turn_context()
                    dropped = []

                state_update: dict[str, Any] = {
                    "status": WorkflowStatusEnum.EXECUTION,
                    "preapproved_tools": self._preapproved_tools or [],
                    "denied_tools": self._denied_tools or [],
                }
                next_step = "agent"
                new_chat_message = goal
                # Attachments ride a plain user turn only. The approval and
                # rejection branches below build no HumanMessage for them to
                # attach to, so anything sent with those is dropped.
                sent_attachments: list[Attachment] = []

                match decision:
                    case "approval":
                        next_step = "run_tools"
                        self._track_tool_approval_resolved(
                            EventPropertyEnum.WORKFLOW_TOOL_APPROVAL_APPROVAL
                        )
                        self._record_approved_tool_sources(checkpoint_tuple)
                    case "rejection":
                        new_chat_message = self._approval.rejection.message  # type: ignore
                        state_update["approval"] = ApprovalStateRejection(
                            message=new_chat_message
                        )
                        # Rejection with feedback matches v1's MODIFY semantics.
                        self._track_tool_approval_resolved(
                            EventPropertyEnum.WORKFLOW_TOOL_APPROVAL_MODIFICATION
                            if new_chat_message and new_chat_message != "null"
                            else EventPropertyEnum.WORKFLOW_TOOL_APPROVAL_REJECTION
                        )
                    case _:
                        # A turn carrying only attachments still has something to
                        # say, so an empty goal is no longer reason to skip it.
                        # A rejection counts too: the user sent files and is owed
                        # an answer about them, even if it is only "those failed".
                        # So does a forced tool call: the client chose it.
                        if goal or attachments or rejection or self._forced_tool_call:
                            sent_attachments = attachments
                            new_messages: List[BaseMessage] = [
                                assemble_user_message(
                                    goal,
                                    _without_memory(additional_context),
                                    self._attachment_blocks(attachments, rejection),
                                    session_file_records(attachments),
                                )
                            ]

                            if self._forced_tool_call:
                                new_messages.append(
                                    self._forced_tool_call_message(
                                        self._forced_tool_call
                                    )
                                )
                                next_step = "run_tools"

                            state_update["conversation_history"] = {
                                self._agent.name: new_messages
                            }
                            state_update["tool_call_budget"] = _empty_tool_call_budget()
                            # A forced call skips ChatAgent, so it must not inherit the last response's limit.
                            state_update["max_tool_calls"] = None

                discarded_log: list[UiChatLog] = []
                if dropped:
                    logger.warning(
                        "Discarding attachments sent alongside a tool approval decision",
                        workflow_id=self._workflow_id,
                        count=len(dropped),
                    )
                    # A server-side log alone would let "reject this, use this
                    # screenshot instead" read as though the model had seen the
                    # screenshot. Tell the user in the transcript instead.
                    discarded_log.append(
                        self._attachments_discarded_log(len(dropped), checkpoint_tuple)
                    )
                if rejection:
                    discarded_log.append(
                        self._attachments_rejected_log(rejection, checkpoint_tuple)
                    )

                # `sent_attachments`, not `attachments`: a decision turn discards
                # them, and a reference to a file the model never saw would be a lie.
                references = with_attachment_references(
                    additional_context, sent_attachments
                )
                has_message = bool(new_chat_message and new_chat_message != "null")

                if (
                    sent_attachments or rejection or has_message
                ) and not self._user_entry_would_be_blank(
                    new_chat_message, sent_attachments, rejection
                ):
                    new_message_chat_log = UiChatLog(
                        message_type=MessageTypeEnum.USER,
                        message_sub_type=None,
                        content=new_chat_message,
                        message_id=f"user-{uuid4()!s}",
                        timestamp=datetime.now(timezone.utc).isoformat(),
                        status=ToolStatus.SUCCESS,
                        correlation_id=None,
                        tool_info=None,
                        additional_context=references,
                        parent_ts=self._turn_parent_ts(checkpoint_tuple),
                    )
                    state_update["ui_chat_log"] = [new_message_chat_log]

                if discarded_log:
                    state_update["ui_chat_log"] = (
                        state_update.get("ui_chat_log", []) + discarded_log
                    )

                # Only a new user turn gets the note: a decision or a reconnect carries on the answer it already headed.
                if "conversation_history" in state_update and (
                    note_log := self._model_boundary_note_log(checkpoint_tuple)
                ):
                    state_update["ui_chat_log"] = (
                        state_update.get("ui_chat_log", []) + note_log
                    )

                return Command(goto=next_step, update=state_update)

    @staticmethod
    def _last_human_message_with_index(
        history: List[BaseMessage],
    ) -> tuple[int, HumanMessage] | tuple[None, None]:
        """The index of the latest user message in *history* and the message, or ``(None, None)`` if it has none."""
        for index in range(len(history) - 1, -1, -1):
            message = history[index]
            if isinstance(message, HumanMessage):
                return index, message
        return None, None

    @staticmethod
    def _attachment_blocks(
        attachments: list[Attachment], rejection: Optional[str]
    ) -> list[dict[str, Any]]:
        """Content blocks for this turn's files, or the note that they were rejected."""
        if rejection:
            return [attachment_rejection_block(rejection)]
        return attachment_content_blocks(attachments)

    @staticmethod
    def _user_entry_would_be_blank(
        goal: str,
        attachments: list[Attachment],
        rejection: Optional[str],
    ) -> bool:
        """Whether a user entry for this turn would render as an empty bubble.

        A turn whose files were all rejected has no text and nothing left to name, so the entry renders as a blank
        bubble -- the gap review found on the success path, arriving by another route. The notice that follows says
        what failed, so it can carry the turn on its own.

        Only what the *user* contributed counts: the message and the files that survived. Deliberately not the rest of
        ``additional_context``, which is where an earlier version of this went wrong. Ambient context rides along on
        every turn -- the CLI sends ``os_information``, ``agent_user_environment`` and ``user_rule`` each time, the web
        client sends the current page -- so treating any of it as "something worth showing" means the entry is never
        suppressed in practice and the blank bubble comes straight back. None of it is something the user sent.

        Only applies when there is a rejection to explain: an empty turn with no attachments at all is a different
        question and keeps its existing entry.
        """
        return bool(rejection) and not goal and not attachments

    def _attachments_rejected_log(
        self, reason: str, checkpoint_tuple: Optional[GitLabCheckpoint]
    ) -> UiChatLog:
        """Transcript notice that this turn's files failed validation.

        Deliberately not an exception. Raising would fail the session rather than the files, and the user would lose the
        thread over an oversized image.
        """
        return UiChatLog(
            message_type=MessageTypeEnum.AGENT,
            message_sub_type=None,
            content=f"Your files could not be attached: {reason}",
            message_id=f"attachments-rejected-{uuid4()!s}",
            timestamp=datetime.now(timezone.utc).isoformat(),
            status=ToolStatus.FAILURE,
            correlation_id=None,
            tool_info=None,
            additional_context=None,
            parent_ts=self._turn_parent_ts(checkpoint_tuple),
        )

    def _attachments_discarded_log(
        self, count: int, checkpoint_tuple: Optional[GitLabCheckpoint]
    ) -> UiChatLog:
        """Transcript notice that a decision turn's attachments were not delivered."""
        noun = "file" if count == 1 else "files"
        return UiChatLog(
            message_type=MessageTypeEnum.AGENT,
            message_sub_type=None,
            content=(
                f"{count} attached {noun} could not be sent, because a tool "
                "approval or rejection carries no message. Send the "
                f"{noun} again with your next message."
            ),
            message_id=f"attachments-discarded-{uuid4()!s}",
            timestamp=datetime.now(timezone.utc).isoformat(),
            status=ToolStatus.FAILURE,
            correlation_id=None,
            tool_info=None,
            additional_context=None,
            parent_ts=self._turn_parent_ts(checkpoint_tuple),
        )

    def _model_boundary_note_log(
        self, checkpoint_tuple: Optional[GitLabCheckpoint]
    ) -> list[UiChatLog]:
        """The note that says what ran and why, when the model boundary changed what ran for this call.

        It is in the chat log only, never in the conversation the model sees, and it comes before the answer.
        """
        note = model_boundary_note_ctx.get()
        # A forced tool call ends the turn without the agent, so no model answers it.
        if not note or self._forced_tool_call:
            return []
        return [
            UiChatLog(
                message_type=MessageTypeEnum.AGENT,
                message_sub_type=MODEL_BOUNDARY_NOTE_SUB_TYPE,
                content=note,
                message_id=f"model-boundary-note-{uuid4()!s}",
                timestamp=datetime.now(timezone.utc).isoformat(),
                status=ToolStatus.SUCCESS,
                correlation_id=None,
                tool_info=None,
                additional_context=None,
                parent_ts=self._turn_parent_ts(checkpoint_tuple),
            )
        ]

    def _turn_parent_ts(
        self, checkpoint_tuple: Optional[GitLabCheckpoint]
    ) -> Optional[str]:
        """Checkpoint this turn continues/forks from.

        Stamped on the user message so a client can retry the turn.
        """

        # If the frontend sends a specific thread_ts to resume from
        # retrying/selecting a branch, we mark that as the parent in the response.
        resume_checkpoint_ts = self._resolve_resume_checkpoint_ts()
        if resume_checkpoint_ts:
            return resume_checkpoint_ts

        return (checkpoint_tuple or {}).get("threadTs")

    def _record_approved_tool_sources(self, checkpoint_tuple: Any) -> None:
        """Attribute an approval source to the tool calls the user just approved.

        Only the calls persisted in ``tool_call_approval_requested`` (those that needed a
        fresh decision) are attributed with the client's source, leaving pre-approved /
        session-reused calls in the same mixed batch untouched. Those replay the source
        persisted in ``tool_call_skip_sources`` (see ``Toolset.replay_skip_source``). Without the
        requested field every call is attributed; without the skip sources those calls stay unattributed
        (https://gitlab.com/gitlab-org/modelops/applied-ml/code-suggestions/ai-assist/-/issues/2938).

        Best-effort: any failure here (corrupt checkpoint payload, unexpected state shape)
        is logged and swallowed rather than disturbing the already-decided approval flow.
        """
        if checkpoint_tuple is None or self._approval is None:
            return
        if not isinstance(checkpoint_tuple, Mapping):
            return

        try:
            approved = getattr(self._approval, "approval", None)
            source, policy_ref = resolve_approval_attribution(approved)

            # Despite the name, `checkpoint_tuple` is a GitLabCheckpoint dict (the raw
            # latest_checkpoint/first_checkpoint cached in workflow_config), not a
            # LangGraph CheckpointTuple, so decode it before reading channel_values.
            decoded_checkpoint = decode_gitlab_checkpoint_payload(checkpoint_tuple)
            channel_values = decoded_checkpoint.get("channel_values") or {}
            histories = channel_values.get("conversation_history") or {}
            messages = histories.get(self._agent.name) or []
            last_message = messages[-1] if messages else None
            if not isinstance(last_message, AIMessage):
                return

            tool_calls = getattr(last_message, "tool_calls", []) or []
            requested_ids = channel_values.get("tool_call_approval_requested") or []
            # Ids that are not on the message cannot have been prompted for; with none
            # left every call is attributed, as for a checkpoint predating the field.
            decided_ids = [
                tool_call.get("id")
                for tool_call in tool_calls
                if isinstance(requested_ids, list)
                and tool_call.get("id") in requested_ids
            ]
            skip_sources = channel_values.get("tool_call_skip_sources") or {}
            policy_denials = channel_values.get("tool_call_policy_denials") or {}
            for tool_call in tool_calls:
                tool_call_id = tool_call.get("id")
                if isinstance(policy_denials, dict) and tool_call_id in policy_denials:
                    record_tool_call_policy_verdict(
                        tool_call_id,
                        tool_call.get("name", ""),
                        ToolCallVerdict("deny", str(policy_denials[tool_call_id])),
                    )
                    continue
                if decided_ids and tool_call_id not in decided_ids:
                    self._agent.toolset.replay_skip_source(
                        tool_call, skip_sources, self._preapproved_tools or []
                    )
                    continue
                record_approval_source(tool_call_id, source)
                record_approval_policy_ref(tool_call_id, policy_ref)
        except Exception:  # pylint: disable=broad-exception-caught
            self.log.warning(
                "Failed to record approval sources for approved tool calls; "
                "their ToolInvokedEvents will carry approval_source: null",
                exc_info=True,
            )
            return

    def _track_tool_approval_resolved(self, outcome: EventPropertyEnum) -> None:
        """Track that a pending tool approval was resolved."""
        self._tracker.track_tool_governance_event(
            EventEnum.WORKFLOW_TOOL_APPROVAL_RESOLVED,
            outcome=outcome.value,
        )

    def _compile(
        self,
        goal: str,
        tools_registry: ToolsRegistry,
        checkpointer: BaseCheckpointSaver,
    ):
        self.log.info(
            "ChatWorkflow._compile: Starting chat workflow compilation",
            workflow_id=self._workflow_id,
        )

        self._goal = goal
        graph = StateGraph(ChatWorkflowState)

        if self._tool_selectors_override is not None:
            # A tools: component gets only the tools its selectors name. `tools` is what the author listed, as
            # for toolset:, so the web search check below still holds when the user's toggle is off.
            tools = [
                name
                for selector in self._tool_selectors_override
                if selector.server == "gitlab"
                for name in selector.names
            ]
            agents_toolset = tools_registry.toolset(
                tools_registry.select_tools(self._tool_selectors_override)
            )
        else:
            if self._tools_override is not None:
                tools = self._tools_override
            else:
                tools = self._get_tools()
            agents_toolset = tools_registry.toolset(
                tools + tools_registry.mcp_tool_names()
            )

        # An agent that doesn't list the tool has no web search at all, so the prompt mustn't
        # suggest the user's toggle would turn it on.
        web_search_enabled, web_search_allowed_for_group = (
            self._web_search_settings()
            if CHAT_WEB_SEARCH_TOOLS[0] in tools
            else (False, False)
        )

        self._agent: ChatAgent = create_agent(
            user=self._user,
            tools_registry=tools_registry,
            internal_event_category=__name__,
            tools=agents_toolset,
            prompt_registry=self._prompt_registry,
            workflow_id=self._workflow_id,
            workflow_type=self._workflow_type,
            system_template_override=self.system_template_override,
            memory_block=self._memory_block,
            agent_name_override=self._agent_name_override,
            compaction=CompactionConfig(trim_threshold=0.7),
            web_search_enabled=web_search_enabled,
            web_search_allowed_for_group=web_search_allowed_for_group,
            tracker=self._tracker,
            allow_agent_to_request_user=self._workflow_config.get(
                "allow_agent_to_request_user", True
            ),
        )

        self._tools_executor = ToolsExecutor(
            tools_agent_name=self._agent.name,
            toolset=agents_toolset,
            workflow_id=self._workflow_id,
            workflow_type=self._workflow_type,
            skip_agent_msg=True,
        )

        graph.add_node("agent", self._run_agent_with_session_files)
        graph.add_node("run_tools", self._run_tools)
        graph.add_node("forced_call_complete", self._forced_call_complete)
        graph.add_node("tool_call_limit_reached", self._tool_call_limit_reached)

        graph.set_conditional_entry_point(
            self._entry_route,
            {
                Routes.TOOL_USE: "run_tools",
                Routes.CONTINUE: "agent",
            },
        )

        graph.add_conditional_edges(
            "agent",
            self._are_tools_called,
            {
                Routes.TOOL_USE: "run_tools",
                Routes.STOP: END,
            },
        )
        graph.add_conditional_edges(
            "run_tools",
            self._post_tools_route,
            {
                Routes.CONTINUE: "agent",
                Routes.STOP: "forced_call_complete",
                Routes.TOOL_CALL_LIMIT: "tool_call_limit_reached",
            },
        )
        graph.add_edge("forced_call_complete", END)
        graph.add_edge("tool_call_limit_reached", END)

        return graph.compile(checkpointer=checkpointer)

    def _web_search_settings(self) -> tuple[bool, bool]:
        """The per-conversation opt-in and the top-level group's grant, both off by default."""
        return (
            self._workflow_config.get("web_search_enabled", False),
            self._workflow_config.get("web_search_allowed_for_group", False),
        )

    def _get_tools(self) -> list[str]:
        # Evaluate feature flag at runtime to determine which read-only tools to use
        if is_feature_enabled(FeatureFlag.USE_GENERIC_GITLAB_API_TOOLS):
            # Use generic tools instead of simple read-only tools
            read_only_tools = (
                _SPECIAL_PROCESSING_TOOLS + _NON_GITLAB_TOOLS + _GENERIC_GITLAB_TOOLS
            )
        else:
            # Use all traditional tools
            read_only_tools = (
                _SIMPLE_GITLAB_READ_ONLY_TOOLS
                + _SPECIAL_PROCESSING_TOOLS
                + _NON_GITLAB_TOOLS
            )

        # Custom AI Catalog flows are enabled per project rather than by the
        # foundational-flow settings, so start_flow stays available however
        # those are narrowed. The tool's own schema drops the members that are
        # not enabled.
        flow_tools = CHAT_FLOW_TOOLS

        utility_tools = (
            CHAT_UTILITY_TOOLS
            if is_feature_enabled(FeatureFlag.DUO_CHAT_CLARIFICATION_QUESTION_TOOL)
            else []
        )

        genui_tools = (
            CHAT_GENUI_TOOLS
            if is_feature_enabled(FeatureFlag.DUO_CHAT_GENERATIVE_UI)
            else []
        )

        available_tools = (
            read_only_tools
            + CHAT_WEB_SEARCH_TOOLS
            + CHAT_MUTATION_TOOLS
            + RUN_COMMAND_TOOLS
            + CHAT_GITLAB_MUTATION_TOOLS
            + flow_tools
            + utility_tools
            + CHAT_SESSION_CONTEXT_TOOLS
            + genui_tools
        )

        replaced_tools = self._native_tools_replaced_by_mcp()
        return [tool for tool in available_tools if tool not in replaced_tools]

    def _native_tools_replaced_by_mcp(self) -> set[str]:
        """Native tools superseded by a GitLab MCP server tool available in this session.

        Rails lists the GitLab MCP server tools it enables in the ``x-gitlab-enabled-mcp-server-tools`` header whenever
        the ``mcp_client`` flag is on, but the tools only reach the agent when the root namespace allows MCP tools.
        Without that check the native tools are dropped with no MCP replacement, leaving the agent without the
        capability altogether.
        """
        if not self._mcp_enabled():
            return set()

        enabled_mcp_server_tools = get_enabled_mcp_server_tools()

        return {
            native_tool
            for mcp_tool, native_tools in NATIVE_TOOLS_REPLACED_BY_MCP_SERVER_TOOLS.items()
            if mcp_tool in enabled_mcp_server_tools
            for native_tool in native_tools
        }

    @override
    async def _handle_compile_and_run_exception(
        self,
        e: BaseException,
        compiled_graph: Any,
        graph_config: Any,
    ) -> NoReturn:
        if isinstance(e, GraphRecursionError):
            e = NotifiableException(
                "The workflow reached its maximum step limit and could not complete. "
                "Please try again with a more focused goal, or break the task into smaller steps."
            )
        await super()._handle_compile_and_run_exception(e, compiled_graph, graph_config)

    async def _handle_workflow_failure(
        self, error: BaseException, compiled_graph: Any, graph_config: Any
    ):
        extra = {"workflow_id": self._workflow_id, "source": __name__}
        # The halt's unapproved tool names travel in internal_detail; without this
        # the chat logs hold no record of which tools halted the run, unlike the
        # software-development and v1 handlers.
        if isinstance(error, NotifiableAgentException) and error.internal_detail:
            extra["internal_detail"] = error.internal_detail
        log_workflow_failure(error, extra=extra)

    @override
    def _support_namespace_level_workflow(self) -> bool:
        return True

    @override
    def _resolve_resume_checkpoint_ts(self) -> Optional[str]:
        """Honour the client's requested checkpoint: chat feeds the graph a state dict, never ``Command(resume=)``, so
        LangGraph forks the pinned checkpoint as documented."""
        return self._resume_checkpoint_ts
