from dataclasses import dataclass, field
from datetime import datetime, timezone
from http import HTTPStatus
from itertools import takewhile
from typing import (
    Any,
    Callable,
    ClassVar,
    Literal,
    Mapping,
    NamedTuple,
    Optional,
    Sequence,
    Type,
    cast,
)
from uuid import uuid4

import structlog
from anthropic import APIStatusError as AnthropicAPIStatusError
from langchain_core.exceptions import ContextOverflowError
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langgraph.runtime import Runtime
from openai import APIStatusError as OpenAIAPIStatusError
from pydantic import ConfigDict, Field, ValidationError

from ai_gateway.models.v2._model_compat import model_supports_vision
from ai_gateway.prompts import Prompt
from ai_gateway.prompts.config.template import INBOUND_MESSAGES_VARIABLE
from ai_gateway.response_schemas.base import BaseAgentOutput
from ai_gateway.structured_logging import can_log_request_data
from duo_workflow_service.agent_platform.core.inbox import (
    Claimant,
    InboxItem,
    InternalDirective,
    Notice,
    RunInbox,
    TextPart,
    User,
    current_task_id,
    uses_inbox,
)
from duo_workflow_service.agent_platform.core.inbox.view import (
    InboundMessagesView,
    MessageView,
    inbound_messages_view,
)
from duo_workflow_service.agent_platform.node_naming import component_name_from_node
from duo_workflow_service.agent_platform.utils.tool_event_tracker import (
    WorkflowEventTracker,
)
from duo_workflow_service.agent_platform.v1.components.agent.framework_messages import (
    CONTINUE_MESSAGE,
    FRAMEWORK_WRITTEN_KWARG,
    ITERATION_WARNING_MESSAGE,
    MAX_CYCLES_REACHED_MESSAGE,
    TRUNCATION_RECOVERY_MESSAGE,
)
from duo_workflow_service.agent_platform.v1.components.agent.nodes._base import (
    BaseAgentComponentNode,
)
from duo_workflow_service.agent_platform.v1.components.agent.nodes._recovery import (
    RECOVERED_STATUS,
    InterruptedCallSettler,
    is_recovering,
)
from duo_workflow_service.agent_platform.v1.components.agent.nodes._session import (
    DEFAULT_SESSION_ID_KEY,
)
from duo_workflow_service.agent_platform.v1.components.agent.outcome import (
    SubagentOutcome,
)
from duo_workflow_service.agent_platform.v1.components.agent.ui_log import (
    UILogEventsAgent,
    UILogWriterAgentTools,
    build_server_tool_ui_entries,
    final_answer_ui_entries_key,
    log_discarded_server_tool_turn,
    log_server_tool_turn,
    serialize_server_tool_ui_entries,
)
from duo_workflow_service.agent_platform.v1.state import (
    FlowState,
    FlowStateKeys,
    IOKey,
    RuntimeIOKey,
    get_vars_from_state,
    merge_nested_dict,
)
from duo_workflow_service.agent_platform.v1.state.base import BaseIOKey
from duo_workflow_service.agent_platform.v1.ui_log import UIHistory
from duo_workflow_service.audit_events.web_tools import capture_native_web_calls
from duo_workflow_service.checkpointer.write_mode import (
    compaction_ui_chat_log_update,
)
from duo_workflow_service.conversation.history_optimizer.optimizers.compaction import (
    COMPACTION_CONTINUE_MESSAGE,
)
from duo_workflow_service.conversation.history_optimizer.pipeline import (
    HistoryOptimizerPipeline,
)
from duo_workflow_service.conversation.history_optimizer.schema import (
    OptimizationResult,
)
from duo_workflow_service.conversation.trimmer import restore_message_consistency
from duo_workflow_service.entities.image_blocks import (
    IMAGE_REJECTED_UI_MESSAGE,
    IMAGE_SUPPORT_HELP_ANCHOR,
    IMAGE_SUPPORT_HELP_PATH,
    ImageLimitKind,
    ImageScope,
    image_limit_kind,
    image_rejection_note,
    without_image_payloads,
)
from duo_workflow_service.entities.message_ingestion import (
    document_text_block,
    non_blank_text_block,
)
from duo_workflow_service.entities.native_web_history import to_history, was_secured
from duo_workflow_service.entities.state import MessageTypeEnum, ToolStatus, UiChatLog
from duo_workflow_service.errors.error_handler import (
    ModelError,
    ModelErrorHandler,
    ModelErrorType,
)
from duo_workflow_service.errors.typing import ModelRefusalError
from duo_workflow_service.gitlab.help_links import help_page_url
from duo_workflow_service.monitoring import duo_workflow_metrics
from duo_workflow_service.tools.web_search import next_call_unbilled
from duo_workflow_service.tracking.langsmith_tags import tag_current_run
from lib.billing_events.service import LLMOperationType
from lib.context import LLMFinishReason, extract_finish_reason
from lib.events.contextvar import mark_llm_call_retry
from lib.internal_events.event_enum import EventEnum

__all__ = [
    "AgentFinalOutput",
    "AgentNode",
    "AgentStuckError",
    "CompletionGuard",
    "CycleBudget",
    "WrapUpPrompt",
]

log = structlog.stdlib.get_logger("agent_node")

# LiteLLM injects this placeholder into empty text blocks when formatting messages
# for the Anthropic API. Filter it out so it never reaches the UI chat log.
_LITELLM_EMPTY_CONTENT_PLACEHOLDER = (
    "[System: Empty message content sanitised to satisfy protocol]"
)


def _is_text_only(message: BaseMessage) -> bool:
    return isinstance(message, AIMessage) and not message.tool_calls


class _AnswerCheck(NamedTuple):
    """Correction messages for a rejected final answer, and a reason free of model output."""

    corrections: list
    reason: str = ""
    from_guard: bool = False


class AgentStuckError(Exception):
    """Exception raised when an agent is stuck in an unrecoverable loop within one node step.

    Raised when the LLM, despite recovery attempts, repeatedly produces truncated responses, keeps making tool calls
    after the wrap-up instruction, or keeps sending a final answer that is rejected.
    """


@dataclass(frozen=True, kw_only=True)
class WrapUpPrompt:
    """The prompt used once ``max_cycles`` is reached, and its build-time template variables.

    It binds fewer tools than the main prompt, so the template can be told different things (for example that it can't
    search).
    """

    prompt: Prompt
    template_inputs: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, kw_only=True)
class CycleBudget:
    """How many reasoning cycles an agent may spend before it must wrap up.

    These four knobs are meaningless in isolation - ``max_cycles`` is the soft
    limit, ``cycle_count_key`` is where the running total is kept,
    ``iteration_warning_offset`` schedules the approaching-limit nudge relative
    to ``max_cycles``, and ``max_wrap_up_retries`` bounds the grace period after
    the limit is hit - so they travel together as one value.

    The default instance is "unlimited": no soft limit, and therefore no
    counter, no warning, and no wrap-up phase.

    Attributes:
        max_cycles: Soft limit on reasoning cycles. ``None`` disables cycle
            accounting entirely.
        cycle_count_key: ``RuntimeIOKey`` resolving the state location holding
            the running cycle count. Required for the limit to take effect;
            when ``None`` the limit is inert.
        max_wrap_up_retries: How many further cycles the agent gets to produce a
            final answer once ``max_cycles`` is reached, before it is forced to
            stop.
        iteration_warning_offset: Number of cycles before ``max_cycles`` at which
            a one-time warning ``HumanMessage`` is injected, telling the agent it
            is approaching the soft limit. ``None`` disables the warning, as does
            a ``None`` ``max_cycles``.
    """

    max_cycles: Optional[int] = None
    cycle_count_key: Optional[RuntimeIOKey] = None
    max_wrap_up_retries: int = 3
    iteration_warning_offset: Optional[int] = None


class AgentFinalOutput(BaseAgentOutput):
    """
    MANDATORY COMPLETION TOOL: You MUST use this tool to provide your final answer
    when you have completed the user's request. This is the ONLY way to properly
    end the conversation and deliver your response to the user.
    Use this tool when:
    1. You have gathered all necessary information
    2. You have completed the requested task or analysis
    3. You are ready to give your final answer
    CRITICAL: Always use this tool to conclude your work - do not continue
    using other tools once you have the information needed to answer the user.
    The final_response must contain your complete answer.
    """

    model_config = ConfigDict(title="final_response_tool", frozen=True)

    tool_title: ClassVar[str] = "final_response_tool"

    final_response: str = Field(
        description="The final response to the user to communicate work completion"
    )

    def to_string_output(self) -> str:
        return self.final_response

    def to_output(self) -> str:
        return self.final_response


# Asked when the agent submits a schema-valid final answer, with the prompt variables. Returns a message that is sent
# back to the agent in place of finishing, or None to accept the answer.
CompletionGuard = Callable[[Mapping[str, Any]], Optional[str]]


def _from_user(claimed: Sequence[InboxItem]) -> bool:
    """Whether the user wrote any of the claimed messages.

    A directive the engine issued and a client's notice have no sender.
    """
    return any(
        not isinstance(message, (InternalDirective, Notice))
        and isinstance(message.sender, User)
        for message in claimed
    )


class AgentNode(BaseAgentComponentNode):  # pylint: disable=too-many-instance-attributes
    """LangGraph node that invokes an LLM and appends the completion to conversation history.

    All state interactions are performed exclusively through ``IOKey`` instances,
    following the Flow Registry guideline of avoiding direct state dictionary
    access.

    The conversation-history ``IOKey`` is resolved dynamically at runtime via
    ``conversation_history_key``.  This supports both the common case (static key
    wrapped in a ``RuntimeIOKey`` by the caller) and the supervisor case where
    the key is only known at runtime.

    When ``ui_history`` is provided and ``ON_AGENT_REASONING`` is included in its
    event list, a ``MessageTypeEnum.AGENT`` entry is emitted for every ``AIMessage``
    whose text content is non-empty (even when the message also contains tool calls).
    This surfaces the LLM's reasoning commentary in the session view.

    Args:
        tracker: Reports this agent's internal events, such as reaching its ``max_cycles`` limit, for the flow it belongs
            to, and says which flow that is for the metrics the agent records.
        name: LangGraph node name (used when registering with ``StateGraph``).
        prompt: Bound ``Prompt`` instance used to invoke the LLM.
        inputs: ``IOKey`` list describing which state values to pass as prompt
            variables.
        conversation_history_key: ``RuntimeIOKey`` that resolves the
            conversation-history ``IOKey`` at runtime.
        ui_history: Optional UI log history writer.  When provided, reasoning
            text from mid-loop ``AIMessage``s is emitted as
            ``ON_AGENT_REASONING`` entries (if that event is enabled).
        invoke_config: ``RunnableConfig`` dict passed to every ``ainvoke``
            call on the prompt.  Callers must always provide this explicitly —
            pass ``{}`` for streaming-eligible components (no suppression) or
            ``{"tags": [TAG_NOSTREAM]}`` to suppress LLM chunks from the
            LangGraph ``messages`` stream.  Making this required ensures every
            ``AgentNode`` construction site makes a deliberate streaming
            decision rather than silently inheriting a default.
        optimizer_pipeline: History-optimizer pipeline applied after each LLM
            turn.  Responsible for compacting the conversation history (when
            compaction is enabled) and trimming it to fit within the model's
            context window.  Use ``_build_optimizer_pipeline()`` on the
            enclosing component to construct the correct pipeline for the
            component's configuration.
        max_context_tokens: Context-window limit of the model this agent runs on.
            When set, it is stamped into ``agent_context_limits`` (keyed by the
            agent's conversation-history slot) so checkpoints can report per-agent
            context utilisation.  When ``None``, no limit is stamped and the
            notifier falls back to the global context-window limit.
        cycle_budget: How many reasoning cycles this agent may spend before it
            must wrap up. See :class:`CycleBudget`. Defaults to an unlimited
            budget (no soft limit, no counter, no warning).
        response_schema_tool_choice: The tool choice the enclosing component bound
            the response schema with. Only ``"auto"`` can produce a text-only turn
            in schema mode, so it decides whether such a turn is a wrap-up retry or
            a routing error. Defaults to ``"any"``, today's behaviour.
        wrap_up_prompt: Prompt used once ``max_cycles`` is reached, bound to the
            response schema tool only so the agent cannot keep exploring, with its own
            template variables. When ``None``, wrap-up turns use ``prompt`` and
            ``prompt_template_inputs``.
        session_id_key: ``IOKey`` resolving the active subsession ID, so what the agent writes is attributed to the
            subagent it runs for.
        interrupted_call_settler: Settles the cards of the calls a stopped turn left open when this agent recovers it.
            Without one it settles none.
    """

    name: str
    _prompt: Prompt

    _inputs: Sequence[IOKey | RuntimeIOKey]

    _conversation_history_key: RuntimeIOKey

    _tracker: WorkflowEventTracker
    _error_handler: ModelErrorHandler
    _optimizer_pipeline: HistoryOptimizerPipeline
    _ui_history: Optional[UIHistory[UILogWriterAgentTools, UILogEventsAgent]]
    _max_context_tokens: Optional[int]
    _invoke_config: RunnableConfig
    _cycle_budget: CycleBudget
    _response_schema_tool_choice: Literal["any", "auto"]
    _wrap_up_prompt: Prompt
    _pending_ui_logs: list[UiChatLog]
    _image_rejection_notified: bool

    def __init__(  # noqa: PLR0913, PLR0917
        self,
        tracker: WorkflowEventTracker,
        name: str,
        prompt: Prompt,
        inputs: Sequence[IOKey | RuntimeIOKey],
        conversation_history_key: RuntimeIOKey,
        invoke_config: RunnableConfig,
        optimizer_pipeline: HistoryOptimizerPipeline,
        response_schema: Optional[Type[BaseAgentOutput]] = None,
        ui_history: Optional[UIHistory[UILogWriterAgentTools, UILogEventsAgent]] = None,
        max_context_tokens: Optional[int] = None,
        cycle_budget: CycleBudget = CycleBudget(),
        prompt_template_inputs: Optional[dict[str, Any]] = None,
        response_schema_tool_choice: Literal["any", "auto"] = "any",
        trim_ui_chat_log: bool = True,
        wrap_up_prompt: Optional[WrapUpPrompt] = None,
        session_id_key: BaseIOKey = DEFAULT_SESSION_ID_KEY,
        interrupted_call_settler: Optional[InterruptedCallSettler] = None,
        completion_guard: Optional[CompletionGuard] = None,
    ):
        # Which inbox messages this agent takes, set by the component that owns the node. Without one the agent
        # claims nothing.
        self.claimant: Optional[Callable[[FlowState], Claimant]] = None
        # Where a subagent's component writes how its last delegation ended, set by the component that owns the
        # node. Without one the agent can't tell that a delegation starts, so it requires nothing to claim.
        self.outcome_key: Optional[RuntimeIOKey] = None
        # Where a subagent's goal is stored, set by the component that owns the node. A subsession's first delegation
        # is read from it when the delegation started and the agent had nothing to claim.
        self.goal_key: Optional[BaseIOKey] = None
        super().__init__(
            name=name,
            conversation_history_key=conversation_history_key,
            session_id_key=session_id_key,
        )
        self._tracker = tracker
        self._prompt = prompt
        self._inputs = inputs
        self._error_handler = ModelErrorHandler()
        self._optimizer_pipeline = optimizer_pipeline
        self._response_schema = response_schema
        self._ui_history = ui_history
        self._interrupted_call_settler = interrupted_call_settler
        self._completion_guard = completion_guard
        self._max_context_tokens = max_context_tokens
        self._invoke_config = invoke_config
        self._cycle_budget = cycle_budget
        self._response_schema_tool_choice = response_schema_tool_choice
        self._pending_ui_logs = []
        self._image_rejection_notified = False
        self._trim_ui_chat_log = trim_ui_chat_log
        self._wrap_up_prompt = wrap_up_prompt.prompt if wrap_up_prompt else prompt
        # Build-time template variables (e.g. which optional tools/capabilities are
        # active) that the prompt can branch on. Merged into every prompt invocation
        # alongside the runtime variables below.
        self._prompt_template_inputs = prompt_template_inputs or {}
        self._wrap_up_prompt_template_inputs = (
            wrap_up_prompt.template_inputs
            if wrap_up_prompt
            else self._prompt_template_inputs
        )

    _TRUNCATION_RECOVERY_MESSAGE = TRUNCATION_RECOVERY_MESSAGE

    _MAX_CYCLES_REACHED_MESSAGE = MAX_CYCLES_REACHED_MESSAGE

    _ITERATION_WARNING_MESSAGE = ITERATION_WARNING_MESSAGE

    _MAX_TRUNCATION_RETRIES: int = 5

    _MAX_IMAGE_LIMIT_RETRIES: int = 2
    MESSAGE_SUB_TYPE_IMAGE_REJECTED = "image_rejected"
    # Consecutive text-only turns in schema mode under "auto" before the wrap-up is sent,
    # independent of max_cycles; a text-only reply to that wrap-up raises AgentStuckError.
    _MAX_TEXT_ONLY_TURNS: int = 3

    # Rejected final answers are retried inside a single run() call, so max_cycles
    # never sees them. Two corrections are allowed; the third rejection stops the
    # agent (issue #2945).
    _MAX_ANSWER_REJECTIONS: int = 3

    # How much of the rejection reason to quote in logs and the AgentStuckError message.
    _REJECTION_ERROR_PREVIEW_CHARS: int = 300

    @staticmethod
    def _extract_text(completion: AIMessage) -> str:
        """Extract plain text from an ``AIMessage``, handling both string and list content.

        LiteLLM placeholder strings (injected when sanitising empty text blocks for
        the Anthropic API) are filtered out and never included in the returned text.

        Args:
            completion: The ``AIMessage`` to extract text from.

        Returns:
            The text content of the message, or an empty string if none.
        """
        content = completion.content
        if isinstance(content, str):
            return "" if content == _LITELLM_EMPTY_CONTENT_PLACEHOLDER else content
        if isinstance(content, list):
            parts = []
            for block in content:
                if isinstance(block, str):
                    if block != _LITELLM_EMPTY_CONTENT_PLACEHOLDER:
                        parts.append(block)
                elif isinstance(block, dict) and block.get("type") == "text":
                    text = block.get("text", "")
                    if text != _LITELLM_EMPTY_CONTENT_PLACEHOLDER:
                        parts.append(text)
            return "".join(parts)
        return ""

    def _emit_reasoning(self, completion: AIMessage) -> None:
        """Emit the completion's reasoning text, split around any server-tool cards it carries.

        Text goes out as ``ON_AGENT_REASONING`` entries; empty or whitespace-only text is
        skipped. Server-tool calls (e.g. a provider-native web search) become TOOL cards
        between the text segments, see :func:`log_server_tool_turn`.

        Args:
            completion: The ``AIMessage`` returned by the LLM.
        """
        if self._ui_history is None:
            return
        if log_server_tool_turn(
            self._ui_history,
            completion,
            log_text=self._log_reasoning_text,
            component_name=component_name_from_node(self.name),
        ):
            return
        self._log_reasoning_text(self._extract_text(completion), completion.id)

    def _history_for_retry(
        self,
        history: Sequence[BaseMessage],
        completion: AIMessage,
        *corrections: BaseMessage,
    ) -> list[BaseMessage]:
        """The history to call the model again with, after a completion that is not kept as the response.

        The cards of the server-tool results the completion holds are logged first, from the completion as the model
        sent it: the copy the history stores no longer holds those results.
        """
        return self._history_with_stored_completion(
            history, completion, to_history(completion), *corrections
        )

    def _history_with_stored_completion(
        self,
        history: Sequence[BaseMessage],
        completion: AIMessage,
        *stored_completion_and_corrections: BaseMessage,
    ) -> list[BaseMessage]:
        """As :meth:`_history_for_retry`, for a caller that holds the stored copy of the completion already."""
        if self._ui_history is not None:
            log_discarded_server_tool_turn(
                self._ui_history,
                completion,
                component_name=component_name_from_node(self.name),
            )
        return restore_message_consistency(
            [*history, *stored_completion_and_corrections]
        )

    def _store_completion(
        self, completion: AIMessage
    ) -> tuple[AIMessage, Optional[list[dict]]]:
        """Return the copy of *completion* to store and any final-answer UI entries to hand off.

        A tool-calling or schema-mode-deliberation completion is mid-loop reasoning: its text and any
        server-tool cards go out now via ``_emit_reasoning``. A schema-less, text-only completion is
        the final answer instead, which ``FinalResponseNode`` builds from the stored (now always
        reduced) message; when that reduction dropped native blocks, this method queues the cards and
        text the *unreduced* completion would have produced, through a component-scoped ``context``
        key, so ``FinalResponseNode`` can log them without rederiving them from history (where the
        notes ``to_history`` inserted aren't meant for display) or scanning twice.
        """
        history_completion = cast(AIMessage, to_history(completion))
        final_answer_ui_entries: Optional[list[dict]] = None

        emits_reasoning = bool(completion.tool_calls) or (
            self._response_schema is not None
            and self._response_schema_tool_choice == "auto"
        )
        if emits_reasoning:
            self._emit_reasoning(completion)
        elif was_secured(history_completion) and isinstance(completion.content, list):
            entries = build_server_tool_ui_entries(
                completion.content,
                completion.id,
                component_name=component_name_from_node(self.name),
            )
            if entries is not None:
                final_answer_ui_entries = serialize_server_tool_ui_entries(entries)
        return history_completion, final_answer_ui_entries

    def _log_reasoning_text(self, text: str, message_id: Optional[str]) -> None:
        if self._ui_history is None:
            return
        if UILogEventsAgent.ON_AGENT_REASONING not in self._ui_history.events:
            return
        text = text.strip()
        if not text or text == _LITELLM_EMPTY_CONTENT_PLACEHOLDER:
            return
        self._ui_history.log.warning(
            text,
            event=UILogEventsAgent.ON_AGENT_REASONING,
            message_id=message_id,
        )

    @staticmethod
    def _predefined_runtime_variables() -> dict[str, Any]:
        now = datetime.now()

        return {
            "current_date": now.strftime("%Y-%m-%d"),
            "current_time": now.strftime("%H:%M:%S"),
            "current_timezone": now.tzname() or "",
            # Flow Registry components don't support the web-search toggle yet;
            # only the classic chat agent resolves this via WebSearchState.
            "web_search_supported": False,
            "web_search_enabled": False,
        }

    def _check_and_increment_cycle_count(
        self, state: FlowState, *, start_again: bool = False
    ) -> tuple[int, dict]:
        """Read current cycle count from state, increment it, and return updated state fragment.

        Args:
            state: The flow state the count is read from.
            start_again: Count from zero, whatever the state holds.

        Returns:
            A tuple of (new_cycle_count, state_update_dict).
            state_update_dict is empty when max_cycles is not configured.
        """
        budget = self._cycle_budget
        if budget.max_cycles is None or budget.cycle_count_key is None:
            return 0, {}

        cycle_count_iokey = budget.cycle_count_key.to_iokey(state)
        current_count: int = (
            0 if start_again else cycle_count_iokey.value_from_state(state) or 0
        )
        new_count = current_count + 1
        state_update = cycle_count_iokey.to_nested_dict(new_count)
        return new_count, state_update

    def _wrap_up_message(self) -> str:
        """Return the wrap-up instruction message, tailored to the response schema if configured."""
        if self._response_schema is not None:
            instruction = (
                f"call the {self._response_schema.tool_title} tool to provide your "
                "final answer without making any other tool calls"
            )
        else:
            instruction = (
                "provide your final answer without making any further tool calls"
            )
        return self._MAX_CYCLES_REACHED_MESSAGE.format(instruction=instruction)

    async def _tag_langsmith_soft_limit(self, cycle_count: int) -> None:
        """Attach a LangSmith tag and metadata to the current trace when the soft cycle limit is reached.

        This is a no-op when LangSmith tracing is disabled or no active run tree exists.

        Args:
            cycle_count: The cycle count at which the soft limit was triggered.
        """
        await tag_current_run(
            "soft_limit_reached",
            {
                "agent_name": self.name,
                "cycle_count": cycle_count,
                "max_cycles": self._cycle_budget.max_cycles,
            },
        )

    def _track_max_cycles_reached(self, cycle_count: int) -> None:
        """Emit an internal event recording that this agent hit its ``max_cycles`` soft limit.

        Fired only on the first crossing, so the count reads as sessions, not cycles. ``self.name`` is the runtime
        node name (``{component}#agent``); the label is the design-time component name, matching how
        ``duo_workflow_compaction_executed`` labels the same agent.
        """
        self._tracker.track(
            EventEnum.WORKFLOW_MAX_CYCLES_REACHED,
            component_name_from_node(self.name),
            "workflow_id",
            max_cycles=self._cycle_budget.max_cycles,
            cycle_count=cycle_count,
        )

    def _iteration_warning_message(self, cycles_remaining: int) -> str:
        """Return the approaching-soft-limit warning message, tailored to the response schema if configured."""
        if self._response_schema is not None:
            restriction = (
                f"only be able to call the {self._response_schema.tool_title} tool "
                "to provide your final answer"
            )
        else:
            restriction = (
                "no longer be able to make any tool calls and must provide your "
                "final answer immediately"
            )
        return self._ITERATION_WARNING_MESSAGE.format(
            cycles_remaining=cycles_remaining, restriction=restriction
        )

    async def _with_cycle_budget_message(
        self, history: list, cycle_count: int
    ) -> tuple[list, bool]:
        """Append the wrap-up instruction or the iteration warning that the cycle count calls for.

        Returns:
            The history, and True when the wrap-up instruction is active.
        """
        budget = self._cycle_budget
        wrap_up_active = (
            budget.max_cycles is not None and cycle_count >= budget.max_cycles
        )
        if wrap_up_active:
            log.warning(
                "Agent reached max_cycles soft limit; injecting wrap-up instruction",
                agent=self.name,
                cycle_count=cycle_count,
                max_cycles=budget.max_cycles,
            )
            await self._tag_langsmith_soft_limit(cycle_count)

            if cycle_count == budget.max_cycles:
                self._track_max_cycles_reached(cycle_count)
            history = [*history, HumanMessage(content=self._wrap_up_message())]
        elif (
            budget.max_cycles is not None
            and budget.iteration_warning_offset is not None
            and cycle_count == budget.max_cycles - budget.iteration_warning_offset
        ):
            cycles_remaining = budget.max_cycles - cycle_count
            log.warning(
                "Agent approaching max_cycles soft limit; injecting warning",
                agent=self.name,
                cycle_count=cycle_count,
                max_cycles=budget.max_cycles,
                cycles_remaining=cycles_remaining,
            )
            history = [
                *history,
                HumanMessage(content=self._iteration_warning_message(cycles_remaining)),
            ]

        return history, wrap_up_active

    def _completion_has_non_final_tool_calls(self, completion: AIMessage) -> bool:
        """Return True if the completion contains tool calls other than the final response tool.

        When a response schema is configured, only the schema's tool call counts as a final answer. Without a schema,
        any text-only response (no tool calls) is a final answer.

        A text-only turn in schema mode is only reachable under ``tool_choice="auto"``, where it means the agent is
        still deliberating, so it counts against the wrap-up retries. Under ``"any"`` the provider guarantees a tool
        call, so a text-only turn there stays a routing error rather than silently becoming three more LLM calls.
        """
        if self._response_schema is None and not completion.tool_calls:
            return False
        if self._response_schema is not None:
            if not completion.tool_calls:
                return self._response_schema_tool_choice == "auto"
            return not all(
                tc["name"] == self._response_schema.tool_title
                for tc in completion.tool_calls
            )
        return True

    def _count_truncation(
        self, truncation_retries: int, finish_reason: Optional[LLMFinishReason]
    ) -> int:
        """Log a truncated response and return the new count.

        Raises:
            AgentStuckError: When the count reaches ``_MAX_TRUNCATION_RETRIES``.
        """
        truncation_retries += 1
        log.warning(
            "LLM response was truncated due to token limit; "
            "injecting recovery message and retrying within AgentNode",
            finish_reason=finish_reason,
            truncation_retries=truncation_retries,
            max_truncation_retries=self._MAX_TRUNCATION_RETRIES,
        )
        if truncation_retries >= self._MAX_TRUNCATION_RETRIES:
            raise AgentStuckError(
                f"Agent '{self.name}' is stuck in an unrecoverable loop: "
                f"LLM response was truncated {truncation_retries} times in a row, "
                f"exceeding the maximum of {self._MAX_TRUNCATION_RETRIES} retries."
            )
        return truncation_retries

    def _count_answer_rejection(self, answer_rejections: int, reason: str) -> int:
        """Log a rejected final answer and return the new count.

        ``reason`` must not contain model output: it goes to logs and the error message.

        Raises:
            AgentStuckError: When the count reaches ``_MAX_ANSWER_REJECTIONS``.
        """
        answer_rejections += 1
        last_error = reason[: self._REJECTION_ERROR_PREVIEW_CHARS]
        stuck = answer_rejections >= self._MAX_ANSWER_REJECTIONS
        log.warning(
            (
                "Final answer rejected; maximum reached, stopping the agent"
                if stuck
                else "Final answer rejected; returning the error to the agent and retrying within AgentNode"
            ),
            agent=self.name,
            answer_rejections=answer_rejections,
            max_answer_rejections=self._MAX_ANSWER_REJECTIONS,
            error=last_error,
        )
        if stuck:
            raise AgentStuckError(
                f"Agent '{self.name}' is stuck: "
                f"its final answer was rejected {answer_rejections} times, "
                f"reaching the maximum of {self._MAX_ANSWER_REJECTIONS}. "
                f"Last error: {last_error}"
            )
        return answer_rejections

    def _claim_inbound_messages(
        self, state: FlowState, runtime: Optional[Runtime[Optional[RunInbox]]]
    ) -> tuple[InboxItem, ...]:
        """Claim the messages this agent takes from the run's inbox.

        The inbox arrives as the graph's runtime context, and the claim is keyed by this node's task ID, so a task that
        runs again in the same run reads the same messages back. Which messages are this agent's is the owning
        component's call. An agent whose prompt has no `message` block can't render one, so it claims nothing and
        leaves the message for whoever can.

        Args:
            state: The flow state the node runs on, which a subagent's address is resolved from.
            runtime: The runtime LangGraph hands the node, or ``None`` when the node is called outside a graph.

        Returns:
            The claimed messages: answers first, then the rest in arrival order. Empty when the run has no inbox or
            the prompt has no `message` block.

        Raises:
            RuntimeError: When the prompt has a `message` block and no component said what the agent claims. Its
                messages would never reach the model, and nothing else would say so.
        """
        if runtime is None or runtime.context is None:
            return ()
        if self._prompt.message_tpl is None:
            return ()
        if self.claimant is None:
            raise RuntimeError(
                f"Agent '{self.name}' renders messages from the run's inbox, but its component gave it no claimant"
            )

        return runtime.context.claim(current_task_id(runtime), self.claimant(state))

    def _claim_and_log(
        self, state: FlowState, runtime: Optional[Runtime[Optional[RunInbox]]]
    ) -> tuple[InboxItem, ...]:
        claimed = self._claim_inbound_messages(state, runtime)
        if claimed:
            # Claimed before the model call, so nothing else in the run takes what is this agent's.
            log.info(
                "Claimed messages from the run's inbox",
                agent=self.name,
                message_ids=[message.id for message in claimed],
            )
        return claimed

    def _starts_delegation(
        self,
        state: FlowState,
        runtime: Optional[Runtime[Optional[RunInbox]]],
        history: Sequence[BaseMessage],
    ) -> bool:
        """Whether this entry into a subagent's agent starts a delegation, so the agent must have its task to claim.

        A delegation starts when the subsession has no history yet, or when the last one left an outcome, which the
        agent clears when it renders the next. Any other entry is the agent's own loop, back from a tool or an
        approval. It's read from the subagent's own state and not from the shape of its history, which a delegation
        cut off mid-loop leaves looking like the loop.

        Only a run with an inbox delivers a delegation as a message, and only a prompt with a `message` block renders
        one. Any other subagent reads its task from `goal` and requires nothing.
        """
        if (
            not self.is_subagent
            or self.outcome_key is None
            or not uses_inbox(runtime)
            or self._prompt.message_tpl is None
        ):
            return False

        return not history or self._outcome(state) is not None

    def _outcome(self, state: FlowState) -> Optional[str]:
        """How the subsession's last delegation ended.

        Only asked once the component gave the agent its key.
        """
        return (
            cast(RuntimeIOKey, self.outcome_key).to_iokey(state).value_from_state(state)
        )

    def _inbound_view(
        self,
        state: FlowState,
        history: Sequence[BaseMessage],
        claimed: Sequence[InboxItem],
        starts_delegation: bool,
    ) -> Optional[InboundMessagesView]:
        """What the `message` block reads at this entry, or None for a delegation whose task never reached the agent.

        It reads what the agent claimed. A delegation that started with nothing to claim reads its task from the
        subsession's goal, when the goal holds it.
        """
        if claimed or not starts_delegation:
            return inbound_messages_view(claimed)
        return self._first_delegation_from_goal(state, history)

    def _first_delegation_from_goal(
        self, state: FlowState, history: Sequence[BaseMessage]
    ) -> Optional[InboundMessagesView]:
        """A subsession's first delegation as the `message` block reads it, from its goal, or None for any other.

        The run's inbox isn't stored, so a run that stops before the agent stores its first render loses the message.
        The delegation's text isn't lost with it: ``DelegationNode`` writes a new subsession's task to its goal, and the
        goal still holds that task for as long as the subsession has no history and no delegation of its ended. A later
        delegation to the subsession isn't written there.
        """
        if history or self.goal_key is None or self._outcome(state) is not None:
            return None

        goal = self.goal_key.value_from_state(state)
        if not isinstance(goal, str) or not goal.strip():
            return None

        log.warning(
            "A subsession's first delegation started and the agent had nothing to claim, so its task is read from "
            "its goal",
            agent=self.name,
        )
        return InboundMessagesView(
            [
                MessageView(
                    type="message",
                    text=goal,
                    content=(TextPart(type="text", text=goal),),
                )
            ]
        )

    def _undelivered(self, state: FlowState) -> dict[str, Any]:
        """End a delegation whose task never reached the agent, without calling the model.

        Whatever carried the delegation lost it: the run that put it in the inbox stopped before this agent rendered
        it, or it never arrived. A subsession's first delegation is still read from its goal, so this ends a later one.
        The component's router sends the agent to the end of its run, and the supervisor reads the outcome as a
        delegation to make again.
        """
        log.warning(
            "A delegation started and the agent had nothing to claim, so its task never reached the model",
            agent=self.name,
        )
        return (
            cast(RuntimeIOKey, self.outcome_key)
            .to_iokey(state)
            .to_nested_dict(SubagentOutcome.UNDELIVERED.value)
        )

    def _delegation_rendered_update(
        self, state: FlowState, starts_delegation: bool
    ) -> dict[str, Any]:
        """Clear the last delegation's outcome in the update that holds the render of the new one.

        So the agent's next step is its own loop, and a step that fails leaves the outcome for the next request.
        """
        if not starts_delegation or self._outcome(state) is None:
            return {}
        return cast(RuntimeIOKey, self.outcome_key).to_iokey(state).to_nested_dict(None)

    async def _render_inbound_messages(
        self, view: InboundMessagesView, variables: dict[str, Any], from_user: bool
    ) -> list[BaseMessage]:
        """Render the messages this agent claimed, together, into the one message its history keeps.

        The engine delivers a message and never renders it: the prompt's `message` block decides how it reads, so a
        flow author can frame every message, not only the first.

        Args:
            view: The messages the agent claimed, as a template reads them.
            variables: The prompt variables this call renders with.
            from_user: Whether the user wrote any of them. A render with nothing of the user's, such as a supervisor's
                delegation, carries ``FRAMEWORK_WRITTEN_KWARG``, so the auto mode classifier never reads it as the
                user's reply.

        Returns:
            The rendered message to append to history, or nothing when no claimed message has text.
        """
        if not view.text:
            # Nothing for the model to read. The prompt's own check only catches a render with no text at all, which
            # an author's framing would hide, so the decision is taken here, from the messages.
            return []

        # One dict, merged in the same order as the model call below, so an input that shadows a runtime variable
        # behaves the same in both renders instead of raising here.
        rendered = await self._prompt.render_message(
            {
                **self._prompt_template_inputs,
                **variables,
                **self._predefined_runtime_variables(),
                INBOUND_MESSAGES_VARIABLE: view,
            }
        )
        # The documents attached to the messages follow the rendered text, so a template places only text and every
        # flow gets them.
        documents = [
            document_text_block(part.model_dump())
            for message in view
            for part in message.content
            if part.type == "text-plain"
        ]
        if documents:
            rendered.content = [*non_blank_text_block(rendered.text), *documents]
        if not from_user:
            rendered.additional_kwargs[FRAMEWORK_WRITTEN_KWARG] = True

        return [rendered]

    @staticmethod
    def _recovered_update(state: FlowState) -> dict[str, Any]:
        """The state update that ends a recovery, and nothing when none was under way.

        The status is the one a running turn has. A turn that wasn't recovering keeps whatever status it had, so an
        agent that never saw a recovery writes nothing new.
        """
        if not is_recovering(state):
            return {}
        return IOKey(target="status").to_nested_dict(RECOVERED_STATUS)

    @property
    def _ends_recovery(self) -> bool:
        """The agent that claims the message that recovers the turn ends the recovery, so it doesn't step aside.

        A subagent takes only what is addressed to its own run, so that message is its supervisor's, and calling the
        model would answer nothing: it steps aside like every other node, and the supervisor's agent ends the recovery.
        """
        return not self.is_subagent

    def _skip_for_recovery(self, state: FlowState) -> dict:
        """Leave the history as it is, because the message that recovers the turn is the supervisor's.

        The component's router sends the subagent to its recovery exit, which the supervisor reads as a delegation that
        ended without an answer. The calls the stopped turn left open are settled here, because the model won't render
        them and no other node of the subagent is left to.
        """
        log.info(
            "Not calling the model: the message that recovers the turn is the supervisor's",
            agent=self.name,
        )
        self._settle_interrupted_calls(state)
        return self._ui_history.pop_state_updates() if self._ui_history else {}

    def _settle_interrupted_calls(self, state: FlowState) -> None:
        """Close the cards of the calls the turn that stopped left open, when this agent is recovering it.

        It is the first thing a recovering agent does, because it closes the last cycle of the turn that stopped before
        this one logs anything of its own: its entries are queued ahead of this node's, and nothing here reads or merges
        the transcript. A stop can land at the agent's own node, before the tool node or an approval node ran, and those
        nodes settle the cards when they step aside (see ``InterruptedCallSettler``).
        """
        if (
            self._interrupted_call_settler is not None
            and self._ui_history is not None
            and is_recovering(state)
        ):
            self._interrupted_call_settler.settle(state, self._ui_history)

    @staticmethod
    def _identified(
        completion: AIMessage, runtime: Optional[Runtime[Optional[RunInbox]]]
    ) -> AIMessage:
        """Give a completion an ID in a run with an inbox.

        A tool approval is answered by the ID of the message it guards.
        """
        if uses_inbox(runtime) and not completion.id:
            return completion.model_copy(update={"id": f"ai-{uuid4()}"})
        return completion

    async def _run(
        self,
        state: FlowState,
        runtime: Optional[Runtime[Optional[RunInbox]]] = None,
    ) -> dict:
        self._settle_interrupted_calls(state)
        claimed = self._claim_and_log(state, runtime)
        history_iokey = self._history_iokey(state)
        history = history_iokey.value_from_state(state) or []
        starts_delegation = self._starts_delegation(state, runtime, history)
        if (
            inbound := self._inbound_view(state, history, claimed, starts_delegation)
        ) is None:
            return self._undelivered(state)
        variables = get_vars_from_state(self._inputs, state)
        history = [
            *history,
            *await self._render_inbound_messages(
                inbound, variables, from_user=_from_user(claimed)
            ),
        ]
        # Read before the trimmer drops empty replies and the budget messages are added.
        text_only_turns = self._text_only_turns(history)
        operation_type = (
            LLMOperationType.WEB_SEARCH_AGENTCORE
            if self._follows_unbilled_results(history)
            else None
        )
        history, optimization_results = await self._optimized_history(
            history, text_only_turns
        )

        # A message from the user starts the budget again: whoever writes to the agent can break its loop. A message
        # a component wrote can't, so agents writing to each other don't restart their own budgets, and neither can a
        # directive the engine issued or a client's notice.
        cycle_count, cycle_count_state_update = self._check_and_increment_cycle_count(
            state, start_again=_from_user(claimed)
        )
        budget = self._cycle_budget
        history, wrap_up_active = await self._with_cycle_budget_message(
            history, cycle_count
        )
        prompt = self._wrap_up_prompt if wrap_up_active else self._prompt
        template_inputs = (
            self._wrap_up_prompt_template_inputs
            if wrap_up_active
            else self._prompt_template_inputs
        )

        wrap_up_retries: int = 0
        truncation_retries: int = 0
        image_limit_retries: int = 0
        # Keyed by whether the completion guard made the rejection: counted apart, so a guard that objects up to its
        # own limit can't use up the schema's corrections.
        answer_rejections: dict[bool, int] = {False: 0, True: 0}
        # True when the previous call failed and this pass repeats it.
        retrying_failed_call = False

        while True:
            try:
                with mark_llm_call_retry(retrying_failed_call):
                    completion: AIMessage = self._identified(
                        cast(
                            AIMessage,
                            await prompt.ainvoke(
                                input={
                                    **template_inputs,
                                    **variables,
                                    "history": history,
                                    **self._predefined_runtime_variables(),
                                },
                                config=self._invoke_config,
                                operation_type=operation_type,
                            ),
                        ),
                        runtime,
                    )
                # Only the first call is the one AgentCore adds; any call after it is billed.
                retrying_failed_call, operation_type = False, None
                finish_reason = extract_finish_reason(completion.response_metadata)
                # Before any retry: a refused turn carries no answer, and a retry would
                # resend the content the model refused.
                if finish_reason == LLMFinishReason.REFUSAL:
                    raise self._refusal_error(completion)
                if finish_reason in LLMFinishReason.truncation_values():
                    truncation_retries = self._count_truncation(
                        truncation_retries, finish_reason
                    )
                    history = self._history_for_retry(
                        history,
                        completion,
                        HumanMessage(content=self._TRUNCATION_RECOVERY_MESSAGE),
                    )
                    continue

                if finish_reason in LLMFinishReason.abnormal_values():
                    # Only an Anthropic refusal carries `stop_details`.
                    refusal_fields = (
                        {"refusal_category": self._refusal_category(completion)}
                        if "stop_details" in completion.response_metadata
                        else {}
                    )
                    log.warning(
                        f"LLM stopped abnormally with reason: {finish_reason}",
                        **refusal_fields,
                    )

                if (
                    check := self._final_answer_validate(
                        completion, variables, wrap_up_active
                    )
                ).corrections:
                    answer_rejections[check.from_guard] = self._count_answer_rejection(
                        answer_rejections[check.from_guard], check.reason
                    )
                    # The corrections answer ``tool_calls`` only. A completion that also
                    # carries ``invalid_tool_calls`` would otherwise be retried with those
                    # calls unanswered, which the provider rejects.
                    history = self._history_with_stored_completion(
                        history, completion, *check.corrections
                    )
                    continue

                if wrap_up_active and self._completion_has_non_final_tool_calls(
                    completion
                ):
                    wrap_up_retries += 1
                    log.warning(
                        "Agent ignored wrap-up instruction and made non-final tool calls; "
                        "re-injecting wrap-up instruction",
                        agent=self.name,
                        wrap_up_retries=wrap_up_retries,
                        max_wrap_up_retries=budget.max_wrap_up_retries,
                    )
                    if wrap_up_retries >= budget.max_wrap_up_retries:
                        raise AgentStuckError(
                            f"Agent '{self.name}' is stuck: "
                            f"ignored the wrap-up instruction {wrap_up_retries} times in a row, "
                            f"exceeding the maximum of {budget.max_wrap_up_retries} retries."
                        )
                    history = self._history_for_retry(
                        history,
                        completion,
                        HumanMessage(content=self._wrap_up_message()),
                    )
                    continue

                self._check_text_only_turn(completion, text_only_turns, finish_reason)

                capture_native_web_calls(
                    completion.content,
                    completion.response_metadata.get("model_name"),
                )
                history_completion, final_answer_ui_entries = self._store_completion(
                    completion
                )

                # Append new completion to existing history for replace-based reducer.
                # The reducer will replace this component's conversation history with
                # the complete list returned here.
                ui_updates = self._with_extra_ui_logs(
                    self._ui_history.pop_state_updates() if self._ui_history else {},
                    optimization_results,
                )
                if self._trim_ui_chat_log and any(
                    result.was_modified for result in optimization_results
                ):
                    ui_updates = {
                        **ui_updates,
                        FlowStateKeys.UI_CHAT_LOG: compaction_ui_chat_log_update(
                            ui_updates.get(FlowStateKeys.UI_CHAT_LOG, [])
                        ),
                    }
                state_update = merge_nested_dict(
                    ui_updates,
                    history_iokey.to_nested_dict(history + [history_completion]),
                )
                state_update = merge_nested_dict(
                    state_update,
                    self._final_answer_ui_entries_update(final_answer_ui_entries),
                )
                result = merge_nested_dict(
                    state_update,
                    self._agent_context_limits_update(history_iokey),
                )
                return merge_nested_dict(
                    merge_nested_dict(result, cycle_count_state_update),
                    merge_nested_dict(
                        self._recovered_update(state),
                        self._delegation_rendered_update(state, starts_delegation),
                    ),
                )
            except ContextOverflowError as e:
                model_error = ModelError(
                    error_type=ModelErrorType.REQUEST_TOO_LARGE,
                    status_code=HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                    message=str(e),
                )

                await self._error_handler.handle_error(model_error)
            # Catch both hierarchies. LiteLLM builds its exceptions on OpenAI's,
            # so an Anthropic-only clause leaves this retry loop unreachable for
            # every model served through LiteLLM.
            except (AnthropicAPIStatusError, OpenAIAPIStatusError) as e:
                recovered = await self._recover_from_status_error(
                    history, e, image_limit_retries, prompt
                )
                if recovered is not None:
                    history, image_limit_retries = recovered, image_limit_retries + 1
                retrying_failed_call = True

    @staticmethod
    def _follows_unbilled_results(history: list[BaseMessage]) -> bool:
        """Whether the tool node marked every trailing tool result, so the next LLM call isn't billed."""
        trailing = list(
            takewhile(
                lambda message: isinstance(message, ToolMessage), reversed(history)
            )
        )
        return bool(trailing) and all(
            next_call_unbilled(message) for message in trailing
        )

    @staticmethod
    def _refusal_category(completion: AIMessage) -> str:
        stop_details = completion.response_metadata.get("stop_details")
        return (
            stop_details.get("category") if isinstance(stop_details, dict) else None
        ) or "unknown"

    def _refusal_error(self, completion: AIMessage) -> ModelRefusalError:
        category = self._refusal_category(completion)
        metadata = completion.response_metadata
        stop_details = metadata.get("stop_details")
        details = stop_details if isinstance(stop_details, dict) else {}
        explanation = details.get("explanation")
        log.warning(
            "Model refused to answer",
            agent=self.name,
            refusal_category=category,
            refusal_stop_details_present=bool(details),
            stop_reason=metadata.get("stop_reason"),
            model_name=metadata.get("model_name"),
            message_id=metadata.get("id"),
            # The explanation may quote the request, so it is logged only where request data may be logged.
            **(
                {
                    "refusal_explanation": explanation[:200]
                    if isinstance(explanation, str)
                    else None
                }
                if can_log_request_data()
                else {}
            ),
        )
        return ModelRefusalError(
            internal_detail=f"The model refused (refusal category: {category}) for agent {self.name}"
        )

    def _deliberates_in_text(self) -> bool:
        return (
            self._response_schema is not None
            and self._response_schema_tool_choice == "auto"
        )

    def _continue_message(self) -> str:
        title = cast(Type[BaseAgentOutput], self._response_schema).tool_title
        return CONTINUE_MESSAGE.format(title=title)

    def _text_only_turns(self, history: list[BaseMessage]) -> int:
        """Count the text-only turns in a row ending the history: the last one plus one per nudge before it.

        Nudges are counted because the trimmer drops empty replies from the persisted history.
        Compaction's own continue message after a text-only tail is skipped, not a reset.
        """
        if not (self._deliberates_in_text() and history and _is_text_only(history[-1])):
            return 0
        turns = 1
        for msg in reversed(history[:-1]):
            if (
                isinstance(msg, HumanMessage)
                and msg.content == self._continue_message()
            ):
                turns += 1
            elif not _is_text_only(msg) and msg.content != COMPACTION_CONTINUE_MESSAGE:
                break
        return turns

    async def _optimized_history(
        self, history: list[BaseMessage], text_only_turns: int
    ) -> tuple[list[BaseMessage], list[OptimizationResult]]:
        """Trim the history for the model and nudge it after a text-only turn."""
        history, results = await self._optimizer_pipeline.optimize(history)
        return (
            self._with_continue_nudge(
                restore_message_consistency(history), text_only_turns
            ),
            results,
        )

    def _with_continue_nudge(
        self, history: list[BaseMessage], text_only_turns: int
    ) -> list[BaseMessage]:
        """After a text-only or empty turn, make the next (persisted) request differ, so it can't repeat.

        At the cap, the nudge is the max_cycles wrap-up instruction: one last chance to answer.
        """
        if not text_only_turns:
            return history
        if text_only_turns >= self._MAX_TEXT_ONLY_TURNS:
            return [*history, HumanMessage(content=self._wrap_up_message())]
        return [*history, HumanMessage(content=self._continue_message())]

    def _check_text_only_turn(
        self,
        completion: AIMessage,
        previous_turns: int,
        finish_reason: Optional[LLMFinishReason],
    ) -> None:
        """Log a text-only turn in schema mode, and stop the agent if it replied so to the wrap-up instruction.

        Raises:
            ModelRefusalError: When the content filter blocked the reply to the wrap-up instruction.
            AgentStuckError: When the reply to the wrap-up instruction is any other text-only turn.
        """
        if completion.tool_calls or not self._deliberates_in_text():
            return
        log.warning(
            "Agent replied in text without calling a tool",
            agent=self.name,
            text_only_turns=previous_turns + 1,
            max_text_only_turns=self._MAX_TEXT_ONLY_TURNS,
        )
        # At the cap, the request carried the wrap-up instruction, and this reply ignored it.
        if previous_turns >= self._MAX_TEXT_ONLY_TURNS:
            # Unlike a refusal, a blocked turn is retried, because the filter sometimes lets a
            # later attempt through. Blocked again here, the model refused the content: the
            # agent is not stuck.
            if finish_reason == LLMFinishReason.CONTENT_FILTER:
                raise self._refusal_error(completion)
            raise AgentStuckError(
                f"Agent '{self.name}' is stuck: it replied in text without calling a tool "
                f"{previous_turns + 1} times in a row, the last after the wrap-up instruction."
            )

    async def _recover_from_status_error(
        self,
        history: list,
        error: AnthropicAPIStatusError | OpenAIAPIStatusError,
        image_limit_retries: int,
        prompt: Prompt,
    ) -> Optional[list]:
        """Return a history to retry with, or let the error handler wait or raise.

        ``prompt`` is the one that failed: the wrap-up prompt once the cycle budget is spent, else the main prompt.
        """
        message = str(error)
        status_code = error.status_code
        recovered = self._without_rejected_images(
            history, status_code, message, image_limit_retries, prompt
        )
        if recovered is not None:
            return recovered
        await self._error_handler.handle_error(
            ModelError(
                error_type=self._error_handler.get_error_type(status_code),
                status_code=status_code,
                message=message,
            )
        )
        return None

    def _without_rejected_images(
        self,
        history: list,
        status_code: int,
        message: str,
        retries: int,
        prompt: Prompt,
    ) -> Optional[list]:
        """Retry a 400 or 413 without the images, whatever the provider's wording.

        The newest images are the only unproven content in the request, so they go first
        unless Anthropic names a many-image limit, which the images the model already
        answered trip. The wording only picks the order and the note; a reworded error
        degrades the note, not the session. A rejection unrelated to the images costs at
        most two more requests before it surfaces, and only while images are live.

        The change lands in the saved history: one cache rewrite on the failed request, none after.
        """
        kind = image_limit_kind(status_code, message)
        if kind is None or retries >= self._MAX_IMAGE_LIMIT_RETRIES:
            return None
        preferred = (
            ImageScope.SEEN if kind is ImageLimitKind.REQUEST else ImageScope.CURRENT
        )
        # The kind can change between attempts: once the seen images are gone the
        # request is under the many-image threshold and the per-image rule names the
        # new one. So every pass tries the preferred scope, then whatever is left.
        for scope in (preferred, *(s for s in ImageScope if s is not preferred)):
            recovered, removed = without_image_payloads(history, scope=scope)
            if removed:
                break
        else:
            return None
        log.warning(
            "Provider rejected a request with images; retrying without them",
            agent=self.name,
            status_code=status_code,
            kind=kind,
            removed=removed,
            scope=scope,
            retry=retries + 1,
            provider_message=message[:500],
        )
        duo_workflow_metrics.count_image_fallback(
            flow_type=self._tracker.flow_type.value,
            kind=kind.value,
            model_name=prompt.reported_model_name,
            model_vendor=prompt.model_vendor or "unknown",
        )
        suggest_declaration = self._suggests_declaration(kind, prompt)
        if suggest_declaration:
            self._queue_image_rejected_notice()
        return restore_message_consistency(
            [
                *recovered,
                HumanMessage(
                    content=image_rejection_note(
                        kind,
                        scope,
                        message,
                        suggest_declaration=suggest_declaration,
                        help_url=self._image_support_url(),
                    )
                ),
            ]
        )

    @staticmethod
    def _suggests_declaration(kind: ImageLimitKind, prompt: Prompt) -> bool:
        """Point at the image support declaration only where it can be the fix.

        The rejection names images, the model is customer-configured (only those set ``requested_model``), and its
        image support is neither declared nor known. For a model known to read images, the error is about the file.
        """
        model = getattr(prompt, "requested_model", None)
        if kind is not ImageLimitKind.IMAGE_INPUT or model is None:
            return False
        return model_supports_vision(model, prompt.model_vendor) is None

    @staticmethod
    def _image_support_url() -> str:
        return help_page_url(IMAGE_SUPPORT_HELP_PATH, IMAGE_SUPPORT_HELP_ANCHOR)

    def _with_extra_ui_logs(
        self, ui_updates: dict, optimization_results: list[OptimizationResult]
    ) -> dict:
        """Append the queued image notice and the optimizer cards after the base entries.

        Appending keeps the client's order; a prepended compaction card is silently dropped (see
        ChatAgent._append_optimizer_ui_logs).
        """
        extra_logs = [
            *self._pending_ui_logs,
            *(
                entry
                for result in optimization_results
                for entry in result.ui_chat_logs
            ),
        ]
        self._pending_ui_logs = []
        if not extra_logs:
            return ui_updates
        base_logs: list = ui_updates.get(FlowStateKeys.UI_CHAT_LOG, [])
        return {**ui_updates, FlowStateKeys.UI_CHAT_LOG: [*base_logs, *extra_logs]}

    def _queue_image_rejected_notice(self) -> None:
        if self._image_rejection_notified:
            return
        self._image_rejection_notified = True
        self._pending_ui_logs.append(
            UiChatLog(
                message_type=MessageTypeEnum.AGENT,
                message_sub_type=self.MESSAGE_SUB_TYPE_IMAGE_REJECTED,
                content=IMAGE_REJECTED_UI_MESSAGE.format(url=self._image_support_url()),
                timestamp=datetime.now(timezone.utc).isoformat(),
                status=ToolStatus.SUCCESS,
                correlation_id=None,
                tool_info=None,
                additional_context=[],
                message_id=f"agent-{uuid4()!s}",
                component_name=component_name_from_node(self.name),
            )
        )

    def _agent_context_limits_update(self, history_iokey: IOKey) -> dict:
        """Stamp ``{agent_key: max_context_tokens}`` keyed off ``history_iokey``.

        Keying off the conversation_history slot (not ``self.name``) keeps the
        limit aligned with the notifier's token-total map, including supervisor
        subagents. Returns an empty dict when no limit was supplied.
        """
        if self._max_context_tokens is None:
            return {}

        limits_iokey = IOKey(
            target="agent_context_limits",
            subkeys=history_iokey.subkeys,
        )
        return limits_iokey.to_nested_dict(self._max_context_tokens)

    def _final_answer_ui_entries_update(self, entries: Optional[list[dict]]) -> dict:
        """Hand off this schema-less final answer's queued UI entries under a ``context`` key, not history.

        Always written, ``None`` when nothing was queued, so an earlier turn's entries are never replayed.
        """
        return final_answer_ui_entries_key(
            component_name_from_node(self.name) or self.name
        ).to_nested_dict(entries)

    def _final_answer_validate(
        self,
        completion: AIMessage,
        variables: Optional[dict[str, Any]] = None,
        wrap_up_active: bool = False,
    ) -> _AnswerCheck:
        if self._response_schema is None:
            return _AnswerCheck([])

        tool_title = self._response_schema.tool_title

        final_answer = next(
            (
                tool_call
                for tool_call in completion.tool_calls
                if tool_call["name"] == tool_title
            ),
            None,
        )

        if not final_answer:
            return _AnswerCheck([])

        if len(completion.tool_calls) > 1:
            combined = f"{tool_title} mustn't be combined with other tool calls"
            return _AnswerCheck(
                [to_history(completion)]
                + [
                    ToolMessage(
                        content=combined,
                        tool_call_id=tool_call["id"],
                    )
                    for tool_call in completion.tool_calls
                ],
                combined,
            )

        try:
            self._response_schema.from_ai_message(completion)
        except ValidationError as ve:
            # The model sees the full error; logs only get locations and types, since
            # str(ve) quotes the rejected input.
            fields = "; ".join(
                f"{'.'.join(map(str, err['loc']))}: {err['type']}"
                for err in ve.errors(include_input=False)
            )
            return _AnswerCheck(
                [
                    to_history(completion),
                    ToolMessage(
                        content=f"{tool_title} raised validation error: {ve}",
                        tool_call_id=final_answer["id"],
                    ),
                ],
                f"{tool_title} raised validation error: {fields}",
            )

        # A wrap-up turn can't call tools, so an objection there could only be answered by resubmitting.
        if (
            self._completion_guard
            and not wrap_up_active
            and (rejection := self._completion_guard(variables or {}))
        ):
            return _AnswerCheck(
                [
                    to_history(completion),
                    ToolMessage(content=rejection, tool_call_id=final_answer["id"]),
                ],
                "completion guard rejected the final answer",
                from_guard=True,
            )
        return _AnswerCheck([])
