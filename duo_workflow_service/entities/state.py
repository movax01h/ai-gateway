import json
from enum import StrEnum
from typing import Annotated, Any, Dict, List, NotRequired, Optional, TypedDict, Union

import structlog
from langchain_core.messages import BaseMessage, ToolMessage
from pydantic import BaseModel

from contract import contract_pb2
from duo_workflow_service.conversation.trimmer import LEGACY_MAX_CONTEXT_TOKENS
from duo_workflow_service.entities.event import WorkflowEvent
from duo_workflow_service.entities.image_blocks import content_as_text
from duo_workflow_service.gitlab.gitlab_api import Namespace, Project
from duo_workflow_service.security.secret_redaction import (
    redact_cut_comparison,
    redact_secrets_for_ui,
    redact_unclosed_assignment,
)
from duo_workflow_service.workflows.type_definitions import AdditionalContext
from lib.context import get_model_metadata

logger = structlog.stdlib.get_logger("workflow")


class TaskStatus(StrEnum):
    NOT_STARTED = "Not Started"
    IN_PROGRESS = "In Progress"
    COMPLETED = "Completed"
    CANCELLED = "Cancelled"


class Task(TypedDict):
    id: str
    description: str
    status: TaskStatus
    delete: NotRequired[bool]  # Used to signal deletion in state updates


class Plan(TypedDict):
    steps: List[Task]
    reset: NotRequired[bool]  # Used in updates to discard previous steps


class WorkflowStatusEnum(StrEnum):
    CREATED = "created"
    NOT_STARTED = "Not Started"
    PLANNING = "Planning"
    EXECUTION = "Execution"
    COMPLETED = "Completed"
    ERROR = "Error"
    PAUSED = "Paused"
    CANCELLED = "Cancelled"
    INPUT_REQUIRED = "input_required"
    # At rest after a turn: takes a next message and waits on nobody.
    IDLE = "idle"
    PLAN_APPROVAL_REQUIRED = "plan_approval_required"
    TOOL_CALL_APPROVAL_REQUIRED = "tool_call_approval_required"
    APPROVAL_ERROR = "approval_error"
    FINISHED = "finished"
    STOPPED = "stopped"
    # A turn that stopped, failed or lost its run is being recovered. The nodes that would act on what the user
    # interrupted yield while it holds, and the agent that claims the message that recovers the turn sets EXECUTION
    # again. Rails sees a running session: it has no status of its own for this.
    RECOVERY = "recovery"


class MessageTypeEnum(StrEnum):
    AGENT = "agent"
    USER = "user"
    TOOL = "tool"
    REQUEST = "request"
    WORKFLOW_END = "workflow_end"


class ToolStatus(StrEnum):
    PENDING = "pending"
    SUCCESS = "success"
    FAILURE = "failure"
    TIMED_OUT = "timed_out"
    CANCELLED = "cancelled"


class SlashCommandStatus(StrEnum):
    PENDING = "pending"
    SUCCESS = "success"
    FAILURE = "failure"


class ApprovalSource(StrEnum):
    """Identifies who or what made a tool call approval decision.

    Client-reported values are informational only and are not verified server-side.
    """

    USER_EXPLICIT = "user_explicit"
    PRETOOLUSE_HOOK = "pretooluse_hook"
    # Server-produced only: the skip was granted by a promote list in the signed claim.
    AUTO_MODE = "auto_mode"
    PREAPPROVED_CONFIG = "preapproved_config"
    # Server-produced only (never client-reported): the skip was granted by a
    # session approval replayed server-side.
    SESSION_APPROVAL = "session_approval"

    @classmethod
    def from_proto(cls, value: int) -> str:
        """Map a contract_pb2.Approval.ApprovalSource value to a loggable string.

        Proto enum values carry an APPROVAL_SOURCE_ prefix (proto enum names share the enclosing message's namespace);
        it is stripped here so the StrEnum members stay unprefixed. Proto3 enums are open: a newer client may send a
        value this build doesn't know, so unknown values map to "unknown(N)" instead of raising.
        """
        try:
            name = contract_pb2.Approval.ApprovalSource.Name(value)
        except ValueError:
            return f"unknown({value})"
        name = name.removeprefix("APPROVAL_SOURCE_")
        member = cls.__members__.get(name)
        return member.value if member is not None else name.lower()

    @classmethod
    def from_approval(cls, approved: Optional[contract_pb2.Approval.Approved]) -> str:
        """Resolve the loggable approval source from an ``Approved`` message.

        Clamps a client-sent server-only value to ``user_explicit``: ``SESSION_APPROVAL``
        is granted exclusively by the silent-reuse path and ``AUTO_MODE`` by a signed
        promote list, so a client cannot fabricate either on a decision a person made.
        """
        if approved is not None and approved.HasField("approval_source"):
            source = cls.from_proto(approved.approval_source)
            if source in (cls.SESSION_APPROVAL.value, cls.AUTO_MODE.value):
                logger.info(
                    "Recording a client-sent server-only approval source as user_explicit",
                    claimed_approval_source=source,
                )
                return cls.USER_EXPLICIT.value
            return source
        return cls.USER_EXPLICIT.value


def policy_ref_to_log_dict(
    policy_ref: contract_pb2.Approval.PolicyRef,
) -> Dict[str, str]:
    """Convert a contract_pb2.Approval.PolicyRef into a loggable dict.

    The dict contains only the fields the client explicitly set (checked per-field with HasField), so unset optional
    fields are omitted instead of surfacing as empty strings. An empty message (no fields set) maps to {}, keeping
    "client sent an empty policy_ref" distinguishable from "client never sent one" (callers log None for the latter).
    Like ApprovalSource, the values are client-provided and informational only; they are not verified server-side.
    """
    return {
        name: getattr(policy_ref, name)
        for name in ("origin", "file", "hash", "version")
        if policy_ref.HasField(name)
    }


def resolve_approval_attribution(
    approved: Optional["contract_pb2.Approval.Approved"],
) -> tuple[str, Optional[Dict[str, str]]]:
    """Resolve the loggable ``(approval_source, policy_ref)`` audit attribution.

    Pairs ``ApprovalSource.from_approval`` with the presence-aware
    ``policy_ref_to_log_dict`` (``None`` when the client sent no policy_ref) so
    the audit-recording paths (chat/workflow.py, v1 flows/base.py) resolve both
    the same way.
    """
    source = ApprovalSource.from_approval(approved)
    policy_ref = (
        policy_ref_to_log_dict(approved.policy_ref)
        if approved is not None and approved.HasField("policy_ref")
        else None
    )
    return source, policy_ref


# Display only first 4KB of a tool response on UI to avoid duplicating large responses twice in a checkpoint
TOOL_RESPONSE_MAX_DISPLAY_MSG = 4 * 1024

# A longer text is cut to this before redaction as redacting megabytes stalls the event loop and only the head is shown
_DISPLAY_REDACTION_WINDOW = 3 * TOOL_RESPONSE_MAX_DISPLAY_MSG

# In JSON over the display cap, a value longer than this (roughly, in characters) moves after the shorter ones
_DISPLAY_LONG_VALUE = 256

# A longer JSON text is not reordered, as parsing it would stall the event loop
_DISPLAY_REORDER_MAX = 256 * 1024

# These tools return file or command content, which the card shows as it is, even when it is JSON
_DISPLAY_VERBATIM_TOOLS = frozenset(
    {
        "read_file",
        "read_files",
        "get_repository_files",
        "run_command",
        "run_git_command",
        "run_tests",
    }
)


def _unique_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate key")
    return obj


def _order_by_size(value: Any) -> tuple[Any, int]:
    """Return *value* with each object's keys ordered by size tier, and its rough serialised length.

    Tiers, each kept in its original order: short values, then long arrays and objects, then long strings. Lists keep
    their order. Only keys move.
    """
    if isinstance(value, dict):
        items = [(key, *_order_by_size(item)) for key, item in value.items()]
        items.sort(key=lambda item: _size_tier(item[1], item[2]))
        return (
            {key: item for key, item, _ in items},
            sum(len(key) + size + 4 for key, _, size in items),
        )
    if isinstance(value, list):
        elements = [_order_by_size(item) for item in value]
        return [item for item, _ in elements], sum(size + 2 for _, size in elements)
    if isinstance(value, str):
        return value, len(value)
    return value, len(str(value))


def _size_tier(value: Any, size: int) -> int:
    if size <= _DISPLAY_LONG_VALUE:
        return 0
    return 2 if isinstance(value, str) else 1


def _short_values_first(text: str) -> str:
    """Reorder the keys of a JSON text over the cap so short values come first and survive the cut.

    Clients render a tool call from the short metadata fields of its response, like an ID, a state or a URL, so these
    should come before the truncation point. Tools often put long values (a description, a list of results) first,
    so the truncation would drop the metadata. Moving long values last at every level keeps it.

    Parsing the result gives the same data as parsing *text*: only key order, whitespace, escapes and number formatting
    differ. Short values from anywhere in *text* can end up in the displayed text, so they rely on the redaction that
    follows.

    Returns *text* unchanged if it is under the cap or over `_DISPLAY_REORDER_MAX`, is not a JSON object or array, or
    can't be re-serialised to the same data (duplicate keys, lone surrogates). ASCII text stays ASCII.
    """
    if len(text) <= TOOL_RESPONSE_MAX_DISPLAY_MSG or len(text) > _DISPLAY_REORDER_MAX:
        return text
    if not text.lstrip().startswith(("{", "[")):
        return text
    try:
        parsed = json.loads(text, object_pairs_hook=_unique_keys)
        reordered, _ = _order_by_size(parsed)
        result = json.dumps(reordered, ensure_ascii=text.isascii())
        # Raises UnicodeEncodeError (a ValueError) on a lone surrogate left raw by ensure_ascii=False
        result.encode("utf-8")
        return result
    except (ValueError, RecursionError):
        return text


def render_for_display(content: Any, tool_name: str) -> str:
    """Render *content* for a tool card: one string, redacted, then capped.

    Rendering comes first because the CLI and the IDE accept `tool_response` only as a string (or a message whose
    `content` is one). JSON over the cap is then reordered (see `_short_values_first`), unless the tool returns file or
    command content (`_DISPLAY_VERBATIM_TOOLS`). Redaction then sees the text the client will. The cap runs last and
    says when it cuts: the CLI and the IDE show `tool_response` as the tool's output, so a silent cut would read as
    the whole output. The marker sits after the cap, so the first `TOOL_RESPONSE_MAX_DISPLAY_MSG` characters are
    always the rendered text. Every card builder calls this once.

    A text longer than `_DISPLAY_REDACTION_WINDOW` is cut to it before redaction, and the head drops the last
    `TOOL_RESPONSE_MAX_DISPLAY_MSG` characters of the window, where the cut may have split a secret.
    `truncate_redacted_window` does the same for a tool result, with the same masks for an unclosed assignment and a
    cut comparison. For such a text the marker counts the characters before redaction.

    As for a tool result, a comparison cut inside its value is not masked. On the card that takes a value of about
    8 KiB.
    """
    text = content_as_text(content)
    if tool_name not in _DISPLAY_VERBATIM_TOOLS:
        text = _short_values_first(text)
    cap = TOOL_RESPONSE_MAX_DISPLAY_MSG
    if len(text) <= _DISPLAY_REDACTION_WINDOW:
        redacted = redact_secrets_for_ui(text, tool_name=tool_name)
        if len(redacted) <= cap:
            return redacted
        keep, total = cap, len(redacted)
    else:
        redacted = redact_secrets_for_ui(
            text[:_DISPLAY_REDACTION_WINDOW], tool_name=tool_name
        )
        masked = redact_unclosed_assignment(redacted, cap) or redact_cut_comparison(
            redacted, cap
        )
        # The head stops `cap` short of the cut, where a split secret may be left. A mask runs to the end instead.
        slack = 0 if masked else cap
        redacted = masked or redacted
        keep, total = max(min(cap, len(redacted) - slack), 0), len(text)
    return (
        redacted[:keep]
        + f"\n[... display truncated: {keep:,} of {total:,} characters shown ...]"
    )


# Shared sub_type / JSON-payload error code used to tag tier-access-denied
# events. Read by ChatAgent when tagging the AGENT UiChatLog and by
# ToolsExecutor when serializing the tool_response payload.
TIER_ACCESS_DENIED_SUB_TYPE = "tier_access_denied"


class SourceLink(TypedDict):
    title: str
    url: str


class ToolError(TypedDict):
    message: str
    details: NotRequired[str]


class AutoModeReviewInfo(TypedDict):
    """The auto mode classifier's review of a tool call, on its approval card or its denied card."""

    verdict: str
    # The classifier backend that reached the verdict, such as `openai_decisions` or `llm`.
    backend: str
    # Decision models give no reason.
    reason: NotRequired[str]


class ToolInfo(TypedDict):
    name: str
    args: dict[str, Any]
    # What the CLI and IDE accept: a string, or a ToolMessage whose content is
    # one. build_tool_info stores the string; the legacy executor and
    # compaction store the message. A list or dict here drops the whole chat
    # log on the client.
    #
    # The web frontend (duo_agentic_chat in the monolith) reads the message
    # shape, `tool_response.content` and `.status`, for legacy executor cards.
    # Server tool cards (web search) are the exception: it reads their links
    # from `sources`, and from `tool_response` only when `sources` is absent
    # (chats saved before it, or older gateways). When agentic chat moves onto
    # v1 flows (#2780), the other cards build_tool_info writes must either be
    # wrapped, with a real status, or the frontend taught the string shape.
    tool_response: NotRequired[Union[str, ToolMessage]]
    # Server tool sources as `{title, url}`, for the web frontend; clients that
    # don't know the key drop it, so `tool_response` stays the display text.
    sources: NotRequired[list[SourceLink]]
    suggested_patterns: NotRequired[list[str]]
    policy_message: NotRequired[str]
    # Semantic version of the tool that produced this entry (from
    # ``DuoBaseTool.tool_version``). Lets the client version the tool→component
    # contract for generative UI. Source/server identity for MCP tools is a
    # separate follow-up (needs a `server` field on the McpTool proto).
    tool_version: NotRequired[str]
    error: NotRequired[ToolError]
    # Set when the auto mode classifier sent the call to the user (`ask`) or denied it.
    auto_mode_review: NotRequired[AutoModeReviewInfo]


class UiChatLog(TypedDict):
    message_type: MessageTypeEnum
    message_sub_type: Optional[str]
    content: str
    timestamp: str
    status: Optional[Union[ToolStatus, SlashCommandStatus]]
    correlation_id: Optional[str]
    tool_info: Optional[ToolInfo]
    additional_context: Optional[List[AdditionalContext]]
    message_id: Optional[str]
    required_plan: NotRequired[Optional[str]]
    component_name: NotRequired[Optional[str]]
    subsession_id: NotRequired[Optional[str]]
    parent_ts: NotRequired[Optional[str]]


def _plan_reducer(current: Optional[Plan], new: Optional[Plan]) -> Plan:
    """Merge a plan update into the current plan.

    Every key that more than one node can write in one LangGraph step needs a reducer, and planner tools called
    together in one model response each return a ``plan`` update. Steps are matched by id: a new id is appended, a
    known id is updated, and a step with ``delete`` set is removed. An update with ``reset`` set replaces every step.

    The result is always a new ``Plan``. LangGraph can call a reducer more than once with the same ``current``, so
    neither ``current`` nor its steps are changed.
    """
    steps = [Task(**step) for step in (current.get("steps", []) if current else [])]

    if new is None:
        return Plan(steps=steps)

    # Discard existing steps if asked to reset
    if new.get("reset"):
        return Plan(steps=[Task(**step) for step in new["steps"]])

    for step in new["steps"]:
        # Find existing step with same id
        existing_step = next((item for item in steps if item["id"] == step["id"]), None)

        # Check if incoming step is marked for deletion
        delete = step.get("delete", False)

        # If step doesn't exist, add it
        if existing_step is None:
            # ... unless it's marked for deletion, in which case skip it
            if not delete:
                steps.append(Task(**step))
        # If step exists and is marked for deletion, remove it
        elif delete:
            steps.remove(existing_step)
        else:
            # Update existing step with new values
            existing_step.update(step)

    return Plan(steps=steps)


# reducers can be called multiple times by the LangGraph framework. One MUST assure
# that fully new object is returned from reducer function. If mutation happens instead,
# results might be broken !!!!!!
def _conversation_history_reducer(
    current: Dict[str, List[BaseMessage]], new: Optional[Dict[str, List[BaseMessage]]]
) -> Dict[str, List[BaseMessage]]:
    reduced = {**current}

    if new is None:
        return reduced

    for agent_name, new_messages in new.items():
        if not new_messages:
            continue

        existing_messages = reduced.get(agent_name, [])
        reduced[agent_name] = existing_messages + new_messages

    return reduced


def get_model_max_context_token_limit(
    model_tags: list[str] | str | None = None,
) -> int:
    """Return the context-window limit for the model resolved from ``model_tags``.

    Args:
        model_tags: Tag(s) selecting the model; ``None`` resolves the current default model.

    Returns:
        The resolved model's ``max_context_tokens``, or ``LEGACY_MAX_CONTEXT_TOKENS`` when no
        model metadata is set on the request. The legacy fallback keeps older callers and
        pre-model-metadata requests working with the historical window size instead of failing.
    """
    model_metadata = get_model_metadata(model_tags)
    token_limit = (
        model_metadata.llm_definition.max_context_tokens
        if model_metadata is not None
        else LEGACY_MAX_CONTEXT_TOKENS
    )
    logger.info(
        "Model context window limit.",
        model_tags=model_tags,
        token_limit=token_limit,
    )
    return token_limit


def get_current_model_max_context_token_limit() -> int:
    # Convenience wrapper for the current default model (the None = current-model
    # convention of get_model_max_context_token_limit).
    return get_model_max_context_token_limit(None)


def _ui_chat_log_reducer(
    current: List[UiChatLog], new: Optional[List[UiChatLog]]
) -> List[UiChatLog]:
    if new is None:
        return current.copy()

    return current + new


def build_tool_info(
    name: str, args: dict[str, Any], tool_response: Any = None
) -> ToolInfo:
    """Build a ToolInfo dict for UiChatLog display.

    `tool_response` is stored as :func:`render_for_display` returns it: one
    string, with structured secrets (GitLab tokens, JWTs, AWS keys) and
    high-entropy strings replaced by `[REDACTED]`, cut at
    `TOOL_RESPONSE_MAX_DISPLAY_MSG` characters with a marker that says so. The
    CLI and the IDE accept `tool_response` only as a string (or a message whose
    `content` is one) and drop the whole checkpoint's chat log otherwise;
    rendering first also keeps base64 out of every streamed checkpoint.
    """
    info = ToolInfo(name=name, args=args)
    if tool_response is not None:
        info["tool_response"] = render_for_display(tool_response, tool_name=name)
    return info


def build_tool_error(message: str, tool_name: str, details: Any = None) -> ToolError:
    """Build the ToolError dict for a failed tool card.

    Both `message` and `details` go through :func:`render_for_display`, so
    secrets are replaced by `[REDACTED]` and each field is capped at
    `TOOL_RESPONSE_MAX_DISPLAY_MSG` characters.
    """
    tool_error = ToolError(message=render_for_display(message, tool_name=tool_name))
    if details:
        tool_error["details"] = render_for_display(details, tool_name=tool_name)
    return tool_error


class WorkflowState(TypedDict):
    plan: Annotated[Plan, _plan_reducer]
    status: WorkflowStatusEnum
    conversation_history: Annotated[
        Dict[str, List[BaseMessage]], _conversation_history_reducer
    ]
    ui_chat_log: Annotated[List[UiChatLog], _ui_chat_log_reducer]
    handover: List[BaseMessage]
    last_human_input: Union[WorkflowEvent, None]
    project: Project | None
    goal: str | None
    additional_context: list[AdditionalContext] | None


class ApprovalStateRejection(BaseModel):
    message: Optional[str]


# Agentic Chat runs at most this many tool calls per user message, and per model response.
MAX_TOOL_CALLS_PER_USER_MESSAGE = 1000
MAX_TOOL_CALLS_PER_MODEL_CALL = 25


class ToolCallBudget(TypedDict):
    # Calls skipped by the limit do not count, so the model can re-send them.
    used: int
    wrap_up_notices: int


def remaining_tool_calls(budget: Optional[ToolCallBudget]) -> int:
    """Return how many tool calls are left for the current user message."""
    return max(MAX_TOOL_CALLS_PER_USER_MESSAGE - (budget["used"] if budget else 0), 0)


def tool_calls_to_run(budget: Optional[ToolCallBudget]) -> int:
    """Return how many tool calls of the next model response can run."""
    return min(MAX_TOOL_CALLS_PER_MODEL_CALL, remaining_tool_calls(budget))


class ChatWorkflowState(TypedDict):
    plan: Annotated[Plan, _plan_reducer]
    status: WorkflowStatusEnum
    conversation_history: Annotated[
        Dict[str, List[BaseMessage]], _conversation_history_reducer
    ]
    ui_chat_log: Annotated[List[UiChatLog], _ui_chat_log_reducer]
    last_human_input: Union[WorkflowEvent, None]
    goal: str | None
    project: Project | None
    namespace: Namespace | None
    approval: ApprovalStateRejection | None
    preapproved_tools: list[str] | None
    denied_tools: list[str] | None
    # Tool-call ids from the pending AIMessage that required a fresh human
    # approval decision (not pre-approved or session-reused). Persisted so the
    # approval-resume path attributes the client's approval source to exactly
    # those calls, leaving already-attributed skips in a mixed batch untouched.
    tool_call_approval_requested: NotRequired[list[str] | None]
    # How many tool calls of the latest model response run, or None for all. Stored so the approval and the
    # resumed run agree even if the flag changes in between.
    max_tool_calls: NotRequired[Optional[int]]
    # Approval source of each call in that AIMessage that skipped approval, keyed by tool-call
    # id; replayed on approval resume since the per-invocation registry doesn't survive it.
    tool_call_skip_sources: NotRequired[dict[str, str] | None]
    tool_call_policy_denials: NotRequired[dict[str, str] | None]
    # Reset only by a new user message, so approving tools cannot restart the count.
    tool_call_budget: NotRequired[ToolCallBudget]


DuoWorkflowStateType = Union[WorkflowState, ChatWorkflowState]
