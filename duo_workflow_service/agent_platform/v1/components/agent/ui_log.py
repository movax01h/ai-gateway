from datetime import datetime, timezone
from enum import auto
from functools import partial
from typing import Any, Callable, Optional, override
from uuid import uuid4

from langchain_core.messages import AIMessage
from langchain_core.tools import BaseTool

from duo_workflow_service.agent_platform.v1.state import IOKey
from duo_workflow_service.agent_platform.v1.ui_log import (
    BaseUILogEvents,
    BaseUILogWriter,
    UIHistory,
    UILogCallback,
    format_tool_display_message,
)
from duo_workflow_service.entities import (
    MessageTypeEnum,
    ToolInfo,
    ToolStatus,
    UiChatLog,
    build_tool_info,
)
from duo_workflow_service.entities.server_tool_blocks import (
    AgentTextSegment,
    ServerToolBoundary,
    ServerToolResults,
    discarded_server_tool_cards,
    warn_unmatched_server_tool_results,
)
from duo_workflow_service.tools.duo_base_tool import DuoBaseTool

__all__ = [
    "ServerToolUIEntry",
    "UILogEventsAgent",
    "UILogWriterAgentTools",
    "agent_tools_ui_log_writer_class",
    "build_server_tool_ui_entries",
    "final_answer_ui_entries_key",
    "log_discarded_server_tool_turn",
    "log_server_tool_turn",
    "serialize_server_tool_ui_entries",
]


class UILogEventsAgent(BaseUILogEvents):
    ON_AGENT_FINAL_ANSWER = auto()
    ON_AGENT_REASONING = auto()
    ON_TOOL_EXECUTION_SUCCESS = auto()
    ON_TOOL_EXECUTION_FAILED = auto()
    ON_TOOL_APPROVAL_REQUEST = auto()
    ON_TOOL_APPROVAL_FEEDBACK = auto()


class UILogWriterAgentTools(BaseUILogWriter):
    """A UI log writer for tool-execution events in agent components.

    Handles tool-specific formatting (``tool_info``, ``format_display_message``)
    and always emits ``message_type=tool`` entries.

    ``component_name`` is stored at construction time and embedded in every log
    entry, identifying the component that owns this writer.  It is optional
    because not every component implements component-name forwarding yet.

    ``subsession_id`` is **not** stored at construction time — it must be supplied
    by the caller on each ``_log_success`` / ``_log_error`` invocation via
    ``**kwargs``.  This keeps the writer compatible with session-aware components
    that resolve the subsession ID dynamically at runtime.

    Callers may also pass ``message_id`` via ``**kwargs`` to ``_log_success`` /
    ``_log_error`` (e.g. the originating tool call's ``id``) so that a PENDING
    entry streamed earlier for the same tool call can be replaced in place by
    the final SUCCESS/FAILURE entry. When omitted, a random UUID is generated.

    Args:
        log_callback: Callback function that receives log entries.
        component_name: Optional human-readable name of the component that owns
            this writer.  Embedded in every log entry as ``component_name``.
    """

    def __init__(
        self,
        log_callback: UILogCallback,
        component_name: Optional[str] = None,
    ):
        super().__init__(log_callback)
        self._component_name = component_name

    @property
    @override
    def events_type(self) -> type[UILogEventsAgent]:
        return UILogEventsAgent

    @override
    def _log_success(
        self,
        tool: BaseTool,
        tool_call_args: dict[str, Any],
        message: Optional[str] = None,
        **kwargs,
    ) -> UiChatLog:
        tool_info = build_tool_info(
            tool.name, tool_call_args, kwargs.get("tool_response")
        )
        if isinstance(tool, DuoBaseTool) and (
            links := tool.display_sources(kwargs.get("tool_response"))
        ):
            tool_info["sources"] = links

        return UiChatLog(
            message_type=MessageTypeEnum.TOOL,
            content=message
            or self._format_message(tool, tool_call_args, kwargs.get("tool_response")),
            timestamp=datetime.now(timezone.utc).isoformat(),
            status=ToolStatus.SUCCESS,
            correlation_id=kwargs.get("correlation_id"),
            tool_info=tool_info,
            additional_context=kwargs.get("context_elements", []),
            message_sub_type=tool.name,
            message_id=kwargs.get("message_id") or f"tool-{uuid4()!s}",
            component_name=self._component_name,
            subsession_id=kwargs.get("subsession_id"),
        )

    @override
    def _log_error(
        self,
        tool: BaseTool,
        tool_call_args: dict[str, Any],
        message: Optional[str] = None,
        **kwargs,
    ) -> UiChatLog:
        if not message:
            message = f"An error occurred when executing the tool: {
                self._format_message(tool, tool_call_args, kwargs.get('tool_response'))
            }"

        return UiChatLog(
            message_type=MessageTypeEnum.TOOL,
            content=message,
            timestamp=datetime.now(timezone.utc).isoformat(),
            status=ToolStatus.FAILURE,
            correlation_id=kwargs.get("correlation_id"),
            tool_info=ToolInfo(name=tool.name, args=tool_call_args),
            additional_context=kwargs.get("additional_context", []),
            message_sub_type=tool.name,
            message_id=kwargs.get("message_id") or f"tool-{uuid4()!s}",
            component_name=self._component_name,
            subsession_id=kwargs.get("subsession_id"),
        )

    def _log_warning(
        self,
        message: str,
        **kwargs,
    ) -> UiChatLog:
        """Log agent reasoning text emitted alongside tool calls.

        Produces a ``MessageTypeEnum.AGENT`` entry so the session view can
        display the LLM's commentary between tool invocations.

        Args:
            message: The reasoning text extracted from the ``AIMessage``.
            **kwargs: Optional keyword arguments:
                - ``correlation_id``: Correlation ID for the log entry.
                - ``message_id``: ID of the originating ``AIMessage``.
                - ``subsession_id``: Active subsession ID (subagent mode only).
        """
        return UiChatLog(
            message_type=MessageTypeEnum.AGENT,
            content=message,
            timestamp=datetime.now(timezone.utc).isoformat(),
            status=ToolStatus.SUCCESS,
            correlation_id=kwargs.get("correlation_id"),
            tool_info=None,
            additional_context=kwargs.get("context_elements", []),
            message_sub_type="reasoning",
            message_id=kwargs.get("message_id") or f"agent-{uuid4()!s}",
            component_name=self._component_name,
            subsession_id=kwargs.get("subsession_id"),
        )

    @staticmethod
    def _format_message(
        tool: BaseTool, tool_call_args: dict[str, Any], tool_response: Any = None
    ) -> str:
        return format_tool_display_message(tool, tool_call_args, tool_response)


def agent_tools_ui_log_writer_class(
    component_name: Optional[str] = None,
) -> Callable[[UILogCallback], UILogWriterAgentTools]:
    """Factory that creates a ``UILogWriterAgentTools`` bound to *component_name*.

    The returned callable accepts a single ``UILogCallback`` argument, making it
    compatible with ``UIHistory.writer_class``.

    ``component_name`` is embedded in the writer and included in every log entry.
    ``subsession_id`` is not embedded — callers must pass it as a keyword argument to
    each ``log.success`` / ``log.error`` call.

    Args:
        component_name: Optional human-readable name of the component that owns
            this writer.  Embedded in every log entry as ``component_name``.

    Returns:
        A partial that constructs a ``UILogWriterAgentTools`` when called with a
        ``UILogCallback``.
    """
    return partial(UILogWriterAgentTools, component_name=component_name)


ServerToolUIEntry = AgentTextSegment | UiChatLog


def build_server_tool_ui_entries(
    content: list, message_id: Optional[str], *, component_name: Optional[str]
) -> Optional[list[ServerToolUIEntry]]:
    """Return ``content``'s text segments and server-tool cards, in content order.

    Text segments keep the ``text_segment_id`` the streaming notifier used, and the blocked-page note
    from ``ServerToolResults.segments`` is one of them; cards are already-built ``UiChatLog``
    entries, keyed by the originating call id, so either can be queued later by a different node
    (see ``AgentNode``'s hand-off to ``FinalResponseNode`` for a schema-less, native web result final
    answer) without redoing the split.

    A call ``content`` holds no result for gets a cancelled card, see ``ServerToolResults.build_ui_chat_log``.

    Returns ``None``, having found nothing, when ``content`` made no server-tool call.
    """
    results = ServerToolResults(content)
    segments = results.segments(message_id)
    if not any(isinstance(segment, ServerToolBoundary) for segment in segments):
        return None

    warn_unmatched_server_tool_results(content)
    entries: list[ServerToolUIEntry] = []
    for segment in segments:
        if isinstance(segment, AgentTextSegment):
            entries.append(segment)
        else:
            entries.append(
                results.build_ui_chat_log(
                    segment.block, component_name=component_name, settled=True
                )
            )
    return entries


def final_answer_ui_entries_key(component_name: str) -> IOKey:
    """The component-scoped ``context`` key through which ``AgentNode`` hands a schema-less final answer's UI entries to
    ``FinalResponseNode``.

    The stored message is already reduced, so ``FinalResponseNode`` can't rebuild these entries from history.
    Optional because a turn that never wrote it reads as ``None``.
    """
    return IOKey(
        target="context",
        subkeys=[component_name, "final_answer_ui_entries"],
        optional=True,
    )


def serialize_server_tool_ui_entries(
    entries: list[ServerToolUIEntry],
) -> list[dict[str, Any]]:
    """Make *entries* checkpoint-safe: a plain dict per entry, not the ``AgentTextSegment`` dataclass.

    The checkpoint serializer has no pickle fallback and does not know this dataclass, so a text
    segment is flattened to ``{"kind": "text", "text": ..., "key": ...}``; a card is already a plain
    ``UiChatLog`` dict and passes through unchanged.
    """
    return [
        (
            {"kind": "text", "text": entry.text, "key": entry.key}
            if isinstance(entry, AgentTextSegment)
            else dict(entry)
        )
        for entry in entries
    ]


def log_server_tool_turn(
    ui_history: UIHistory,
    message: AIMessage,
    *,
    log_text: Callable[[str, Optional[str]], None],
    component_name: Optional[str],
    subsession_id: Optional[str] = None,
) -> bool:
    """Queue ``message``'s text segments and server-tool cards (e.g. web search) in content order.

    Entries take the ids the streaming notifier gives them (``text_segment_id`` for text, the call id for cards),
    so the entries it streamed are replaced in place, not repeated. The notifier drops a streamed card that graph
    state does not carry, so these entries are what keeps a card on screen after the next checkpoint and on resume.

    Args:
        ui_history: History the entries are queued on; cards are filtered as ``ON_TOOL_EXECUTION_SUCCESS``.
        message: The model's completion.
        log_text: Called as ``log_text(text, message_id)`` for each text segment, so the caller picks the event.
        component_name: Stamped on each card, matching the caller's writer.
        subsession_id: Stamped on each card, matching the caller's text entries.

    Returns:
        False, having queued nothing, when the message made no server-tool call.
    """
    content = message.content
    if not isinstance(content, list):
        return False

    entries = build_server_tool_ui_entries(
        content, message.id, component_name=component_name
    )
    if entries is None:
        return False

    for entry in entries:
        if isinstance(entry, AgentTextSegment):
            log_text(entry.text, entry.key)
            continue
        entry["subsession_id"] = subsession_id
        ui_history.add(entry, event=UILogEventsAgent.ON_TOOL_EXECUTION_SUCCESS)

    return True


def log_discarded_server_tool_turn(
    ui_history: UIHistory, message: AIMessage, *, component_name: Optional[str]
) -> None:
    """Queue the cards ``message`` holds the results of, for a ``message`` the caller throws away and retries.

    Only the cards are kept, not the text. The retried response cannot bring them: the provider sends a result once.

    Args:
        ui_history: History the cards are queued on.
        message: The completion that is not kept as the turn's response.
        component_name: Stamped on each card, matching the caller's writer.
    """
    for card in discarded_server_tool_cards(message, component_name=component_name):
        card["subsession_id"] = None
        ui_history.add(card, event=UILogEventsAgent.ON_TOOL_EXECUTION_SUCCESS)
