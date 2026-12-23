import asyncio
from collections import Counter
from copy import deepcopy
from datetime import datetime, timezone
from json import dumps
from typing import Any, Optional, Union

import structlog
from langchain_core.messages import AIMessageChunk, BaseMessage, BaseMessageChunk

from contract import contract_pb2
from duo_workflow_service.agent_platform.node_naming import component_name_from_node
from duo_workflow_service.audit_events.context import get_audit_collector
from duo_workflow_service.audit_events.event_types import UserOutputDisplayedEvent
from duo_workflow_service.checkpointer.content_retention import reduce_ui_chat_log
from duo_workflow_service.checkpointer.node_lifecycle import NodeEventLog
from duo_workflow_service.client_capabilities import is_client_capable
from duo_workflow_service.conversation.token_estimator import TokenEstimator
from duo_workflow_service.entities.server_tool_blocks import (
    AgentTextSegment,
    ServerToolResults,
)
from duo_workflow_service.entities.state import (
    MessageTypeEnum,
    ToolInfo,
    ToolStatus,
    UiChatLog,
    WorkflowStatusEnum,
    get_current_model_max_context_token_limit,
)
from duo_workflow_service.executor.outbox import Outbox
from duo_workflow_service.json_encoder.encoder import CustomEncoder
from duo_workflow_service.security.secret_redaction import redact_secrets_for_ui
from duo_workflow_service.status_projection import client_checkpoint_status
from duo_workflow_service.workflows.type_definitions import MAX_MESSAGE_SIZE

log = structlog.stdlib.get_logger("notifier")

CHECKPOINT_THROTTLE_SECONDS = 0.05

# Statuses a request node writes right before the paired fetch node calls
# interrupt(); see _should_defer.
_PRE_INTERRUPT_STATUSES = frozenset(
    {
        WorkflowStatusEnum.INPUT_REQUIRED.value,
        WorkflowStatusEnum.TOOL_CALL_APPROVAL_REQUIRED.value,
        WorkflowStatusEnum.PLAN_APPROVAL_REQUIRED.value,
    }
)
# Derived from the transport limit so the two cannot drift.
# The 512 KiB remainder covers plan, node_events, goal, agent_context_usage and proto
# framing, all small and bounded.
UI_CHAT_LOG_WIRE_BUDGET = MAX_MESSAGE_SIZE - (512 * 1024)

_OMISSION_MARKER_ID = "ui-chat-log-omission-marker"

_token_estimator = TokenEstimator()


def _agent_token_totals(
    conversation_history: dict[str, list[BaseMessage]],
) -> dict[str, int]:
    return {
        agent: _token_estimator.count(msgs, is_complete_history=True)
        for agent, msgs in conversation_history.items()
        if msgs
    }


def _omission_marker(dropped: int) -> UiChatLog:
    return UiChatLog(
        message_id=_OMISSION_MARKER_ID,
        message_type=MessageTypeEnum.AGENT,
        timestamp=datetime.now(timezone.utc).isoformat(),
        content=f"_{dropped} earlier messages are not shown in the live view. The full history is saved with the workflow._",
        status=None,
        correlation_id=None,
        message_sub_type=None,
        tool_info=None,
        additional_context=None,
        component_name=None,
    )


def _bounded_ui_chat_log(entries: list[UiChatLog]) -> list[UiChatLog]:
    """Return a wire-safe view of entries bounded to UI_CHAT_LOG_WIRE_BUDGET.

    Clients without incremental_streaming replace their whole chat log with each checkpoint, so the resend grows with
    the conversation and eventually exceeds MAX_MESSAGE_SIZE.  Nothing is lost because authoritative state is persisted
    to Rails by the checkpointer.

    Walks entries in reverse order, accumulating byte sizes.  When the budget is exceeded and at least one entry has
    already been kept, the remaining (older) entries are dropped and an omission marker is prepended.

    A single entry that alone exceeds the budget is deliberately NOT truncated — it falls through to the server fail-
    safe which drops that checkpoint.

    If everything fits, returns the same object (zero-copy identity fast path).
    """
    used = 0
    kept: list[UiChatLog] = []
    for entry in reversed(entries):
        used += len(dumps(entry, cls=CustomEncoder).encode("utf-8")) + 1
        if used > UI_CHAT_LOG_WIRE_BUDGET and kept:
            kept.reverse()
            return [_omission_marker(len(entries) - len(kept))] + kept
        kept.append(entry)

    return entries


class _ThrottleState:
    """Holds throttle state for checkpoint enqueuing."""

    def __init__(self):
        self.last_enqueued_at: float = 0
        self.trailing_task: Optional[asyncio.Task] = None


class UserInterface:  # pylint: disable=too-many-instance-attributes
    def __init__(
        self,
        outbox: Outbox,
        goal: str,
        workflow_id: str = "",
        node_event_log: Optional[NodeEventLog] = None,
        metadata_only: bool = False,
    ):
        self.outbox = outbox
        self.goal = goal
        self._metadata_only = metadata_only
        self._workflow_id = workflow_id
        self.ui_chat_log: list[UiChatLog] = []
        self.status = WorkflowStatusEnum.NOT_STARTED
        self.steps: list[dict] = []
        self.checkpoint_number = 0
        self.latest_ai_message: Optional[BaseMessageChunk] = None
        self.last_sent_ui_message_id: Optional[str] = None
        self.current_resp_id: Optional[str] = None
        self._throttle = _ThrottleState()
        self._agent_token_totals: dict[str, int] = {}
        self._agent_context_limits: dict[str, int] = {}
        self._created_agent_keys: set[Optional[str]] = set()
        self._node_event_log = node_event_log
        # Count of node-lifecycle events already sent; advances only when a
        # checkpoint is actually composed for sending (see _pop_recent_node_events).
        self._last_sent_event_count = 0
        self._checkpoint_deferred = False
        self._status_before_defer: Optional[WorkflowStatusEnum] = None

    async def send_event(
        self,
        type: str,
        state: Union[dict, tuple[BaseMessage, dict]],
        stream: bool,
        allow_defer: bool = False,
    ):
        # We must increment the checkpoint_number with every new outgoing
        # message. This value is used in conjunction with
        # most_recent_new_checkpoint to ensure we skip old checkpoints.
        self.checkpoint_number += 1

        if type == "values" and isinstance(state, dict):
            previous_status = self.status
            self.status = state["status"]
            self.steps = state.get("plan", {}).get("steps", [])
            self.ui_chat_log = self._merge_ui_chat_log(deepcopy(state["ui_chat_log"]))
            self._agent_token_totals = _agent_token_totals(
                state.get("conversation_history") or {}
            )
            self._agent_context_limits = state.get("agent_context_limits") or {}

            collector = get_audit_collector()
            if collector and self.ui_chat_log:
                latest = self.ui_chat_log[-1]
                content = latest.get("content", "")
                collector.capture(
                    UserOutputDisplayedEvent(
                        workflow_id=self._workflow_id,
                        output_type=latest.get("message_type", "message"),
                        content=content,
                        content_length=len(content),
                    )
                )

            if allow_defer and self._should_defer(state):
                await self._cancel_trailing_task()
                if not self._checkpoint_deferred:
                    self._status_before_defer = previous_status
                self._checkpoint_deferred = True
                return None

            return await self._execute_action(throttle=False)

        if not stream:
            return

        if type == "messages":
            message, metadata = state
            node_name = (
                metadata.get("langgraph_node") if isinstance(metadata, dict) else None
            )

            self._append_chunk_to_ui_chat_log(
                message, component_name=component_name_from_node(node_name)
            )

            return await self._execute_action(throttle=True)

    def _should_defer(self, state: dict) -> bool:
        """Defer pre-interrupt checkpoints that may be superseded by `interrupt()`."""
        return self.status in _PRE_INTERRUPT_STATUSES and "__interrupt__" not in state

    async def flush_deferred_checkpoint(self) -> None:
        """Send a deferred pre-interrupt checkpoint that was not superseded."""
        if not self._checkpoint_deferred:
            return

        log.info("Flushing deferred checkpoint", workflow_id=self._workflow_id)
        await self._execute_action(throttle=False)

    async def _execute_action(self, throttle: bool = False):
        # For streaming message chunks, throttle checkpoint enqueues so at most
        # one is sent per CHECKPOINT_THROTTLE_SECONDS window. This prevents
        # flooding workhorse with a checkpoint per LLM token.
        # A trailing edge task is always scheduled to ensure the final chunk
        # is delivered even if it falls within a throttle window.
        # For values events (status updates), bypass throttle and enqueue immediately.
        if not throttle:
            await self._enqueue_checkpoint()
            return

        now = asyncio.get_running_loop().time()
        elapsed = now - self._throttle.last_enqueued_at

        await self._cancel_trailing_task()

        if elapsed >= CHECKPOINT_THROTTLE_SECONDS:
            self._throttle.last_enqueued_at = now
            await self._enqueue_checkpoint()
        else:
            # Within throttle window - skip but schedule a trailing edge send
            # so the last chunk is never lost.
            remaining = CHECKPOINT_THROTTLE_SECONDS - elapsed
            self._throttle.trailing_task = asyncio.create_task(
                self._enqueue_checkpoint_after(remaining)
            )

    # Cancel any pending trailing edge task - we'll reschedule it.
    async def _cancel_trailing_task(self) -> None:
        if self._throttle.trailing_task and not self._throttle.trailing_task.done():
            self._throttle.trailing_task.cancel()
            try:
                await self._throttle.trailing_task
            except asyncio.CancelledError:
                pass

    async def _enqueue_checkpoint_after(self, delay: float):
        try:
            await asyncio.sleep(max(0, delay))
        except asyncio.CancelledError:
            return
        self._throttle.last_enqueued_at = asyncio.get_running_loop().time()
        await self._enqueue_checkpoint()

    async def _enqueue_checkpoint(self):
        self._checkpoint_deferred = False
        self._status_before_defer = None

        # This is a placeholder empty message. The message will be replaced
        # with most_recent_new_checkpoint in send_events.
        action = contract_pb2.Action(
            newCheckpoint=contract_pb2.NewCheckpoint(),
        )

        log.info("Attempting to add NewCheckpoint to outbox")
        self.outbox.put_action(action)
        log.info("Added NewCheckpoint to outbox")

    def most_recent_checkpoint_number(self):
        return self.checkpoint_number

    # The most_recent_new_checkpoint is an optimization for streaming
    # checkpoints to clients. Without this optimization we waste a lot of CPU
    # and bandwidth sending every incremental change to clients. This
    # optimization works by always finding the latest one when there are
    # multiple checkpoints in the outbox. For example if the outbox contains 10
    # newCheckpoint messages, when we go to send to the client, we can skip 9 of
    # them and just send the most recent. This is done by keeping track of the
    # checkpoint_number so we remember the last one we sent.
    def most_recent_new_checkpoint(self):
        recent_ui_chat_log_changes: list = self._pop_recent_ui_chat_log_changes()
        steps = self.steps
        goal = self.goal
        if self._metadata_only:
            # Same allowlist as the saved checkpoint. A plan step's description and
            # the goal are model or user text, so only step ids and statuses remain.
            recent_ui_chat_log_changes = reduce_ui_chat_log(recent_ui_chat_log_changes)
            steps = [{"id": s.get("id"), "status": s.get("status")} for s in steps]
            goal = ""

        channel_values: dict[str, Any] = {
            "ui_chat_log": recent_ui_chat_log_changes,
            "plan": {"steps": steps},
        }
        # Append-only node-lifecycle events for live flow visualization. Additive
        # and ignored by clients that don't consume it; omitted when there is
        # nothing new to send so checkpoints without lifecycle activity are
        # unchanged. Clients fold the accumulated log into canvas state.
        node_events = self._pop_recent_node_events()
        if node_events:
            channel_values["node_events"] = node_events

        checkpoint = contract_pb2.NewCheckpoint(
            goal=goal,
            status=client_checkpoint_status(self._reportable_status()),
            checkpoint=dumps({"channel_values": channel_values}, cls=CustomEncoder),
        )

        if self._agent_token_totals:
            global_max_limit = get_current_model_max_context_token_limit()
            for agent, total in self._agent_token_totals.items():
                checkpoint.agent_context_usage[agent].total_tokens = total
                # Prefer the per-agent limit; fall back to the global for legacy flows.
                checkpoint.agent_context_usage[agent].max_tokens = (
                    self._agent_context_limits.get(agent) or global_max_limit
                )

        return checkpoint

    def _reportable_status(self) -> WorkflowStatusEnum:
        """The status to report, treating a deferred pause as not yet reached.

        Checkpoints are composed when the send loop drains them, not when they are enqueued, so one queued before the
        pause would otherwise be filled in with the deferred status and the client would hear about the pause twice.
        """
        if self._checkpoint_deferred and self._status_before_defer is not None:
            return self._status_before_defer

        return self.status

    def _merge_ui_chat_log(self, new_log: list[UiChatLog]) -> list[UiChatLog]:
        """Merge the authoritative graph-state log with in-flight PENDING entries.

        ``self.ui_chat_log`` can contain PENDING entries (e.g. tool-call cards
        synthesized locally while streaming) that graph state doesn't know
        about yet, since only their eventual resolved entry ever gets written
        back to state, never the placeholder. Naively replacing the log with
        ``new_log`` would erase them until state catches up, so any PENDING
        entry missing from ``new_log`` (matched by ``message_id``) is carried
        over. It stays behind the entries it already followed, because the send
        cursor can point at it.

        Only PENDING entries are carried over: anything else missing from
        ``new_log`` was deliberately removed by the authoritative state (e.g.
        a reset) and must not be resurrected.
        """
        known_ids = {msg.get("message_id") for msg in new_log if msg.get("message_id")}
        pending_only = [
            msg
            for msg in self.ui_chat_log
            if msg.get("message_id")
            and msg.get("message_id") not in known_ids
            and msg.get("status") == ToolStatus.PENDING
        ]
        merged = list(new_log)
        for pending in pending_only:
            index = self.ui_chat_log.index(pending)
            preceding = Counter(
                msg.get("message_id") for msg in self.ui_chat_log[:index]
            )
            position = 0
            for msg in merged:
                if not preceding[msg.get("message_id")]:
                    break
                preceding[msg.get("message_id")] -= 1
                position += 1
            merged.insert(position, pending)
        return merged

    def _pop_recent_ui_chat_log_changes(self) -> list[UiChatLog]:
        """Extract UI chat log messages that need to be sent or re-rendered.

        This method optimizes checkpoint updates by returning only the messages
        that have been added or updated since the last checkpoint was sent when
        the client supports incremental streaming. For clients that don't support
        this capability, it returns the full chat log.

        The slice starts at the first entry built from the latest AI message,
        so the client can re-render entries that are still changing. When that
        message has no entries yet, the slice starts at the last entry sent.

        Returns:
            list[UiChatLog]: A list of UI chat log messages that need to be sent.
                            Returns the full chat log if this is the first send,
                            the client doesn't support incremental streaming,
                            or an empty list if there are no messages.
        """
        if not self.ui_chat_log:
            return self.ui_chat_log

        if not is_client_capable("incremental_streaming"):
            return _bounded_ui_chat_log(self.ui_chat_log)

        if self.last_sent_ui_message_id:
            ui_chat_log_diff_idx = next(
                (
                    idx
                    for idx, msg in enumerate(self.ui_chat_log)
                    if msg.get("message_id", None) == self.last_sent_ui_message_id
                ),
                0,
            )
        else:
            ui_chat_log_diff_idx = 0

        # Clients look up the last entry they received in the slice to merge it.
        self.last_sent_ui_message_id = (
            self._first_latest_ai_message_entry_id()
            or self.ui_chat_log[-1].get("message_id")
        )

        # Apply bounding on the incremental path too: on the first send of a session
        # (or after a resume of a long workflow) last_sent_ui_message_id is None so
        # ui_chat_log_diff_idx falls back to 0 and the full rehydrated log is returned.
        # If the server then drops the oversized message the cursor has already advanced
        # and an incremental client permanently misses those entries.
        return _bounded_ui_chat_log(self.ui_chat_log[ui_chat_log_diff_idx:])

    def _first_latest_ai_message_entry_id(self) -> Optional[str]:
        """The id of the earliest UI chat log entry built from the latest AI message, if it has any.

        Its text segments are keyed by the message id, its tool cards by the tool call or server-tool block id.
        """
        message = self.latest_ai_message
        if message is None or not message.id:
            return None

        ids = {message.id}
        tool_calls = getattr(message, "tool_calls", None) or []
        ids.update(call["id"] for call in tool_calls if call.get("id"))
        if isinstance(message.content, list):
            ids.update(
                block["id"]
                for block in message.content
                if isinstance(block, dict) and block.get("id")
            )

        segment_prefix = f"{message.id}:"
        return next(
            (
                entry_id
                for entry in self.ui_chat_log
                if (entry_id := entry.get("message_id"))
                and (entry_id in ids or entry_id.startswith(segment_prefix))
            ),
            None,
        )

    def _pop_recent_node_events(self) -> list[dict[str, str]]:
        """Node-lifecycle events to include in this checkpoint.

        Mirrors :meth:`_pop_recent_ui_chat_log_changes`: incremental clients get
        only the events appended since the last *sent* checkpoint, and the cursor
        advances only here — i.e. only when a checkpoint is actually composed for
        sending — so the "skip stale, send latest" optimization dropping
        intermediate checkpoints never opens a gap. Non-incremental clients get
        the full log each time and deduplicate client-side (events are immutable
        and identified by ``run_id``/``phase``).
        """
        if self._node_event_log is None:
            return []

        events = self._node_event_log.events
        if not events:
            return []

        if not is_client_capable("incremental_streaming"):
            return [event.to_dict() for event in events]

        recent = events[self._last_sent_event_count :]
        self._last_sent_event_count = len(events)
        return [event.to_dict() for event in recent]

    def _append_chunk_to_ui_chat_log(
        self, message: BaseMessage, component_name: Optional[str] = None
    ) -> None:
        """Append a message chunk to the UI chat log.

        Processes incoming message chunks and either creates a new chat log entry
        or appends content to the existing last entry if it's an ongoing agent message.

        Args:
            message (BaseMessage): The message chunk to be processed and added to the log.
            component_name (Optional[str]): The component (graph node) that produced
                the chunk, so streamed output is attributable to a node. Only stamped
                on newly created entries; continuations inherit it from the entry they
                extend.
        """
        if not isinstance(message, AIMessageChunk):
            return

        self._replace_langchain_id_with_open_ai_id(message)
        self._accumulate_chunk(message, component_name)
        self._sync_streaming_tool_call_ui_chat_log(component_name)

    def _accumulate_chunk(
        self, message: AIMessageChunk, component_name: Optional[str] = None
    ) -> None:
        """Rebuild this message's AGENT text segments and server-tool cards from the accumulated content, where OpenAI's
        citations land after their search card."""
        if (
            self.latest_ai_message is not None
            and self.latest_ai_message.id == message.id
        ):
            self.latest_ai_message += message
        else:
            self.latest_ai_message = message
            self._created_agent_keys = set()

        content = self.latest_ai_message.content

        if isinstance(content, str):
            if content:
                self._upsert_agent_segment(message.id, content, component_name)
            return

        results = ServerToolResults(content)
        for segment in results.segments(message.id, streaming=True):
            if isinstance(segment, AgentTextSegment):
                self._upsert_agent_segment(segment.key, segment.text, component_name)
            else:
                self._upsert_server_tool_card(results, segment.block, component_name)

    def _upsert_agent_segment(
        self,
        message_id: Optional[str],
        raw_text: str,
        component_name: Optional[str],
    ) -> None:
        """Create or update the agent entry for one text segment."""
        safe_content = redact_secrets_for_ui(raw_text, tool_name="streaming")
        existing = self._find_ui_chat_log_entry(
            message_id, message_type=MessageTypeEnum.AGENT
        )
        if existing is not None:
            existing["content"] = safe_content
            return

        if message_id in self._created_agent_keys:
            return

        self._created_agent_keys.add(message_id)
        entry = UiChatLog(
            message_id=message_id,
            status=None,
            correlation_id=None,
            message_type=MessageTypeEnum.AGENT,
            message_sub_type=None,
            timestamp=datetime.now(timezone.utc).isoformat(),
            content=safe_content,
            tool_info=None,
            additional_context=None,
            component_name=component_name,
        )
        self.ui_chat_log.append(entry)

    def _upsert_server_tool_card(
        self,
        results: ServerToolResults,
        block: dict,
        component_name: Optional[str] = None,
    ) -> None:
        """Create the TOOL card for a server-tool call, or refresh its status and results."""
        if not block.get("id"):
            return

        entry = results.build_ui_chat_log(block, component_name=component_name)
        matching_chat_log_entry = self._find_ui_chat_log_entry(
            block["id"], message_type=MessageTypeEnum.TOOL
        )
        if matching_chat_log_entry is None:
            self.ui_chat_log.append(entry)
        else:
            # Every field derived from the block, which streams in piecemeal. The
            # timestamp is the card's creation time and stays put.
            matching_chat_log_entry["status"] = entry["status"]
            matching_chat_log_entry["tool_info"] = entry["tool_info"]
            matching_chat_log_entry["message_sub_type"] = entry["message_sub_type"]
            matching_chat_log_entry["content"] = entry["content"]

    def _find_ui_chat_log_entry(
        self,
        message_id: Optional[str],
        message_type: Optional[MessageTypeEnum] = None,
    ) -> Optional[UiChatLog]:
        """Find the most recent UI chat log entry matching an id (and optionally type).

        Entries are looked up by identity rather than assuming position (e.g. the last item), since other entries can be
        appended after an AGENT entry that is still being updated with more text.
        """
        if not message_id:
            return None

        for entry in reversed(self.ui_chat_log):
            if entry.get("message_id") != message_id:
                continue
            if message_type is not None and entry.get("message_type") != message_type:
                continue
            return entry

        return None

    def _sync_streaming_tool_call_ui_chat_log(
        self, component_name: Optional[str] = None
    ) -> None:
        """Create/update PENDING TOOL entries for tool calls as they stream in.

        Reads ``self.latest_ai_message.tool_calls``, which langchain keeps
        incrementally reconstructed (via best-effort partial-JSON parsing of
        ``tool_call_chunks``) as more of the tool call is streamed. Each tool call
        is upserted into the UI chat log, keyed by its (stable, provider-assigned)
        ``id`` so repeated calls for the same tool call update the same entry
        in place instead of appending duplicates.

        Tool calls without a name or id yet (not enough has streamed in to
        identify them) are skipped until that information is available.
        """
        if not is_client_capable("tool_call_streaming"):
            return

        if self.latest_ai_message is None:
            return

        tool_calls = getattr(self.latest_ai_message, "tool_calls", None)

        if not tool_calls:
            return

        for tool_call in tool_calls:
            tool_call_id = tool_call.get("id")
            tool_name = tool_call.get("name")
            if not tool_call_id or not tool_name:
                continue

            safe_args = redact_secrets_for_ui(
                tool_call.get("args") or {}, tool_name=tool_name
            )
            args_str = ", ".join(f"{key}={value}" for key, value in safe_args.items())
            content = (
                f"Using {tool_name}: {args_str}" if args_str else f"Using {tool_name}"
            )

            entry = self._find_ui_chat_log_entry(
                tool_call_id, message_type=MessageTypeEnum.TOOL
            )
            if entry is not None:
                entry["content"] = content
                entry["tool_info"] = ToolInfo(name=tool_name, args=safe_args)
            else:
                self.ui_chat_log.append(
                    UiChatLog(
                        message_id=tool_call_id,
                        status=ToolStatus.PENDING,
                        correlation_id=None,
                        message_type=MessageTypeEnum.TOOL,
                        message_sub_type=tool_name,
                        timestamp=datetime.now(timezone.utc).isoformat(),
                        content=content,
                        tool_info=ToolInfo(name=tool_name, args=safe_args),
                        additional_context=None,
                        component_name=component_name,
                    )
                )

    # OpenAI's response API returns the message start, and values with a resp_... ID
    #  instead of the LangChain ID. All streamed messages still contain a LangChain ID.
    # This causes the FE to not be able to match the streamed messages with the final message in the values.
    # This method ensures there is a consistent ID for the same message.
    def _replace_langchain_id_with_open_ai_id(self, message: BaseMessage):
        if message.id is None:
            return

        if message.id.startswith("resp_"):
            self.current_resp_id = message.id

        if message.id.startswith("lc_run") and self.current_resp_id:
            message.id = self.current_resp_id
