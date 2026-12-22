import asyncio
from typing import Any, Optional, cast

import structlog
from langchain_core.messages import BaseMessage, ToolCall, ToolMessage
from langchain_core.tools import BaseTool, ToolException
from pydantic import ValidationError

from duo_workflow_service.agent_platform.constants import NODE_ROLE_SEPARATOR
from duo_workflow_service.agent_platform.utils.exceptions import (
    TOOL_BLOCKED_BY_ADMINISTRATOR_RESULT,
    ToolBlockedByAdministratorError,
)
from duo_workflow_service.agent_platform.utils.tool_event_tracker import (
    ToolEventTracker,
)
from duo_workflow_service.agent_platform.v1.components.agent.nodes._base import (
    BaseAgentComponentNode,
)
from duo_workflow_service.agent_platform.v1.components.agent.nodes._loop_detection import (
    IDENTICAL_CALL_NUDGE,
    IDENTICAL_CALL_SKIPPED_UI_MESSAGE,
    IDENTICAL_CALL_WRAP_UP,
    IdenticalCallChain,
    inspect_identical_call_chain,
    nudge_message,
)
from duo_workflow_service.agent_platform.v1.components.agent.nodes._recovery import (
    InterruptedCallSettler,
)
from duo_workflow_service.agent_platform.v1.components.agent.nodes._session import (
    DEFAULT_SESSION_ID_KEY,
)
from duo_workflow_service.agent_platform.v1.components.agent.nodes.agent_node import (
    AgentStuckError,
)
from duo_workflow_service.agent_platform.v1.components.agent.ui_log import (
    UILogEventsAgent,
    UILogWriterAgentTools,
)
from duo_workflow_service.agent_platform.v1.state import FlowState
from duo_workflow_service.agent_platform.v1.state.base import (
    BaseIOKey,
    IOKey,
    RuntimeIOKey,
)
from duo_workflow_service.agent_platform.v1.ui_log import UIHistory
from duo_workflow_service.entities.server_tool_blocks import (
    SEARCH_LIMIT_REACHED_CARD_TEXT,
)
from duo_workflow_service.monitoring import duo_workflow_metrics
from duo_workflow_service.security.prompt_security import SecurityException
from duo_workflow_service.security.scanner_factory import apply_security_scanning
from duo_workflow_service.tools.toolset import MalformedToolCallError, Toolset
from duo_workflow_service.tools.web_search import (
    SEARCH_LIMIT_REACHED_NOTICE,
    mark_next_call_unbilled,
    operation_type_after,
    searches_over_limit,
)
from lib.context import (
    is_orbit_tool,
    orbit_tool_call_count,
    record_tool_calls,
    running_tool_call,
    total_tool_call_count,
)
from lib.context.tool_call_recorder import (
    tool_call_recorder,
)
from lib.hidden_layer_log import set_hidden_layer_log_context
from lib.internal_events.event_enum import EventEnum

__all__ = ["ToolNode"]

# Unheeded loop-guard nudges before the message escalates to a wrap-up instruction.
IDENTICAL_CALL_MAX_NUDGES = 2


class ToolNode(BaseAgentComponentNode):
    """LangGraph node that executes tool calls from the last AIMessage in conversation history.

    All state interactions are performed exclusively through ``IOKey`` instances,
    following the Flow Registry guideline of avoiding direct state dictionary
    access.

    The conversation-history ``IOKey`` is resolved dynamically at runtime via
    ``conversation_history_key``.  This supports both the common case (static key
    wrapped in a ``RuntimeIOKey`` by the caller) and the supervisor case where
    the key is only known at runtime.

    ``component_name`` is embedded in ``UiChatLog`` entries via the ``ui_history``
    writer (see ``agent_tools_ui_log_writer_class``).  The node itself does not
    store or forward ``component_name`` — it is the writer's responsibility.

    Args:
        name: LangGraph node name.
        conversation_history_key: ``RuntimeIOKey`` that resolves the
            conversation-history ``IOKey`` at runtime.
        toolset: Collection of tools available for execution.
        ui_history: UI log history writer for tool execution events.  Must be
            constructed with a writer that already has ``component_name`` bound
            (e.g. via ``agent_tools_ui_log_writer_class``).
        session_id_key: ``IOKey`` resolving the active subsession ID.
        interrupted_call_settler: Settles the card of each call a recovering turn skips. Without one it settles none.
    """

    def __init__(
        self,
        *,
        name: str,
        toolset: Toolset,
        ui_history: UIHistory[UILogWriterAgentTools, UILogEventsAgent],
        conversation_history_key: RuntimeIOKey,
        tracker: ToolEventTracker,
        session_id_key: BaseIOKey = DEFAULT_SESSION_ID_KEY,
        identical_call_limit: int = 0,
        identical_call_max_wrap_up_retries: int = 3,
        halt_on_denied_tool: bool = True,
        interrupted_call_settler: Optional[InterruptedCallSettler] = None,
    ):
        super().__init__(
            name=name,
            conversation_history_key=conversation_history_key,
            session_id_key=session_id_key,
        )
        self._toolset = toolset
        self._logger = structlog.stdlib.get_logger("agent_platform")
        self._ui_history = ui_history
        self._tracker = tracker
        self._identical_call_limit = identical_call_limit
        self._identical_call_max_wrap_up_retries = identical_call_max_wrap_up_retries
        self._halt_on_denied_tool = halt_on_denied_tool
        self._interrupted_call_settler = interrupted_call_settler

    async def _run(self, state: FlowState, runtime: Any = None) -> dict:
        history_iokey = self._history_iokey(state)
        conversation_history = history_iokey.value_from_state(state) or []
        session_id = self._session_id(state)

        # TODO: add ability to register all tool calls in a follow up
        # context = state["context"].get(self.component_name, {})
        # context.setdefault("tool_calls", [])

        last_message = conversation_history[-1]
        tool_calls = getattr(last_message, "tool_calls", [])

        blocked_names = [
            tool_call["name"]
            for tool_call in tool_calls
            if tool_call["name"] not in self._toolset
            and tool_call["name"] in self._toolset.denied_tools
        ]
        if blocked_names:
            for blocked_name in blocked_names:
                self._tracker.track_tool_governance_event(
                    event_name=EventEnum.WORKFLOW_TOOL_BLOCKED,
                    tool_name=blocked_name,
                )
            if self._halt_on_denied_tool:
                raise ToolBlockedByAdministratorError(blocked_names)

        # Identical-loop guard runs before the counters below so skipped calls are
        # not recorded as executed.
        if tool_calls and self._identical_call_limit > 0:
            chain = inspect_identical_call_chain(conversation_history)
            if chain.repeats >= self._identical_call_limit and chain.results_identical:
                return self._handle_identical_call_loop(
                    history_iokey, conversation_history, tool_calls, chain, session_id
                )

        over_limit = searches_over_limit(
            conversation_history, tool_calls, self._toolset
        )

        # Counters are incremented here, in the parent task's context, because
        # asyncio.gather runs each coroutine as a Task with its own context copy:
        # ContextVar writes inside a task never propagate back to the caller.
        for index, tool_call in enumerate(tool_calls):
            if tool_call["name"] in self._toolset and index not in over_limit:
                total_tool_call_count.set(total_tool_call_count.get() + 1)
                if is_orbit_tool(tool_call["name"]):
                    orbit_tool_call_count.set(orbit_tool_call_count.get() + 1)

        tools_responses = await self._execute_tool_calls(
            tool_calls, session_id, over_limit
        )
        self._mark_unbilled_follow_up(
            conversation_history, tool_calls, tools_responses, over_limit
        )

        # Recorded after execution because the repeat metrics key on the result
        # as well as the call: an identical call returning an identical result is
        # a stuck agent, whereas a changing result is legitimate polling. Scoped
        # to calls that actually ran, matching the counters above.
        record_tool_calls(
            [
                (tool_call["name"], tool_call.get("args", {}), response.content)
                for index, (tool_call, response) in enumerate(
                    zip(tool_calls, tools_responses)
                )
                if tool_call["name"] in self._toolset and index not in over_limit
            ]
        )

        # If any todo_write call was made, write its args to state so downstream
        # components can read the task list.
        # Component name is derived from the node name (format: "<component>#<role>").
        context_updates: dict = {}
        component_name = self.name.split(NODE_ROLE_SEPARATOR)[0]
        for tool_call in tool_calls:
            if tool_call["name"] == "todo_write":
                context_updates = {
                    "context": {
                        component_name: {"last_todo_write": tool_call.get("args", {})}
                    }
                }

        # Append tool responses to existing history for replace-based reducer.
        # The reducer will replace this component's conversation history with
        # the complete list returned here.
        return {
            **self._ui_history.pop_state_updates(),
            **history_iokey.to_nested_dict(conversation_history + tools_responses),
            **context_updates,
        }

    def _skip_for_recovery(self, state: FlowState) -> dict:
        """Run none of the calls, because the user interrupted them and the turn is being recovered.

        The turn these calls belong to stopped, failed or lost its run, and the entry continued it from where it ended
        with ``status = RECOVERY``. A tool that ran now would act on what the user just stepped in to stop, so the node
        answers nothing and leaves the history as it is: the agent that claims the message closes each open
        call as interrupted when it renders its history, so the model reads the calls as unanswered and then the
        message.

        Each call's card is settled, as the agent does for a call no node reached (see ``InterruptedCallSettler``).
        """
        settler = self._interrupted_call_settler
        if settler is None:
            return {}
        self._logger.info(
            "Skipping tool calls: the turn is being recovered",
            tool_names=", ".join(call["name"] for call in settler.open_calls(state)),
        )
        settler.settle(state, self._ui_history)
        return self._ui_history.pop_state_updates()

    def _handle_identical_call_loop(
        self,
        history_iokey: IOKey,
        conversation_history: list[BaseMessage],
        tool_calls: list[dict],
        chain: IdenticalCallChain,
        session_id: Optional[str],
    ) -> dict:
        """Skip execution of a repeated identical tool-call batch and nudge the agent instead.

        One ToolMessage is returned per dangling tool_call_id. After
        ``IDENTICAL_CALL_MAX_NUDGES`` unheeded nudges the content escalates to a
        wrap-up instruction. After ``identical_call_max_wrap_up_retries`` unheeded
        wrap-ups the run ends with ``AgentStuckError``, the same contract
        ``AgentNode`` applies to its own wrap-up; without it the wrap-up would
        repeat every cycle until ``max_cycles``.

        A FAILURE UI entry is logged per skipped call under its tool_call_id: the
        notifier streams a PENDING card for each call as the chunk arrives and only
        replaces it with an entry carrying the same message_id, so without this the
        card would spin until the session ends.
        """
        escalated = chain.nudges >= IDENTICAL_CALL_MAX_NUDGES
        ignored_wrap_ups = max(chain.nudges - IDENTICAL_CALL_MAX_NUDGES, 0)
        tool_names = ", ".join(tool_call["name"] for tool_call in tool_calls)
        self._logger.warning(
            "Skipping repeated identical tool calls and nudging the agent",
            tool_names=tool_names,
            consecutive_count=chain.repeats,
            limit=self._identical_call_limit,
            nudges_sent=chain.nudges,
            escalated=escalated,
            ignored_wrap_ups=ignored_wrap_ups,
            max_wrap_up_retries=self._identical_call_max_wrap_up_retries,
        )

        if ignored_wrap_ups >= self._identical_call_max_wrap_up_retries:
            raise AgentStuckError(
                f"Agent '{self.name}' is stuck: repeated the same {tool_names} call "
                f"{chain.repeats} times in a row and ignored the wrap-up instruction "
                f"{ignored_wrap_ups} times, exceeding the maximum of "
                f"{self._identical_call_max_wrap_up_retries} retries."
            )

        if escalated:
            content = IDENTICAL_CALL_WRAP_UP
        else:
            content = IDENTICAL_CALL_NUDGE.format(
                tool_name=tool_names, count=chain.repeats
            )

        for tool_call in tool_calls:
            tool = self._toolset.get(tool_call["name"])
            if tool is None:
                continue
            self._ui_history.log.error(
                tool=tool,
                tool_call_args=tool_call.get("args", {}),
                message=IDENTICAL_CALL_SKIPPED_UI_MESSAGE.format(tool_name=tool.name),
                event=UILogEventsAgent.ON_TOOL_EXECUTION_FAILED,
                message_id=tool_call.get("id"),
                subsession_id=session_id,
            )

        nudge_responses = [
            nudge_message(content, tool_call.get("id")) for tool_call in tool_calls
        ]
        return {
            **self._ui_history.pop_state_updates(),
            **history_iokey.to_nested_dict(conversation_history + nudge_responses),
        }

    async def _execute_tool_calls(
        self,
        tool_calls: list[dict],
        session_id: Optional[str],
        over_limit: frozenset[int] = frozenset(),
    ) -> list[ToolMessage]:
        """Run tool_calls concurrently, preserving order and cancellation safety.

        Uses return_exceptions=True so a failing tool doesn't cancel its siblings, matching the old sequential loop's
        resilience; all other failures are logged and the first is re-raised. If the outer task is cancelled mid-gather
        (e.g. the gRPC client stream closes), the inner tasks are cancelled and awaited before re-raising, so none are
        left running when the event loop shuts down — this is what caused the "Event loop is closed" production
        incident.
        """
        tasks = [
            asyncio.create_task(
                self._skip_search_over_limit(tc, session_id)
                if index in over_limit
                else self._execute_one(tc, session_id)
            )
            for index, tc in enumerate(tool_calls)
        ]
        try:
            results = await asyncio.gather(*tasks, return_exceptions=True)
        except asyncio.CancelledError:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            raise

        errors = [result for result in results if isinstance(result, BaseException)]
        for error in errors[1:]:
            self._logger.error(f"Concurrent tool call failed: {error!r}")
        if errors:
            raise errors[0]

        # All BaseException entries were raised above, so every remaining item is a ToolMessage.
        return list(results)  # type: ignore[arg-type]

    async def _skip_search_over_limit(
        self, tool_call: dict, session_id: Optional[str]
    ) -> ToolMessage:
        self._ui_history.log.error(
            tool=self._toolset[tool_call["name"]],
            tool_call_args=tool_call.get("args", {}),
            message=SEARCH_LIMIT_REACHED_CARD_TEXT,
            event=UILogEventsAgent.ON_TOOL_EXECUTION_FAILED,
            message_id=tool_call.get("id"),
            subsession_id=session_id,
        )
        return ToolMessage(
            content=SEARCH_LIMIT_REACHED_NOTICE, tool_call_id=tool_call.get("id")
        )

    async def _execute_one(
        self, tool_call: dict, session_id: Optional[str]
    ) -> ToolMessage:
        tool_name = tool_call["name"]
        tool_call_args = tool_call.get("args", {})
        tool_call_id = tool_call.get("id")

        if tool_name not in self._toolset:
            response: str | list | dict = (
                TOOL_BLOCKED_BY_ADMINISTRATOR_RESULT.format(tool_name=tool_name)
                if tool_name in self._toolset.denied_tools
                else f"Tool {tool_name} not found"
            )
        else:
            response = await self._execute_tool(
                tool=self._toolset[tool_name],
                tool_call_args=tool_call_args,
                tool_call_id=tool_call_id,
                session_id=session_id,
            )

        if not isinstance(response, (str, list, dict)):
            raise ValueError(f"Invalid response type for tool {tool_name}: {response}")

        tool = self._toolset.get(tool_name)
        sanitized = self._sanitize_response(
            response=response,
            tool_name=tool_name,
            tool_call_args=tool_call_args,
            tool=tool,
            tool_call_id=tool_call_id,
            session_id=session_id,
        )
        return ToolMessage(
            content=sanitized,  # type: ignore[arg-type]
            tool_call_id=tool_call_id,
        )

    def _mark_unbilled_follow_up(
        self,
        history: list[BaseMessage],
        tool_calls: list[dict],
        responses: list[ToolMessage],
        over_limit: frozenset[int],
    ) -> None:
        """Mark the results when the next call is the one AgentCore search adds.

        A call with invalid arguments is billed, as in chat.
        """
        if operation_type_after([*history, *responses], self._toolset) and all(
            index in over_limit or self._valid_call(tool_call)
            for index, tool_call in enumerate(tool_calls)
        ):
            for response in responses:
                mark_next_call_unbilled(response)

    def _valid_call(self, tool_call: dict) -> bool:
        """Whether the call is valid with the flow's tool options applied, as the tool runs it."""
        try:
            args = self._toolset.resolve_tool_args(
                tool_call["name"], tool_call.get("args", {}), log_event=False
            )
            self._toolset.validate_tool_call(
                cast(ToolCall, {**tool_call, "args": args})
            )
        except (MalformedToolCallError, ToolException):
            return False
        return True

    async def _execute_tool(
        self,
        tool_call_args: dict[str, Any],
        tool: BaseTool,
        tool_call_id: Optional[str] = None,
        session_id: Optional[str] = None,
    ) -> str:
        # Reserved before the first `await`: tasks start in call order, so the
        # recorded order is the call order whatever order the calls finish in.
        # An entry whose task is cancelled mid-call stays `ok=False`.
        recorder = tool_call_recorder.get()
        reservation = (
            recorder.reserve(tool.name, tool_call_args)
            if recorder is not None
            and tool.name in recorder.allowed
            and isinstance(tool_call_args, dict)
            else None
        )
        try:
            tool_call_args = self._toolset.resolve_tool_args(tool.name, tool_call_args)
            with (
                duo_workflow_metrics.time_tool_call(
                    tool_name=tool.name, flow_type=self._tracker.flow_type.value
                ),
                running_tool_call(tool_call_id, tool.name),
            ):
                # A bare args dict silently yields tool_call_id=None in on_tool_start,
                # breaking approval_source lookup in the audit callback handler; wrap as a
                # ToolCall dict instead. That also makes ainvoke wrap the result in a
                # ToolMessage (langchain_core's _format_output), so unwrap it back to raw
                # content. Note: a dict/list-returning tool would come back JSON-stringified
                # here instead of its raw shape; none does today.
                tool_call_result = await tool.ainvoke(
                    {
                        "name": tool.name,
                        "args": tool_call_args,
                        "id": tool_call_id,
                        "type": "tool_call",
                    }
                )
            if reservation is not None:
                reservation.complete(
                    tool_call_args,
                    ok=not (
                        isinstance(tool_call_result, ToolMessage)
                        and tool_call_result.status == "error"
                    ),
                )
            if isinstance(tool_call_result, ToolMessage):
                tool_call_result = tool_call_result.content

            self._tracker.track_internal_event(
                event_name=EventEnum.WORKFLOW_TOOL_SUCCESS,
                tool_name=tool.name,
            )

            self._tracker.track_merge_request_created(
                tool_name=tool.name, tool_response=tool_call_result
            )

            if is_orbit_tool(tool.name):
                self._tracker.track_internal_event(
                    event_name=EventEnum.ORBIT_DAP_TOOL_CALLED,
                    tool_name=tool.name,
                )

            self._ui_history.log.success(
                tool=tool,
                tool_call_args=tool_call_args,
                event=UILogEventsAgent.ON_TOOL_EXECUTION_SUCCESS,
                tool_response=tool_call_result,
                message_id=tool_call_id,
                subsession_id=session_id,
            )

            return tool_call_result
        except Exception as e:
            if reservation is not None:
                reservation.complete(tool_call_args, ok=False)
            response = getattr(e, "response", None)
            self._ui_history.log.error(
                tool=tool,
                tool_call_args=tool_call_args,
                event=UILogEventsAgent.ON_TOOL_EXECUTION_FAILED,
                tool_response=f"{e!s} {response}" if response else str(e),
                message_id=tool_call_id,
                subsession_id=session_id,
            )

            if isinstance(e, TypeError):
                err_format = self._tracker.handle_type_error_response(
                    tool=tool, error=e
                )
            elif isinstance(e, ValidationError):
                err_format = self._tracker.handle_validation_error(
                    tool_name=tool.name, error=e
                )
            else:
                err_format = self._tracker.handle_execution_error(
                    tool_name=tool.name, error=e
                )

            if is_orbit_tool(tool.name):
                self._tracker.track_internal_event(
                    event_name=EventEnum.ORBIT_DAP_TOOL_FAILED,
                    tool_name=tool.name,
                    extra={
                        "error": str(e),
                        "error_type": type(e).__name__,
                    },
                )

            return err_format

    def _sanitize_response(
        self,
        response: str | dict | list,
        tool_name: str,
        tool_call_args: dict[str, Any],
        tool: BaseTool | None = None,
        tool_call_id: Optional[str] = None,
        session_id: Optional[str] = None,
    ) -> str | dict | list:
        set_hidden_layer_log_context(tool_name, tool_call_args)
        try:
            trust_level = getattr(tool, "trust_level", None)
            return apply_security_scanning(
                response=response,
                tool_name=tool_name,
                trust_level=trust_level,
            )
        except SecurityException as e:
            self._logger.error(f"Security validation failed for tool {tool_name}: {e}")
            error_message = e.format_user_message(tool_name)
            if tool is not None:
                self._ui_history.log.error(
                    tool=tool,
                    tool_call_args={},
                    message=error_message,
                    event=UILogEventsAgent.ON_TOOL_EXECUTION_FAILED,
                    message_id=tool_call_id,
                    subsession_id=session_id,
                )
            return error_message
