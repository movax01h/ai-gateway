import json
from enum import Enum
from typing import Any, NoReturn, Optional

import structlog
from langchain_core.messages import HumanMessage, ToolMessage
from langchain_core.tools import BaseTool, ToolException
from pydantic import ValidationError

from duo_workflow_service.agent_platform.utils.exceptions import (
    ToolBlockedByAdministratorError,
)
from duo_workflow_service.agent_platform.utils.tool_event_tracker import (
    ToolEventTracker,
)
from duo_workflow_service.agent_platform.v1.components.one_off.ui_log import (
    UILogEventsOneOff,
    UILogWriterOneOffTools,
)
from duo_workflow_service.agent_platform.v1.state import (
    FlowState,
    IOKey,
    merge_nested_dict,
)
from duo_workflow_service.agent_platform.v1.ui_log import UIHistory
from duo_workflow_service.entities.native_web_history import answer_text
from duo_workflow_service.entities.server_tool_blocks import (
    SEARCH_LIMIT_REACHED_CARD_TEXT,
)
from duo_workflow_service.entities.state import ApprovalSource
from duo_workflow_service.monitoring import duo_workflow_metrics
from duo_workflow_service.security.prompt_security import SecurityException
from duo_workflow_service.security.scanner_factory import apply_security_scanning
from duo_workflow_service.tools.toolset import Toolset
from duo_workflow_service.tools.web_search import (
    SEARCH_LIMIT_REACHED_NOTICE,
    searches_over_limit,
)
from lib.context import record_approval_source, running_tool_call
from lib.hidden_layer_log import set_hidden_layer_log_context
from lib.internal_events.event_enum import EventEnum

# Routing sentinels used by OneOffComponent._tools_router() to determine next step.
# Defined at module level so they remain accessible even when the class is patched in tests.
SUCCESS_SENTINEL = "completed successfully"
ATTEMPTS_REMAINING_SENTINEL = "attempts remaining"
MAX_ATTEMPTS_SENTINEL = "0 attempts remaining"

# Prefix of the no-tool-calls feedback message; used in tests to assert content.
NO_TOOL_CALLS_FEEDBACK_PREFIX = (
    "Your last response failed to generate the requested tool calls"
)


class ToolExecutionStatus(str, Enum):
    """Status values returned by tool execution."""

    SUCCESS = "success"
    ERROR = "error"


class ToolNodeWithErrorCorrection:  # pylint: disable=too-many-instance-attributes
    """Enhanced ToolNode that tracks errors and provides feedback for correction loops."""

    def __init__(
        self,
        *,
        name: str,
        component_name: str,
        toolset: Toolset,
        ui_history: UIHistory[UILogWriterOneOffTools, UILogEventsOneOff],
        max_correction_attempts: int = 3,
        tool_calls_key: IOKey | None = None,
        tool_responses_key: IOKey | None = None,
        execution_result_key: IOKey | None = None,
        conversation_history_key: IOKey,
        tracker: ToolEventTracker,
    ):
        self.name = name
        self._component_name = component_name
        self._toolset = toolset
        self._logger = structlog.stdlib.get_logger("agent_platform")
        self._ui_history = ui_history
        self.max_correction_attempts = max_correction_attempts
        self.tool_calls_key = tool_calls_key
        self.tool_responses_key = tool_responses_key
        self.execution_result_key = execution_result_key
        self._conversation_history_key = conversation_history_key
        self._tracker = tracker

    def _handle_empty_toolset(self, conversation_history: list) -> dict[str, Any]:
        """Handle the case when toolset is empty.

        Args:
            conversation_history: Current conversation history

        Returns:
            State update dict with error message
        """
        result: dict[str, Any] = {**self._ui_history.pop_state_updates()}

        human_message = HumanMessage(
            content=(
                "The agent has no tools configured. "
                f"Review agent privileges configuration. {MAX_ATTEMPTS_SENTINEL}"
            )
        )
        conversation_history_dict = self._conversation_history_key.to_nested_dict(
            conversation_history + [human_message]
        )
        result = merge_nested_dict(result, conversation_history_dict)

        if self.execution_result_key:
            status_dict = self.execution_result_key.to_nested_dict("failed")
            result = merge_nested_dict(result, status_dict)

        return result

    def _handle_no_tool_calls(
        self,
        conversation_history: list,
        context: dict[str, Any],
        context_dict: dict[str, Any],
        attempts: int,
    ) -> dict[str, Any]:
        """Handle the case when no tool calls are present.

        Args:
            conversation_history: Current conversation history
            context: Current context dictionary
            context_dict: Nested context dictionary for merging
            attempts: Current correction attempt count

        Returns:
            State update dict with error feedback
        """
        last_message = conversation_history[-1] if conversation_history else None
        if last_message:
            # The stored completion carries `to_history` notes, which aren't the model's reasoning.
            reasoning_content = answer_text(last_message)
            if reasoning_content:
                self._ui_history.log.warning(
                    message=reasoning_content,
                    event=UILogEventsOneOff.ON_AGENT_REASONING,
                    message_id=getattr(last_message, "id", None),
                )

        result: dict[str, Any] = {**self._ui_history.pop_state_updates()}
        feedback_message = (
            f"{NO_TOOL_CALLS_FEEDBACK_PREFIX}. If you were unable to "
            "generate tool calls because you encountered an unresolvable blocker (e.g., authentication "
            "errors, missing credentials, unavailable external resources, or environmental constraints "
            "beyond the scope of available tools), summarize what was completed, what failed, and why — "
            "then stop. Do not attempt further tool calls. If your last response failed to generate tool "
            "calls due to a transient issue (e.g., a formatting error, hallucination, or network "
            "interruption), you MUST retry and generate valid tool calls now to continue your assignment."
        )
        error_feedback = self._create_error_feedback(
            [feedback_message], [], attempts + 1, context
        )

        conversation_history_dict = self._conversation_history_key.to_nested_dict(
            conversation_history + [error_feedback]
        )
        result = merge_nested_dict(result, conversation_history_dict)
        result = merge_nested_dict(result, context_dict)

        # If we are out of attempts then update execution status to failed
        if attempts + 1 >= self.max_correction_attempts and self.execution_result_key:
            status_dict = self.execution_result_key.to_nested_dict("failed")
            result = merge_nested_dict(result, status_dict)

        return result

    async def _execute_all_tool_calls(
        self,
        tool_calls: list[dict],
        conversation_history: list,
        result: dict[str, Any],
    ) -> tuple[list[ToolMessage], dict[str, Any]]:
        """Execute all tool calls and return responses.

        Args:
            tool_calls: List of tool calls to execute
            conversation_history: Current conversation history
            result: Current result dictionary to update

        Returns:
            Tuple of (tool_responses, updated_result)
        """
        tool_responses = []
        over_limit = searches_over_limit(
            conversation_history, tool_calls, self._toolset
        )

        # Execute each tool call
        for index, tool_call in enumerate(tool_calls):
            tool_name = tool_call["name"]
            tool_call_args = tool_call.get("args", {})
            tool_call_id = tool_call.get("id")

            if index in over_limit:
                self._ui_history.log.error(
                    tool=self._toolset[tool_name],
                    tool_call_args=tool_call_args,
                    message=SEARCH_LIMIT_REACHED_CARD_TEXT,
                    event=UILogEventsOneOff.ON_TOOL_EXECUTION_FAILED,
                    message_id=tool_call_id,
                )
                tool_responses.append(
                    ToolMessage(
                        content=SEARCH_LIMIT_REACHED_NOTICE, tool_call_id=tool_call_id
                    )
                )
                continue

            if tool_name not in self._toolset:
                response = f"Tool {tool_name} not found"
                status = ToolExecutionStatus.ERROR
            else:
                self._ui_history.log._log_tool_call_input(
                    tool=self._toolset[tool_name],
                    tool_call_args=tool_call_args,
                    event=UILogEventsOneOff.ON_TOOL_CALL_INPUT,
                )

                response, status = await self._execute_tool(
                    tool=self._toolset[tool_name],
                    tool_call_args=tool_call_args,
                    tool_call_id=tool_call_id,
                )

            tool = self._toolset.get(tool_name)
            set_hidden_layer_log_context(tool_name, tool_call_args)
            sanitized = self._sanitize_response(
                response=response,
                tool_name=tool_name,
                tool=tool,
                tool_call_id=tool_call_id,
            )
            tool_responses.append(
                ToolMessage(
                    content=sanitized,  # type: ignore[arg-type]
                    tool_call_id=tool_call_id,
                    status=status,
                )
            )

        # Build base result with tool responses in conversation history
        conversation_history_dict = self._conversation_history_key.to_nested_dict(
            conversation_history + tool_responses
        )
        result = merge_nested_dict(result, conversation_history_dict)

        # Store tool calls and responses using IOKeys if provided
        if self.tool_calls_key and tool_calls:
            tool_calls_dict = self.tool_calls_key.to_nested_dict(tool_calls)
            result = merge_nested_dict(result, tool_calls_dict)
        if self.tool_responses_key and tool_responses:
            tool_responses_dict = self.tool_responses_key.to_nested_dict(tool_responses)
            result = merge_nested_dict(result, tool_responses_dict)

        # Flush UI log entries accumulated during tool execution into the result so
        # downstream state includes on_tool_call_input / on_tool_execution_success /
        # on_tool_execution_failed entries — without this, every tool log from a
        # successful OneOff run is silently dropped.
        result = merge_nested_dict(result, self._ui_history.pop_state_updates())

        return tool_responses, result

    def _handle_tool_execution_errors(
        self,
        errors: list[str],
        tool_calls: list[dict],
        tool_responses: list[ToolMessage],
        conversation_history: list,
        context: dict[str, Any],
        context_dict: dict[str, Any],
        attempts: int,
        result: dict[str, Any],
    ) -> dict[str, Any]:
        """Handle tool execution errors.

        Args:
            errors: List of error messages
            tool_calls: List of tool calls that were executed
            tool_responses: List of tool responses
            conversation_history: Current conversation history
            context: Current context dictionary
            context_dict: Nested context dictionary for merging
            attempts: Current correction attempt count
            result: Current result dictionary to update

        Returns:
            State update dict with error feedback
        """
        # Create error feedback message for LLM
        error_feedback = self._create_error_feedback(
            errors, tool_calls, attempts + 1, context
        )

        # Update conversation_history with error feedback appended
        conversation_history_dict = self._conversation_history_key.to_nested_dict(
            conversation_history + tool_responses + [error_feedback]
        )
        result = merge_nested_dict(result, conversation_history_dict)

        # Update context with correction attempts
        result = merge_nested_dict(result, context_dict)

        # If we are out of attempts then update execution status to failed
        if attempts + 1 >= self.max_correction_attempts and self.execution_result_key:
            status_dict = self.execution_result_key.to_nested_dict("failed")
            result = merge_nested_dict(result, status_dict)

        return result

    def _handle_tool_execution_success(
        self,
        tool_responses: list[ToolMessage],
        conversation_history: list,
        attempts: int,
        result: dict[str, Any],
    ) -> dict[str, Any]:
        """Handle successful tool execution.

        Args:
            tool_responses: List of tool responses
            conversation_history: Current conversation history
            attempts: Current correction attempt count
            result: Current result dictionary to update

        Returns:
            State update dict with success message
        """
        # Store parsed responses for deterministic downstream access
        if tool_responses:
            parsed = {}
            for resp in tool_responses:
                try:
                    content = (
                        json.loads(resp.content)
                        if isinstance(resp.content, str)
                        else resp.content
                    )
                    if isinstance(content, dict):
                        parsed.update(content)
                except (json.JSONDecodeError, TypeError):
                    pass
            if parsed:
                parsed_key = IOKey(
                    target="context",
                    subkeys=[self._component_name, "parsed_responses"],
                )
                result = merge_nested_dict(result, parsed_key.to_nested_dict(parsed))

        # Success - create success message in conversation_history
        success_message = HumanMessage(
            content=f"Tool execution {SUCCESS_SENTINEL} after {attempts} correction attempts."
        )

        # Update conversation_history with success message appended
        conversation_history_dict = self._conversation_history_key.to_nested_dict(
            conversation_history + tool_responses + [success_message]
        )
        result = merge_nested_dict(result, conversation_history_dict)

        # Add success to execution status key
        if self.execution_result_key:
            status_dict = self.execution_result_key.to_nested_dict("success")
            result = merge_nested_dict(result, status_dict)

        return result

    def _halt_on_denied_tools(self, tool_names: list[str]) -> NoReturn:
        for tool_name in tool_names:
            self._tracker.track_tool_governance_event(
                event_name=EventEnum.WORKFLOW_TOOL_BLOCKED,
                tool_name=tool_name,
            )
        raise ToolBlockedByAdministratorError(tool_names)

    async def run(self, state: FlowState) -> dict[str, Any]:
        """Execute tools with error correction tracking."""
        result: dict[str, Any] = {}

        # Get conversation history (needed for replace-mode reducer)
        conversation_history = (
            self._conversation_history_key.value_from_state(state) or []
        )

        if len(self._toolset) == 0:
            if self._toolset.denied_tools:
                self._halt_on_denied_tools(sorted(self._toolset.denied_tools))
            return self._handle_empty_toolset(conversation_history)

        # Get current context for error tracking
        context = state.get("context", {}).get(self._component_name, {})
        context_dict = IOKey(
            target="context", subkeys=[self._component_name]
        ).to_nested_dict(context)
        attempts = context.get("correction_attempts", 0)

        # Get tool calls from the last message
        last_message = conversation_history[-1] if conversation_history else None
        tool_calls = getattr(last_message, "tool_calls", []) if last_message else []

        # When LLM decides it cannot continue because of technical/tool limitations
        if not tool_calls:
            return self._handle_no_tool_calls(
                conversation_history, context, context_dict, attempts
            )

        blocked_names = [
            tool_call["name"]
            for tool_call in tool_calls
            if tool_call["name"] not in self._toolset
            and tool_call["name"] in self._toolset.denied_tools
        ]
        if blocked_names:
            self._halt_on_denied_tools(blocked_names)

        # Execute all tool calls
        tool_responses, result = await self._execute_all_tool_calls(
            tool_calls, conversation_history, result
        )

        # Check for errors in tool responses
        errors = self._extract_errors_from_responses(tool_responses)

        if errors:
            return self._handle_tool_execution_errors(
                errors,
                tool_calls,
                tool_responses,
                conversation_history,
                context,
                context_dict,
                attempts,
                result,
            )

        return self._handle_tool_execution_success(
            tool_responses, conversation_history, attempts, result
        )

    async def _execute_tool(
        self,
        tool_call_args: dict[str, Any],
        tool: BaseTool,
        tool_call_id: Optional[str] = None,
    ) -> tuple[str, ToolExecutionStatus]:
        """Execute a tool with error handling and tracking.

        Returns:
            tuple[str, ToolExecutionStatus]: (response_content, status)
        """
        try:
            # The one-off component never routes tool calls through an approval node;
            # attribute this config-authorized call before invoking, so the
            # ToolInvokedEvent the callback handler emits carries the source. A falsy
            # tool_call_id no-ops here, so no branch is needed.
            record_approval_source(tool_call_id, ApprovalSource.PREAPPROVED_CONFIG)
            tool_call_args = self._toolset.resolve_tool_args(tool.name, tool_call_args)

            with (
                duo_workflow_metrics.time_tool_call(
                    tool_name=tool.name, flow_type=self._tracker.flow_type.value
                ),
                running_tool_call(tool_call_id, tool.name),
            ):
                # Wrap as a ToolCall dict (not bare args) so tool_call_id threads through
                # to on_tool_start for approval_source lookup; unwrap the resulting
                # ToolMessage back to raw content to preserve this method's str return
                # contract. Note: a dict/list-returning tool would come back
                # JSON-stringified here instead of its raw shape; none does today.
                tool_call_result = await tool.ainvoke(
                    {
                        "name": tool.name,
                        "args": tool_call_args,
                        "id": tool_call_id,
                        "type": "tool_call",
                    }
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

            self._ui_history.log.success(
                tool=tool,
                tool_call_args=tool_call_args,
                event=UILogEventsOneOff.ON_TOOL_EXECUTION_SUCCESS,
                tool_response=tool_call_result,
                message_id=tool_call_id,
            )

            return tool_call_result, ToolExecutionStatus.SUCCESS
        except Exception as e:
            response = getattr(e, "response", None)
            self._ui_history.log.error(
                tool=tool,
                tool_call_args=tool_call_args,
                event=UILogEventsOneOff.ON_TOOL_EXECUTION_FAILED,
                tool_response=f"{e!s} {response}" if response else str(e),
                message_id=tool_call_id,
            )
            if isinstance(e, ToolException):
                err_format = self._tracker.handle_tool_exception(
                    tool_name=tool.name, error=e
                )
            elif isinstance(e, TypeError):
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

            return err_format, ToolExecutionStatus.ERROR

    def _sanitize_response(
        self,
        response: str | dict | list,
        tool_name: str,
        tool: BaseTool | None = None,
        tool_call_id: Optional[str] = None,
    ) -> str | dict | list:
        """Sanitize tool response for security."""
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
                    event=UILogEventsOneOff.ON_TOOL_EXECUTION_FAILED,
                    message_id=tool_call_id,
                )
            return error_message

    def _extract_errors_from_responses(
        self, tool_responses: list[ToolMessage]
    ) -> list[str]:
        """Extract error messages from tool responses by checking status field.

        Returns:
            list[str]: List of error messages from responses with status="error".
        """
        errors = []

        for response in tool_responses:
            if response.status == ToolExecutionStatus.ERROR.value:
                if isinstance(response.content, str):
                    errors.append(response.content)
                elif isinstance(response.content, list):
                    errors.append(" ".join(str(item) for item in response.content))
                else:
                    errors.append(str(response.content))

        return errors

    def _create_error_feedback(
        self,
        errors: list[str],
        tool_calls: list[dict],
        attempt_count: int,
        context: dict[str, Any],
    ) -> HumanMessage:
        """Create detailed error feedback for LLM to correct its mistakes."""

        error_details = []
        for i, error in enumerate(errors):
            if i < len(tool_calls):
                tool_call = tool_calls[i]
                error_details.append(
                    f"Tool call {i + 1}: {tool_call['name']}({tool_call.get('args', {})}) "
                    f"failed with error: {error}"
                )
            else:
                error_details.append(f"Error {i + 1}: {error}")

        remaining_attempts = self.max_correction_attempts - attempt_count

        feedback_message = (
            f"The previous tool calls failed with the following errors "
            f"(Attempt {attempt_count}/{self.max_correction_attempts}):\n\n"
            + "\n".join(error_details)
            + f"\n\nYou have {remaining_attempts} {ATTEMPTS_REMAINING_SENTINEL}. "
            "Please analyze these errors and generate corrected tool calls. "
            "Make sure to:\n"
            "1. Use only tools that exist in the available toolset\n"
            "2. Provide correct argument names and types\n"
            "3. Ensure all required arguments are included\n"
            "4. Validate argument values are appropriate for the tool"
        )

        # Update context with correction attempts
        context["correction_attempts"] = attempt_count

        return HumanMessage(content=feedback_message)
