import copy
import json
import re
import textwrap
from datetime import datetime, timezone
from typing import Any, Dict, Iterator, List, Optional

import structlog
from dependency_injector.wiring import Provide, inject
from langchain_core.messages import AIMessage, BaseMessage, InvalidToolCall, ToolMessage
from langchain_core.messages.tool import ToolCall
from langchain_core.output_parsers.string import StrOutputParser
from langchain_core.tools import ToolException
from langgraph.types import Command
from pydantic import ValidationError

from ai_gateway.container import ContainerApplication
from duo_workflow_service.agents.project_utils import resolve_project_name_for_tool
from duo_workflow_service.entities import WorkflowStatusEnum
from duo_workflow_service.entities.server_tool_blocks import (
    SEARCH_LIMIT_REACHED_CARD_TEXT,
)
from duo_workflow_service.entities.state import (
    TIER_ACCESS_DENIED_SUB_TYPE,
    DuoWorkflowStateType,
    MessageTypeEnum,
    Plan,
    ToolError,
    ToolInfo,
    ToolStatus,
    UiChatLog,
    _plan_reducer,
    build_tool_error,
    render_for_display,
)
from duo_workflow_service.errors.typing import TierAccessDeniedException
from duo_workflow_service.gitlab.gitlab_api import Project
from duo_workflow_service.monitoring import duo_workflow_metrics
from duo_workflow_service.policies.target_tool_governance import (
    ToolCallDeniedByTargetRules,
)
from duo_workflow_service.security.prompt_security import SecurityException
from duo_workflow_service.security.scanner_factory import apply_security_scanning
from duo_workflow_service.tools import (
    SEARCH_LIMIT_REACHED_NOTICE,
    DuoBaseTool,
    RunCommand,
    Toolset,
    format_tool_display_message,
    searches_over_limit,
)
from duo_workflow_service.tools.planner import PlannerTool
from duo_workflow_service.tracking.errors import log_exception
from duo_workflow_service.tracking.tool_governance import track_tool_governance_event
from lib.context import (
    client_capabilities,
    extract_finish_reason,
    running_tool_call,
    tool_executions,
)
from lib.events import GLReportingEventContext
from lib.hidden_layer_log import set_hidden_layer_log_context
from lib.internal_events import InternalEventAdditionalProperties, InternalEventsClient
from lib.internal_events.event_enum import EventEnum, EventLabelEnum

MALFORMED_TOOL_CALL_ERROR_TEMPLATE = (
    "While processing your request, GitLab Duo Chat encountered a problem making a call to the "
    "{tool_name} tool. Try again, or rephrase your request. If the problem "
    "persists, start a new chat, and/or select a different model for your request."
)

SKIPPED_TOOL_CALL_TEMPLATE = (
    "Skipped: only the first {max_tool_calls} tool calls in a response run. "
    "Request fewer tool calls at once."
)
SKIPPED_TOOL_CALL_CARD_TEXT = "Skipped: the tool call limit was reached."

TIER_ACCESS_DENIED_LEARN_MORE_URL = "https://docs.gitlab.com/user/duo_agent_platform/"

_HIDDEN_TOOLS = ["get_plan"]

_ACTION_HANDLERS = [
    "add_new_task",
    "remove_task",
    "update_task_description",
    "set_task_status",
    "create_plan",
]

_COMMAND_OUTPUT_TOOLS = {
    "run_command": RunCommand,
}

# Substrings returned by the LSP executor when a command times out or is cancelled.
# These are matched case-insensitively against the tool response content.
_COMMAND_TIMED_OUT_SUBSTRING = "command timed out"
_COMMAND_CANCELLED_SUBSTRING = "command was interrupted by the user"


class IncompleteToolCallDueToMaxTokens(ToolException):
    """Raised when a tool call is incomplete, e.g., due to streaming ending due to max_tokens."""


class ToolsExecutor:
    _tools_agent_name: str
    _toolset: Toolset

    @inject
    def __init__(
        self,
        tools_agent_name: str,
        toolset: Toolset,
        workflow_id: str,
        workflow_type: GLReportingEventContext,
        skip_agent_msg: bool = False,
        internal_event_client: InternalEventsClient = Provide[
            ContainerApplication.internal_event.client
        ],
    ) -> None:
        self._tools_agent_name = tools_agent_name
        self._toolset = toolset
        self._workflow_id = workflow_id
        self._logger = structlog.stdlib.get_logger("workflow")
        self._workflow_type = workflow_type
        self._skip_agent_msg = skip_agent_msg
        self._internal_event_client = internal_event_client

    async def run(
        self,
        state: DuoWorkflowStateType,
        max_tool_calls: Optional[int] = None,
        skipped_tool_call_notice: Optional[str] = None,
    ) -> list[dict[str, Any] | Command]:
        last_message = state["conversation_history"][self._tools_agent_name][-1]
        tool_calls: list[ToolCall] = getattr(last_message, "tool_calls", [])
        invalid_tool_calls: list[InvalidToolCall] = getattr(
            last_message, "invalid_tool_calls", []
        )
        state_updates = {}
        responses: list[dict[str, Any] | Command] = []
        ui_chat_logs: List[UiChatLog] = []
        plan = state.get("plan", {"steps": []})

        self._create_ai_message_ui_chat_log(last_message, ui_chat_logs)

        project = state.get("project")

        for tool_call in self._skip_searches_over_limit(
            state, tool_calls[:max_tool_calls], project, responses, ui_chat_logs
        ):
            tool_name = tool_call["name"]

            if tool_name not in self._toolset:
                if tool_name in self._toolset.denied_tools:
                    track_tool_governance_event(
                        self._internal_event_client,
                        EventEnum.WORKFLOW_TOOL_BLOCKED,
                        flow_type=self._workflow_type.value,
                        flow_id=self._workflow_id,
                        tool_name=tool_name,
                    )
                responses.append(
                    self._process_response(tool_call, f"Tool {tool_name} not found")
                )
                continue

            tool_project_name = resolve_project_name_for_tool(project, tool_call)

            result = await self._execute_tool(
                tool_name,
                tool_call,
                self._plan_after(plan, responses),
                extract_finish_reason(last_message.response_metadata),
                tool_project_name,
            )
            response = result.get("response")
            if response and hasattr(response, "content"):
                set_hidden_layer_log_context(tool_name, tool_call.get("args"))
                try:
                    tool = self._toolset.get(tool_name)
                    trust_level = getattr(tool, "trust_level", None)
                    result["response"].content = apply_security_scanning(
                        response=result["response"].content,
                        tool_name=tool_name,
                        trust_level=trust_level,
                    )
                except SecurityException as e:
                    log_exception(
                        e,
                        extra={
                            "context": "Security validation failed for tool",
                            "tool_name": tool_name,
                        },
                    )
                    error_message = e.format_user_message(tool_name)
                    result["response"].content = error_message

                    tool_args = tool_call.get("args", {})
                    if tool_project_name:
                        tool_args = {**tool_args, "project_name": tool_project_name}

                    # Replace success chat log with security error
                    result["chat_logs"] = [
                        UiChatLog(
                            message_type=MessageTypeEnum.TOOL,
                            message_sub_type=tool_name,
                            content=f"Security error: {error_message}",
                            timestamp=datetime.now(timezone.utc).isoformat(),
                            status=ToolStatus.FAILURE,
                            correlation_id=None,
                            tool_info=ToolInfo(
                                name=tool_name,
                                args=tool_args,
                            ),
                            additional_context=None,
                            message_id=tool_call.get("id"),
                        )
                    ]

            chat_logs = result.get("chat_logs", [])
            if chat_logs and isinstance(chat_logs[0], dict):
                chat_logs[0].setdefault("message_sub_type", tool_name)

            if tool_name in _COMMAND_OUTPUT_TOOLS:
                if chat_logs and "tool_info" in chat_logs[0]:
                    chat_log = chat_logs[0]
                    cleaned_response = self._clean_run_command_response(response)
                    # Overwriting the card built above means rendering the
                    # command output for display again. Without this it reached
                    # the client raw: unscanned by the UI-only entropy
                    # detectors, and uncapped.
                    #
                    # The status travels too. The web frontend switches on
                    # tool_response.status, and a failed command whose card
                    # said "success" would be announced as completed. A tool
                    # message carries its own; a plain string, the error path,
                    # takes it from the entry.
                    status = getattr(cleaned_response, "status", None)
                    if status not in ("success", "error"):
                        status = (
                            "success"
                            if chat_log.get("status") == ToolStatus.SUCCESS
                            else "error"
                        )
                    chat_log["tool_info"]["tool_response"] = ToolMessage(
                        content=render_for_display(
                            cleaned_response, tool_name=tool_name
                        ),
                        name=tool_name,
                        tool_call_id=tool_call.get("id") or "",
                        status=status,
                    )
                    chat_log["message_sub_type"] = "command_output"
                    ui_chat_logs.extend([chat_log])
            else:
                ui_chat_logs.extend(result.get("chat_logs", []))

            responses.append(self._process_response(tool_call, result["response"]))

            if result.get("status") == WorkflowStatusEnum.ERROR:
                state_updates["status"] = WorkflowStatusEnum.ERROR
                break

        responses.extend(
            self._skip_tool_calls(
                tool_calls,
                max_tool_calls,
                skipped_tool_call_notice,
                project,
                ui_chat_logs,
            )
        )

        for invalid_tool_call in invalid_tool_calls:
            tool_name = invalid_tool_call.get("name") or "unknown"
            error_content = MALFORMED_TOOL_CALL_ERROR_TEMPLATE.format(
                tool_name=tool_name
            )

            tool_call_id = invalid_tool_call["id"]

            error_response = ToolMessage(
                content=error_content,
                tool_call_id=tool_call_id,
            )

            responses.append(
                {"conversation_history": {self._tools_agent_name: [error_response]}}
            )

            ui_chat_logs.append(
                UiChatLog(
                    message_type=MessageTypeEnum.TOOL,
                    message_sub_type=None,
                    content=f"Tool call error: {error_content}",
                    timestamp=datetime.now(timezone.utc).isoformat(),
                    status=ToolStatus.FAILURE,
                    correlation_id=None,
                    tool_info=None,
                    additional_context=None,
                    message_id=tool_call_id,
                )
            )

            # Log invalid tool calls for debugging. Check if the invalid tool call ID also appears
            # in valid tool_calls (which would indicate an issue with a valid tool call structure)
            # and may cause error tracking issues.
            is_in_tool_calls = tool_call_id in {
                tool_call["id"] for tool_call in tool_calls
            }
            tool_present_message = (
                "Invalid tool is not present in the list of tool calls"
            )
            if is_in_tool_calls:
                tool_present_message = (
                    "Invalid tool is also present in the list of tool calls"
                )

            self._logger.error(
                f"invalid tool call with id {tool_call_id}. {tool_present_message}",
                tool_name=invalid_tool_call.get("name", "unknown"),
                model_name=last_message.response_metadata.get("model_name", "unknown"),
            )

            self._track_internal_event(
                event_name=EventEnum.WORKFLOW_TOOL_FAILURE,
                tool_name=invalid_tool_call.get("name", "unknown"),
                extra={
                    "error": invalid_tool_call.get("error", "Unknown tool call error"),
                    "error_type": "InvalidToolCall",
                },
            )

        responses.append(
            Command(
                update={
                    "ui_chat_log": ui_chat_logs,
                    **state_updates,
                }
            )
        )

        return responses

    def _skip_tool_calls(
        self,
        tool_calls: list[ToolCall],
        max_tool_calls: Optional[int],
        notice: Optional[str],
        project: Optional[Project],
        ui_chat_logs: List[UiChatLog],
    ) -> list[Command | dict[str, Any]]:
        """Answer every call past ``max_tool_calls`` with a skipped notice and a failed card, without running it.

        The provider rejects a tool call without a result, and the client would keep its card spinning.
        """
        if max_tool_calls is None:
            return []

        message = notice or SKIPPED_TOOL_CALL_TEMPLATE.format(
            max_tool_calls=max_tool_calls
        )
        return [
            self._skip_tool_call(tool_call, message, project, ui_chat_logs)
            for tool_call in tool_calls[max_tool_calls:]
        ]

    def _skip_tool_call(
        self,
        tool_call: ToolCall,
        message: str,
        project: Optional[Project],
        ui_chat_logs: List[UiChatLog],
        card_text: str = SKIPPED_TOOL_CALL_CARD_TEXT,
    ) -> Command | dict[str, Any]:
        self._add_tool_ui_chat_log(
            tool_call=tool_call,
            status=ToolStatus.FAILURE,
            ui_chat_logs=ui_chat_logs,
            error_message="Skipped",
            project_name=resolve_project_name_for_tool(project, tool_call),
            tool_error=build_tool_error(card_text, tool_call["name"]),
        )
        return self._process_response(tool_call, message)

    def _skip_searches_over_limit(
        self,
        state: DuoWorkflowStateType,
        tool_calls: list[ToolCall],
        project: Optional[Project],
        responses: list[Command | dict[str, Any]],
        ui_chat_logs: List[UiChatLog],
    ) -> Iterator[ToolCall]:
        """Yield the calls to run, answering web searches past the request limit in their place."""
        over_limit = searches_over_limit(
            state["conversation_history"][self._tools_agent_name],
            tool_calls,
            self._toolset,
        )
        for index, tool_call in enumerate(tool_calls):
            if index in over_limit:
                responses.append(
                    self._skip_tool_call(
                        tool_call,
                        SEARCH_LIMIT_REACHED_NOTICE,
                        project,
                        ui_chat_logs,
                        SEARCH_LIMIT_REACHED_CARD_TEXT,
                    )
                )
            else:
                yield tool_call

    @staticmethod
    def _plan_after(plan: Plan, responses: list[dict[str, Any] | Command]) -> Plan:
        """Return the plan with the updates of the calls that already ran for this model response.

        Planner tools return whole steps. A call that started from the original plan would put back the fields, or the
        removed step, that an earlier call changed.
        """
        for response in responses:
            if isinstance(response, Command) and isinstance(response.update, dict):
                plan = _plan_reducer(plan, response.update.get("plan"))
        return plan

    def _process_response(self, tool_call, response) -> Command | dict[str, Any]:
        if isinstance(response, Command):
            return response

        if isinstance(response, str):
            response = ToolMessage(content=response, tool_call_id=tool_call.get("id"))

        return {"conversation_history": {self._tools_agent_name: [response]}}

    def _create_ai_message_ui_chat_log(
        self, message: BaseMessage, ui_chat_logs: List[UiChatLog]
    ):
        if self._skip_agent_msg:
            return

        tool_calls = getattr(message, "tool_calls", [])
        if tool_calls and all(
            tool_call["name"] in _HIDDEN_TOOLS for tool_call in tool_calls
        ):
            return

        ai_message_content = self._extract_ai_message_text(message)

        if ai_message_content:
            ui_chat_logs.append(
                UiChatLog(
                    message_type=MessageTypeEnum.AGENT,
                    message_sub_type=None,
                    content=ai_message_content,
                    timestamp=datetime.now(timezone.utc).isoformat(),
                    status=ToolStatus.SUCCESS,
                    correlation_id=None,
                    tool_info=None,
                    additional_context=None,
                    message_id=message.id,
                )
            )

    def _add_tool_ui_chat_log(
        self,
        tool_call: ToolCall,
        status: ToolStatus,
        ui_chat_logs: List[UiChatLog],
        error_message: Optional[str] = None,
        tool_response: Optional[Any] = None,
        project_name: Optional[str] = None,
        tool_error: Optional[ToolError] = None,
    ):
        chat_log = self._create_tool_ui_chat_log(
            tool_call=tool_call,
            status=status,
            error_message=error_message,
            tool_response=tool_response,
            project_name=project_name,
            tool_error=tool_error,
        )
        if chat_log:
            ui_chat_logs.append(chat_log)

    async def _execute_tool(
        self,
        tool_name: str,
        tool_call: ToolCall,
        plan: Plan,
        finish_reason: Optional[str] = None,
        project_name: Optional[str] = None,
    ) -> Dict[str, Any]:
        tool = self._toolset[tool_name]
        chat_logs: List[UiChatLog] = []

        if isinstance(tool, PlannerTool):
            tool.plan = copy.deepcopy(plan)
            tool.tools_agent_name = self._tools_agent_name
            tool.tool_call_id = tool_call["id"]

        try:
            with (
                duo_workflow_metrics.time_tool_call(
                    tool_name=tool_name, flow_type=self._workflow_type.value
                ),
                running_tool_call(tool_call.get("id"), tool_name),
            ):
                if finish_reason == "length":
                    raise IncompleteToolCallDueToMaxTokens(
                        f"Max tokens reached for tool {tool_name}."
                        " Try a simpler request or using a different tool."
                    )

                tool_call = {
                    **tool_call,
                    "args": self._toolset.resolve_tool_args(
                        tool_name, tool_call["args"]
                    ),
                }
                tool_response = await tool.ainvoke(tool_call)

            self._track_internal_event(
                event_name=EventEnum.WORKFLOW_TOOL_SUCCESS,
                tool_name=tool_name,
            )

            self._add_tool_ui_chat_log(
                tool_call=tool_call,
                status=ToolStatus.SUCCESS,
                ui_chat_logs=chat_logs,
                tool_response=tool_response,
                project_name=project_name,
            )

            return {
                "response": tool_response,
                "chat_logs": chat_logs,
            }

        except TypeError as error:
            return self._handle_type_error(
                tool, tool_call, error, chat_logs, project_name
            )

        except ValidationError as error:
            return self._handle_validation_error(
                tool_call, error, chat_logs, project_name
            )

        except TierAccessDeniedException as error:
            return self._handle_tier_access_denied(
                tool_call, error, chat_logs, project_name
            )

        except ToolException as error:
            return self._handle_tool_error(
                tool_call,
                error,
                chat_logs,
                project_name,
                error_text=getattr(error, "server_error", None) or str(error),
            )

        except Exception as error:
            # Convert any unexpected exception to ToolException to avoid blocking workflow
            tool_exception = ToolException(
                f"Unexpected error executing tool {tool_name}: {error!s}"
            )
            tool_exception.__cause__ = error
            return self._handle_tool_error(
                tool_call, tool_exception, chat_logs, project_name
            )

    def _handle_type_error(
        self,
        tool: Any,
        tool_call: ToolCall,
        error: TypeError,
        chat_logs: List[UiChatLog],
        project_name: Optional[str] = None,
    ) -> Dict[str, Any]:
        tool_name = tool_call["name"]

        # log the error itself to check if the TypeError is indeed
        # a schema error.
        log_exception(error, extra={"context": "Tools executor raised TypeError"})

        schema = (
            f"The schema is: {tool.args_schema.model_json_schema()}"
            if tool.args_schema
            else "The tool does not accept any argument"
        )

        tool_response = (
            f"Tool {tool_name} execution failed due to wrong arguments. You must adhere to the tool args "
            f"schema! {schema}"
        )
        self._track_internal_event(
            event_name=EventEnum.WORKFLOW_TOOL_FAILURE,
            tool_name=tool_name,
            extra={
                "error": str(error),
                "error_type": type(error).__name__,
            },
        )

        self._add_tool_ui_chat_log(
            tool_call=tool_call,
            status=ToolStatus.FAILURE,
            ui_chat_logs=chat_logs,
            error_message="Invalid arguments",
            project_name=project_name,
        )

        return {
            "response": tool_response,
            "chat_logs": chat_logs,
        }

    def _handle_validation_error(
        self,
        tool_call: ToolCall,
        error: ValidationError,
        chat_logs: List[UiChatLog],
        project_name: Optional[str] = None,
    ) -> Dict[str, Any]:
        tool_name = tool_call["name"]
        tool_args = tool_call.get("args", {})

        log_exception(error, extra={"tool_call_fields": list(tool_args.keys())})
        tool_response = f"Tool {tool_name} raised validation error {error}"
        self._track_internal_event(
            event_name=EventEnum.WORKFLOW_TOOL_FAILURE,
            tool_name=tool_name,
            extra={
                "error": str(error),
                "error_type": type(error).__name__,
            },
        )

        field_errors = "; ".join(
            f"{'.'.join(map(str, line['loc']))}: {line['msg']}"
            for line in error.errors(include_url=False, include_input=False)
        )
        self._add_tool_ui_chat_log(
            tool_call=tool_call,
            status=ToolStatus.FAILURE,
            ui_chat_logs=chat_logs,
            error_message="Validation error",
            project_name=project_name,
            tool_error=build_tool_error(field_errors, tool_name),
        )

        return {
            "response": tool_response,
            "chat_logs": chat_logs,
        }

    def _handle_tool_error(
        self,
        tool_call: ToolCall,
        error: ToolException,
        chat_logs: List[UiChatLog],
        project_name: Optional[str] = None,
        error_text: Optional[str] = None,
    ) -> Dict[str, Any]:
        tool_name = tool_call["name"]
        error_type = type(error).__name__

        denied = isinstance(error, ToolCallDeniedByTargetRules)
        if denied:
            # A policy result, not a fault: count it as a block instead of reporting an exception.
            track_tool_governance_event(
                self._internal_event_client,
                EventEnum.WORKFLOW_TOOL_BLOCKED,
                flow_type=self._workflow_type.value,
                flow_id=self._workflow_id,
                tool_name=tool_name,
            )
        else:
            log_exception(error, extra={"context": "Tools executor raised error"})

        response = getattr(error, "response", None)
        tool_response = f"Tool {tool_name} raised ToolException: {error!s}"
        if response:
            tool_response = f"{tool_response} {response}"
        if not denied:
            self._track_internal_event(
                event_name=EventEnum.WORKFLOW_TOOL_FAILURE,
                tool_name=tool_name,
                extra={
                    "error": str(error),
                    "error_type": type(error).__name__,
                },
            )

        details = response if response != error_text else None
        tool_error = (
            build_tool_error(error_text, tool_name, details) if error_text else None
        )
        error_message = f"Tool call failed: {error_type}"
        if tool_error:
            error_message += f": {textwrap.shorten(tool_error['message'], 300)}"
            if "details" in tool_error:
                error_message += f" {textwrap.shorten(tool_error['details'], 100)}"

        status = self._detect_failure_status(str(error))
        self._add_tool_ui_chat_log(
            tool_call=tool_call,
            status=status,
            ui_chat_logs=chat_logs,
            error_message=error_message,
            project_name=project_name,
            tool_error=tool_error,
        )

        return {
            "response": tool_response,
            "chat_logs": chat_logs,
        }

    def _handle_tier_access_denied(
        self,
        tool_call: ToolCall,
        error: TierAccessDeniedException,
        chat_logs: List[UiChatLog],
        project_name: Optional[str] = None,
    ) -> Dict[str, Any]:
        log_exception(error, extra={"context": "Tier access denied"})

        required_plan = error.required_plan
        tier_message = str(error)

        tool_response = json.dumps(
            {
                "error": TIER_ACCESS_DENIED_SUB_TYPE,
                "required_plan": required_plan,
                "message": tier_message,
                "link_url": TIER_ACCESS_DENIED_LEARN_MORE_URL,
            }
        )

        self._track_internal_event(
            event_name=EventEnum.WORKFLOW_TOOL_FAILURE,
            tool_name=tool_call["name"],
            extra={
                "error": tier_message,
                "error_type": type(error).__name__,
            },
        )

        self._add_tool_ui_chat_log(
            tool_call=tool_call,
            status=ToolStatus.FAILURE,
            ui_chat_logs=chat_logs,
            error_message=tier_message,
            project_name=project_name,
        )

        return {
            "response": tool_response,
            "chat_logs": chat_logs,
        }

    def _track_internal_event(
        self,
        event_name: EventEnum,
        tool_name,
        extra=None,
    ):
        # Add client capabilities to additional properties
        extra = {
            **(extra or {}),
            "client_capabilities": list(client_capabilities.get()),
        }

        additional_properties = InternalEventAdditionalProperties(
            label=EventLabelEnum.WORKFLOW_TOOL_CALL_LABEL.value,
            property=tool_name,
            value=self._workflow_id,
            **extra,
        )
        self._record_metric(
            event_name=event_name,
            additional_properties=additional_properties,
        )
        if event_name == EventEnum.WORKFLOW_TOOL_SUCCESS:
            current = tool_executions.get()
            if current is not None:
                current.append(tool_name)
        self._internal_event_client.track_event(
            event_name=event_name.value,
            additional_properties=additional_properties,
            category=self._workflow_type.value,
        )

    def _create_tool_ui_chat_log(
        self,
        tool_call: ToolCall,
        status: ToolStatus = ToolStatus.SUCCESS,
        error_message: Optional[str] = None,
        tool_response: Optional[Any] = None,
        project_name: Optional[str] = None,
        tool_error: Optional[ToolError] = None,
    ) -> Optional[UiChatLog]:
        tool_name = tool_call["name"]
        tool_args = tool_call.get("args", {})
        tool_call_id = tool_call.get("id")

        display_message = self.get_tool_display_message(
            tool_name, tool_args, tool_response
        )

        if not display_message:
            return None

        content = display_message
        if error_message:
            content = f"Failed: {display_message} - {error_message}"

        if project_name:
            tool_args = {**tool_args, "project_name": project_name}

        tool_info: Optional[ToolInfo] = None
        if tool_name not in _ACTION_HANDLERS:
            if tool_response is not None:
                # The ToolMessage wrapper stays because the agentic-chat client
                # reads tool_response.content and .status off this card.
                tool_info = ToolInfo(
                    name=tool_name,
                    args=tool_args,
                    tool_response=ToolMessage(
                        content=render_for_display(
                            tool_response.content, tool_name=tool_name
                        ),
                        # The client validates this as a string. langchain sets
                        # it only when it wraps a raw return value, so a tool
                        # that returns its own ToolMessage leaves it None.
                        name=tool_response.name or tool_name,
                        tool_call_id=tool_response.tool_call_id,
                    ),
                )
                tool = self._toolset[tool_name] if tool_name in self._toolset else None
                if isinstance(tool, DuoBaseTool) and (
                    links := tool.display_sources(tool_response.content)
                ):
                    tool_info["sources"] = links
            elif tool_error is not None:
                tool_info = ToolInfo(
                    name=tool_name,
                    args=tool_args,
                    tool_response=ToolMessage(
                        content=tool_error["message"],
                        status="error",
                        name=tool_name,
                        tool_call_id=tool_call_id or "",
                    ),
                    error=tool_error,
                )
            else:
                tool_info = ToolInfo(name=tool_name, args=tool_args)
            version = self._tool_version(tool_name)
            if version is not None:
                tool_info["tool_version"] = version

        return UiChatLog(
            message_type=MessageTypeEnum.TOOL,
            message_sub_type=tool_name,
            content=content,
            timestamp=datetime.now(timezone.utc).isoformat(),
            status=status,
            correlation_id=None,
            tool_info=tool_info,
            additional_context=None,
            message_id=tool_call_id,
        )

    def _tool_version(self, tool_name: str) -> Optional[str]:
        """Return the tool's semantic version (str) when it is in the toolset.

        Threaded onto ``ToolInfo`` so the client can version the tool→component
        contract for generative UI.
        """
        if tool_name in self._toolset:
            version = getattr(self._toolset[tool_name], "tool_version", None)
            if version is not None:
                return str(version)
        return None

    def get_tool_display_message(
        self, tool_name: str, args: Dict[str, Any], tool_response: Any = None
    ) -> Optional[str]:
        if tool_name in _HIDDEN_TOOLS:
            return None

        args_str = ", ".join(f"{k}={v}" for k, v in args.items())
        message = f"Using {tool_name}: {args_str}"

        if tool_name in self._toolset:
            tool = self._toolset[tool_name]
            message = (
                format_tool_display_message(tool, args, tool_response or "") or message
            )

        return message

    def _extract_ai_message_text(self, last_message: BaseMessage):
        if isinstance(last_message, AIMessage):
            return StrOutputParser().invoke(last_message)

        return None

    def _record_metric(
        self,
        event_name: EventEnum,
        additional_properties: InternalEventAdditionalProperties,
    ) -> None:
        if event_name == EventEnum.WORKFLOW_TOOL_FAILURE:
            tool_name = additional_properties.property or "unknown"
            failure_reason = additional_properties.extra.get("error_type", "unknown")
            duo_workflow_metrics.count_agent_platform_tool_failure(
                flow_type=self._workflow_type.value,
                tool_name=tool_name,
                failure_reason=failure_reason,
            )

    def _clean_run_command_response(self, tool_response: Any) -> Any:
        """Extract clean output from run_command tool errors."""
        if not hasattr(tool_response, "content"):
            return tool_response

        content = tool_response.content

        if not isinstance(content, str):
            return tool_response

        # Node.js pattern: "Error running tool: Process exited with code X. Output: Y"
        nodejs_match = re.search(
            r"Error running tool: Process exited with code \d+\. Output: (.*)$",
            content,
            re.DOTALL,
        )
        if nodejs_match:
            tool_response.content = nodejs_match.group(1).strip()
            return tool_response

        # Go pattern: "Error running tool: exit status X. Result: Y"
        go_match = re.search(
            r"Error running tool: exit status \d+\. Result: (.*)$",
            content,
            re.DOTALL,
        )
        if go_match:
            tool_response.content = go_match.group(1).strip()
            return tool_response

        return tool_response

    def _detect_failure_status(self, error_message: str) -> ToolStatus:
        """Resolve the appropriate failure ToolStatus from an LSP error message string.

        Returns TIMED_OUT or CANCELLED if the error message matches a known pattern, otherwise returns FAILURE.
        """
        error_lower = error_message.lower()

        if _COMMAND_TIMED_OUT_SUBSTRING in error_lower:
            return ToolStatus.TIMED_OUT

        if _COMMAND_CANCELLED_SUBSTRING in error_lower:
            return ToolStatus.CANCELLED

        return ToolStatus.FAILURE
