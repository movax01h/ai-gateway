# pylint: disable=too-many-lines
import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from functools import partial
from typing import Any, Dict, List, Type, cast
from unittest.mock import ANY, AsyncMock, MagicMock, Mock, call, patch

import pytest
from langchain.tools import BaseTool
from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    InvalidToolCall,
    ToolMessage,
)
from langchain_core.runnables import Runnable
from langchain_core.tools import ToolException
from langgraph.graph import StateGraph
from langgraph.types import Command
from packaging.version import Version
from pydantic import BaseModel, Field, ValidationError

from contract import contract_pb2
from duo_workflow_service.agents import ToolsExecutor
from duo_workflow_service.agents.tools_executor import (
    SKIPPED_TOOL_CALL_CARD_TEXT,
    SKIPPED_TOOL_CALL_TEMPLATE,
)
from duo_workflow_service.entities.server_tool_blocks import (
    SEARCH_LIMIT_REACHED_CARD_TEXT,
)
from duo_workflow_service.entities.state import (
    TOOL_RESPONSE_MAX_DISPLAY_MSG,
    ChatWorkflowState,
    MessageTypeEnum,
    Plan,
    Task,
    TaskStatus,
    ToolError,
    ToolInfo,
    ToolStatus,
    WorkflowState,
    WorkflowStatusEnum,
    render_for_display,
)
from duo_workflow_service.errors.typing import TierAccessDeniedException
from duo_workflow_service.executor.action import ToolExceptionWithResponse
from duo_workflow_service.executor.outbox import Outbox
from duo_workflow_service.gitlab.gitlab_api import Project
from duo_workflow_service.policies.target_tool_governance import (
    TargetToolGovernanceUnavailable,
    ToolCallDeniedByTargetRules,
)
from duo_workflow_service.security.prompt_scanner import DetectionType, ScanResult
from duo_workflow_service.security.scanner_factory import PromptInjectionDetectedError
from duo_workflow_service.tools import DuoBaseTool, RunCommand, Toolset
from duo_workflow_service.tools.planner import (
    AddNewTask,
    AddNewTaskInput,
    CreatePlan,
    RemoveTask,
    SetTaskStatus,
    UpdateTaskDescription,
)
from duo_workflow_service.tools.start_flow import (
    _MISSING_PROJECT_DETAIL,
    _MISSING_PROJECT_MESSAGE,
    StartFlowError,
)
from duo_workflow_service.tools.toolset import WORKFLOW_PROJECT_ID_OPTION, ToolType
from duo_workflow_service.tools.web_search import (
    SEARCH_LIMIT_REACHED_NOTICE,
    AgentCoreWebSearch,
)
from lib.context import (
    client_capabilities,
    current_tool_call_id,
    current_tool_call_name,
)
from lib.context.tool_executions import init_tool_executions, tool_executions
from lib.events import GLReportingEventContext
from lib.internal_events import InternalEventAdditionalProperties
from lib.internal_events.event_enum import EventEnum, EventLabelEnum
from tests.duo_workflow_service.tools.test_web_search import _response
from tests.duo_workflow_service.ui_chat_log_contract import (
    assert_client_valid_tool_info,
)


def mock_tool(
    name="test_tool", content="test_tool result", side_effect=None, args_schema=None
):
    mock = MagicMock(BaseTool)
    mock.name = name
    mock.args_schema = args_schema
    if side_effect:
        mock.ainvoke.side_effect = side_effect
    else:
        mock.ainvoke.return_value = ToolMessage(
            content=content, name=name, tool_call_id="fake-call-1"
        )
    return mock


@pytest.fixture(name="flow_type")
def flow_type_fixture() -> GLReportingEventContext:
    return GLReportingEventContext.from_workflow_definition("software_development")


@pytest.fixture(autouse=True)
def prepare_container(  # pylint: disable=unused-argument  # fixture-on-fixture ordering dep
    mock_duo_workflow_service_container,
):
    pass


@pytest.fixture(name="all_tools")
def all_tools_fixture() -> dict[str, ToolType]:
    return {
        "set_task_status": SetTaskStatus(),
        "add_new_task": AddNewTask(),
        "remove_task": RemoveTask(),
        "update_task_description": UpdateTaskDescription(),
        "create_plan": CreatePlan(),
    }


@pytest.fixture(name="toolset")
def toolset_fixture(all_tools: dict[str, ToolType]) -> Toolset:
    return Toolset(
        pre_approved=set(),
        all_tools=all_tools,
    )


@pytest.fixture(name="tools_executor")
def tools_executor_fixture(
    toolset: Toolset, flow_type: GLReportingEventContext
) -> ToolsExecutor:
    return ToolsExecutor(
        tools_agent_name="planner",
        toolset=toolset,
        workflow_id="123",
        workflow_type=flow_type,
    )


@pytest.fixture(name="graph")
def graph_fixture(tools_executor: ToolsExecutor) -> Runnable:
    graph_builder = StateGraph(WorkflowState)
    graph_builder.add_node("exec", tools_executor.run)
    graph_builder.set_entry_point("exec")
    graph_builder.set_finish_point("exec")

    return graph_builder.compile()


@pytest.fixture(name="ui_chat_log")
def ui_chat_log_fixture():
    return []


@pytest.fixture(name="mock_datetime")
def mock_datetime_fixture(mock_now: datetime):
    with patch("duo_workflow_service.agents.tools_executor.datetime") as mock:
        mock.now.return_value = mock_now
        mock.timezone = timezone
        yield mock


@pytest.fixture(name="mock_action_response")
def mock_action_response_fixture():
    mock_action_response = contract_pb2.ActionResponse()
    mock_action_response.requestID = "test-request-id"
    mock_action_response.plainTextResponse.response = "/home output"
    mock_action_response.plainTextResponse.error = ""  # No error
    return mock_action_response


@pytest.fixture(name="mock_client_event")
def mock_client_event_fixture(mock_action_response):
    mock_client_event = contract_pb2.ClientEvent()
    mock_client_event.actionResponse.CopyFrom(mock_action_response)
    return mock_client_event


@dataclass
class ToolTestCase:
    tool_calls: List[Dict]
    tools: Dict[MagicMock, bool]
    tools_response: List[dict[str, Any]]
    ai_content: Any = field(
        default_factory=lambda: [
            {
                "type": "text",
                "text": "I'll search for issues related to this repository",
            }
        ]
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "test_case",
    [
        ToolTestCase(
            tool_calls=[
                {
                    "id": "tool-call-1",
                    "name": mock_tool().name,
                    "args": {"tasks": [{"description": "step1"}]},
                }
            ],
            tools={mock_tool(): True},
            tools_response=[
                {
                    "conversation_history": {
                        "planner": [
                            ToolMessage(
                                content="test_tool result",
                                name=mock_tool().name,
                                tool_call_id="fake-call-1",
                            )
                        ]
                    }
                },
            ],
        ),
        ToolTestCase(
            tool_calls=[
                {
                    "id": "tool-call-2",
                    "name": "does_not_exist",
                    "args": {"summary": "done"},
                }
            ],
            tools={mock_tool(): False},
            tools_response=[
                {
                    "conversation_history": {
                        "planner": [
                            ToolMessage(
                                content="Tool does_not_exist not found",
                                tool_call_id="tool-call-2",
                            )
                        ]
                    }
                },
            ],
        ),
        ToolTestCase(
            tool_calls=[
                {
                    "id": "tool-call-3",
                    "name": "does_not_exist",
                    "args": {"summary": "done"},
                },
                {
                    "id": "tool-call-4",
                    "name": mock_tool().name,
                    "args": {"tasks": [{"description": "step1"}]},
                },
            ],
            tools={mock_tool(): True, mock_tool(name="other_tool"): False},
            tools_response=[
                {
                    "conversation_history": {
                        "planner": [
                            ToolMessage(
                                content="Tool does_not_exist not found",
                                tool_call_id="tool-call-3",
                            )
                        ]
                    }
                },
                {
                    "conversation_history": {
                        "planner": [
                            ToolMessage(
                                content="test_tool result",
                                name=mock_tool().name,
                                tool_call_id="fake-call-1",
                            )
                        ]
                    }
                },
            ],
        ),
    ],
)
async def test_run(
    workflow_state,
    test_case: ToolTestCase,
    internal_event_client: Mock,
    flow_type: GLReportingEventContext,
):
    # Create mock toolset
    mock_toolset = MagicMock(spec=Toolset)
    mock_toolset.resolve_tool_args = MagicMock(
        side_effect=lambda _name, args: dict(args)
    )

    client_capabilities.set({"feature_a", "shell_command"})

    # Configure the mock toolset to behave like a dictionary
    def mock_contains(key):
        for tool in test_case.tools.keys():
            if tool.name == key:
                return True
        return False

    def mock_getitem(key):
        for tool in test_case.tools.keys():
            if tool.name == key:
                return tool
        raise KeyError(f"Tool '{key}' does not exist in executable tools")

    mock_toolset.__contains__ = MagicMock(side_effect=mock_contains)
    mock_toolset.__getitem__ = MagicMock(side_effect=mock_getitem)

    tools_executor = ToolsExecutor(
        tools_agent_name="planner",
        toolset=mock_toolset,
        workflow_id="123",
        workflow_type=flow_type,
        internal_event_client=internal_event_client,
    )
    ai_message = AIMessage(
        content=test_case.ai_content, tool_calls=test_case.tool_calls, id="ai-msg-123"
    )
    workflow_state["conversation_history"]["planner"] = [ai_message]

    result = await tools_executor.run(workflow_state)

    assert result[: len(test_case.tools_response)] == test_case.tools_response

    update = cast(Command, result[-1]).update
    assert update and "ui_chat_log" in update
    ui_chat_logs = update["ui_chat_log"]
    has_non_hidden_tools = any(
        tool_call["name"] not in ["get_plan"] for tool_call in test_case.tool_calls
    )
    expected_agent_messages = 1 if has_non_hidden_tools else 0
    expected_tool_messages = sum(
        1 for tool, expect_call in test_case.tools.items() if expect_call
    )

    expected_total = expected_agent_messages + expected_tool_messages
    assert len(ui_chat_logs) == expected_total

    if expected_total > 0:
        message_index = 0

        if expected_agent_messages > 0:
            assert ui_chat_logs[message_index]["message_type"] == MessageTypeEnum.AGENT
            assert ui_chat_logs[message_index]["message_id"] == "ai-msg-123"
            message_index += 1

        # Verify tool call ids are reflected in ui_chat_log
        # Only tools that were successfully called will have ui_chat_log entries
        successful_tool_calls = [
            tc
            for tc in test_case.tool_calls
            if any(
                tool.name == tc["name"] and expect_call
                for tool, expect_call in test_case.tools.items()
            )
        ]

        for i in range(message_index, len(ui_chat_logs)):
            assert ui_chat_logs[i]["message_type"] == MessageTypeEnum.TOOL
            # Map ui_chat_log index to successful tool call index
            tool_log_index = i - message_index
            if tool_log_index < len(successful_tool_calls):
                expected_tool_call_id = successful_tool_calls[tool_log_index]["id"]
                assert ui_chat_logs[i]["message_id"] == expected_tool_call_id

    for tool, expect_call in test_case.tools.items():
        if expect_call:
            tool.ainvoke.assert_called_once()
            assert internal_event_client.track_event.call_count == 1
            internal_event_client.track_event.assert_has_calls(
                [
                    call(
                        event_name=EventEnum.WORKFLOW_TOOL_SUCCESS.value,
                        additional_properties=InternalEventAdditionalProperties(
                            label=EventLabelEnum.WORKFLOW_TOOL_CALL_LABEL.value,
                            property=mock_tool().name,
                            value="123",
                            client_capabilities=ANY,
                        ),
                        category=flow_type.value,
                    ),
                ]
            )
            assert set(
                internal_event_client.track_event.call_args.kwargs[
                    "additional_properties"
                ].extra["client_capabilities"]
            ) == {
                "feature_a",
                "shell_command",
            }
        else:
            tool.ainvoke.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("all_tools", [{"test_tool": mock_tool()}])
@pytest.mark.parametrize(
    "last_message, expected_message_types",
    [
        (
            lambda tool: AIMessage(
                content=[{"type": "text", "text": "I'm going to search for something"}],
                tool_calls=[
                    {
                        "id": "tool-call-ai-1",
                        "name": tool.name,
                        "args": {"tasks": [{"description": "step1"}]},
                    }
                ],
                id="ai-msg-1",
            ),
            [MessageTypeEnum.AGENT, MessageTypeEnum.TOOL],
        ),
        (
            lambda tool: AIMessage(
                content=[
                    {"type": "text", "text": "I'm just thinking without using tools"}
                ],
                tool_calls=[],
                id="ai-msg-2",
            ),
            [MessageTypeEnum.AGENT],
        ),
        (
            lambda tool: AIMessage(
                content=[{"type": "text", "text": "I'm going to use multiple tools"}],
                tool_calls=[
                    {
                        "id": "tool-call-ai-3a",
                        "name": tool.name,
                        "args": {"tasks": [{"description": "step1"}]},
                    },
                    {
                        "id": "tool-call-ai-3b",
                        "name": tool.name,
                        "args": {"tasks": [{"description": "step2"}]},
                    },
                ],
                id="ai-msg-3",
            ),
            [MessageTypeEnum.AGENT, MessageTypeEnum.TOOL, MessageTypeEnum.TOOL],
        ),
        (
            lambda tool: HumanMessage(content="This is a human message"),
            [],
        ),
        (
            lambda tool: AIMessage(
                content=[{"type": "text", "text": "I'm going to check the plan"}],
                tool_calls=[
                    {
                        "id": "tool-call-ai-5",
                        "name": "get_plan",
                        "args": {},
                    }
                ],
                id="ai-msg-5",
            ),
            [],
        ),
        (
            lambda tool: AIMessage(
                content=[
                    {"type": "text", "text": "I'll check the plan and add a task"}
                ],
                tool_calls=[
                    {
                        "id": "tool-call-ai-6a",
                        "name": "get_plan",
                        "args": {},
                    },
                    {
                        "id": "tool-call-ai-6b",
                        "name": tool.name,
                        "args": {"tasks": [{"description": "step1"}]},
                    },
                ],
                id="ai-msg-6",
            ),
            [MessageTypeEnum.AGENT, MessageTypeEnum.TOOL],
        ),
    ],
    ids=[
        "single_tool_call",
        "no_tool_call",
        "multiple_tool_call",
        "last_message_not_AIMessage",
        "all_hidden_tools",
        "mixed_hidden_visible_tools",
    ],
)
async def test_adding_ai_context_to_ui_chat_logs(
    all_tools,
    tools_executor,
    workflow_state,
    last_message,
    expected_message_types,
):
    tool = all_tools["test_tool"]

    workflow_state["conversation_history"]["planner"] = [last_message(tool)]

    result = await tools_executor.run(workflow_state)

    update = cast(Command, result[-1]).update
    assert update and "ui_chat_log" in update
    ui_chat_log = update["ui_chat_log"]

    assert len(ui_chat_log) == len(expected_message_types)

    for i, expected_type in enumerate(expected_message_types):
        if i < len(ui_chat_log):
            assert ui_chat_log[i]["message_type"] == expected_type

    if expected_message_types and expected_message_types[0] == MessageTypeEnum.AGENT:
        message = last_message(tool)
        if isinstance(message, AIMessage) and message.content:
            if (
                isinstance(message.content, list)
                and len(message.content) > 0
                and isinstance(message.content[0], dict)
                and "text" in message.content[0]
            ):
                expected_content = message.content[0]["text"]
            else:
                expected_content = message.content
            assert ui_chat_log[0]["content"] == expected_content
            # Verify AI message id is reflected in ui_chat_log
            assert ui_chat_log[0]["message_id"] == message.id

    # Verify tool call ids are reflected in ui_chat_log
    message = last_message(tool)
    if isinstance(message, AIMessage) and message.tool_calls:
        tool_log_start_index = (
            1
            if expected_message_types
            and expected_message_types[0] == MessageTypeEnum.AGENT
            else 0
        )
        visible_tool_calls = [
            tc for tc in message.tool_calls if tc["name"] not in ["get_plan"]
        ]
        for i, tool_call in enumerate(visible_tool_calls):
            log_index = tool_log_start_index + i
            if log_index < len(ui_chat_log):
                assert ui_chat_log[log_index]["message_id"] == tool_call["id"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "test_case",
    [
        {
            "plan": {"steps": []},
            "tool_calls": [
                {
                    "id": "create-plan-1",
                    "name": "create_plan",
                    "args": {
                        "tasks": ["Task 1", "Task 2", "Task 3"],
                    },
                }
            ],
            "tools_response": [
                ToolMessage(
                    content="Plan created",
                    name="create_plan",
                    tool_call_id="create-plan-1",
                )
            ],
            "expected_plan": {
                "steps": [
                    {"id": "task-0", "description": "Task 1", "status": "Not Started"},
                    {"id": "task-1", "description": "Task 2", "status": "Not Started"},
                    {"id": "task-2", "description": "Task 3", "status": "Not Started"},
                ]
            },
            "expected_log_content": ["Create plan with 3 tasks"],
        },
        {
            "plan": {"steps": []},
            "tool_calls": [
                {
                    "id": "create-plan-2a",
                    "name": "create_plan",
                    "args": {
                        "tasks": ["Task 1", "Task 2", "Task 3"],
                    },
                },
                {
                    "id": "create-plan-2b",
                    "name": "create_plan",
                    "args": {
                        "tasks": ["Task 4", "Task 5"],
                    },
                },
            ],
            "tools_response": [
                ToolMessage(
                    content="Plan created",
                    name="create_plan",
                    tool_call_id="create-plan-2a",
                ),
                ToolMessage(
                    content="Plan created",
                    name="create_plan",
                    tool_call_id="create-plan-2b",
                ),
            ],
            "expected_plan": {
                "steps": [
                    {"id": "task-0", "description": "Task 4", "status": "Not Started"},
                    {"id": "task-1", "description": "Task 5", "status": "Not Started"},
                ]
            },
            "expected_log_content": [
                "Create plan with 3 tasks",
                "Create plan with 2 tasks",
            ],
        },
        {
            "plan": {"steps": []},
            "tool_calls": [
                {
                    "id": "update-task-3",
                    "name": "update_task_description",
                    "args": {
                        "task_id": "1",
                        "new_description": "step1",
                    },
                }
            ],
            "tools_response": [
                ToolMessage(
                    content="Task not found: 1",
                    name="update_task_description",
                    tool_call_id="update-task-3",
                )
            ],
            "expected_plan": {"steps": []},
            "expected_log_content": ["Update description for task 'step1'"],
        },
        {
            "plan": {"steps": [{"id": "1", "description": "old step1"}]},
            "tool_calls": [
                {
                    "id": "update-task-4",
                    "name": "update_task_description",
                    "args": {
                        "task_id": "1",
                        "new_description": "new step1",
                    },
                }
            ],
            "tools_response": [
                ToolMessage(
                    content="Task updated: 1",
                    name="update_task_description",
                    tool_call_id="update-task-4",
                )
            ],
            "expected_plan": {"steps": [{"id": "1", "description": "new step1"}]},
            "expected_log_content": ["Update description for task 'new step1'"],
        },
        {
            "plan": {"steps": []},
            "tool_calls": [
                {
                    "id": "add-task-5",
                    "name": "add_new_task",
                    "args": {"description": "New task"},
                }
            ],
            "tools_response": [
                ToolMessage(
                    content="Step added: task-0",
                    name="add_new_task",
                    tool_call_id="add-task-5",
                )
            ],
            "expected_plan": {
                "steps": [
                    {
                        "id": "task-0",
                        "description": "New task",
                        "status": TaskStatus.NOT_STARTED,
                    }
                ]
            },
            "expected_log_content": ["Add new task to the plan: New task"],
        },
        {
            "plan": {"steps": [{"id": "1", "description": "Task to remove"}]},
            "tool_calls": [
                {
                    "id": "remove-task-6",
                    "name": "remove_task",
                    "args": {"task_id": "1", "description": "Test description 1"},
                }
            ],
            "tools_response": [
                ToolMessage(
                    content="Task removed: 1",
                    name="remove_task",
                    tool_call_id="remove-task-6",
                )
            ],
            "expected_plan": {"steps": []},
            "expected_log_content": ["Remove task 'Test description 1'"],
        },
        {
            "plan": {
                "steps": [
                    {
                        "id": "1",
                        "description": "Task to update",
                        "status": TaskStatus.NOT_STARTED,
                    }
                ]
            },
            "tool_calls": [
                {
                    "id": "set-status-7",
                    "name": "set_task_status",
                    "args": {
                        "task_id": "1",
                        "status": TaskStatus.IN_PROGRESS,
                        "description": "Test description",
                    },
                }
            ],
            "tools_response": [
                ToolMessage(
                    content="Task status set: 1 - In Progress",
                    name="set_task_status",
                    tool_call_id="set-status-7",
                )
            ],
            "expected_plan": {
                "steps": [
                    {
                        "id": "1",
                        "description": "Task to update",
                        "status": TaskStatus.IN_PROGRESS,
                    }
                ]
            },
            "expected_log_content": ["Set task 'Test description' to 'In Progress'"],
        },
        {
            "plan": {
                "steps": [
                    {
                        "id": "1",
                        "description": "Task 1",
                        "status": TaskStatus.NOT_STARTED,
                    },
                    {
                        "id": "2",
                        "description": "Task 2",
                        "status": TaskStatus.NOT_STARTED,
                    },
                ]
            },
            "tool_calls": [
                {
                    "id": "set-status-8a",
                    "name": "set_task_status",
                    "args": {
                        "task_id": "1",
                        "status": TaskStatus.IN_PROGRESS,
                        "description": "Test description",
                    },
                },
                {
                    "id": "update-task-8b",
                    "name": "update_task_description",
                    "args": {
                        "task_id": "2",
                        "new_description": "New description",
                    },
                },
            ],
            "tools_response": [
                ToolMessage(
                    content="Task status set: 1 - In Progress",
                    name="set_task_status",
                    tool_call_id="set-status-8a",
                ),
                ToolMessage(
                    content="Task updated: 2",
                    name="update_task_description",
                    tool_call_id="update-task-8b",
                ),
            ],
            "expected_plan": {
                "steps": [
                    {
                        "id": "1",
                        "description": "Task 1",
                        "status": TaskStatus.IN_PROGRESS,
                    },
                    {
                        "id": "2",
                        "description": "New description",
                        "status": TaskStatus.NOT_STARTED,
                    },
                ]
            },
            "expected_log_content": [
                "Set task 'Test description' to 'In Progress'",
                "Update description for task 'New description'",
            ],
        },
        {
            "plan": {
                "steps": [
                    {
                        "id": "1",
                        "description": "Task 1",
                        "status": TaskStatus.NOT_STARTED,
                    },
                    {
                        "id": "2",
                        "description": "Task 2",
                        "status": TaskStatus.NOT_STARTED,
                    },
                ]
            },
            "tool_calls": [
                {
                    "id": "set-status-9a",
                    "name": "set_task_status",
                    "args": {
                        "task_id": "1",
                        "status": TaskStatus.IN_PROGRESS,
                        "description": "Task 1",
                    },
                },
                {
                    "id": "remove-task-9b",
                    "name": "remove_task",
                    "args": {
                        "task_id": "2",
                        "description": "Task 2",
                    },
                },
            ],
            "tools_response": [
                ToolMessage(
                    content="Task status set: 1 - In Progress",
                    name="set_task_status",
                    tool_call_id="set-status-9a",
                ),
                ToolMessage(
                    content="Task removed: 2",
                    name="remove_task",
                    tool_call_id="remove-task-9b",
                ),
            ],
            "expected_plan": {
                "steps": [
                    {
                        "id": "1",
                        "description": "Task 1",
                        "status": TaskStatus.IN_PROGRESS,
                    },
                ]
            },
            "expected_log_content": [
                "Set task 'Task 1' to 'In Progress'",
                "Remove task 'Task 2'",
            ],
        },
        {
            "plan": {"steps": [{"id": "1", "description": "Task to remove"}]},
            "tool_calls": [
                {
                    "id": "remove-task-10a",
                    "name": "remove_task",
                    "args": {"task_id": "1", "description": "Test description 1"},
                },
                {
                    "id": "remove-task-10b",
                    "name": "remove_task",
                    "args": {"task_id": "1", "description": "Test description 1"},
                },
            ],
            "tools_response": [
                ToolMessage(
                    content="Task removed: 1",
                    name="remove_task",
                    tool_call_id="remove-task-10a",
                ),
                ToolMessage(
                    content="Task removed: 1",
                    name="remove_task",
                    tool_call_id="remove-task-10b",
                ),
            ],
            "expected_plan": {"steps": []},
            "expected_log_content": [
                "Remove task 'Test description 1'",
                "Remove task 'Test description 1'",
            ],
        },
    ],
)
@pytest.mark.usefixtures("mock_datetime")
async def test_state_manipulation(
    graph,
    workflow_state,
    test_case,
):
    workflow_state["conversation_history"]["planner"] = [
        AIMessage(
            content=[{"type": "text", "text": "test"}],
            tool_calls=test_case["tool_calls"],
            id="ai-msg-state-test",
        ),
    ]
    workflow_state["plan"] = test_case["plan"]

    result = await graph.ainvoke(workflow_state)

    assert (
        result["conversation_history"]["planner"][-len(test_case["tools_response"]) :]
        == test_case["tools_response"]
    )

    assert result["plan"] == test_case["expected_plan"]

    assert "ui_chat_log" in result
    ui_chat_logs = result["ui_chat_log"]
    assert len(ui_chat_logs) == len(test_case["expected_log_content"]) + 1

    agent_log = ui_chat_logs[0]
    assert agent_log["timestamp"] == "2025-01-01T12:00:00+00:00"
    assert agent_log["message_type"] == MessageTypeEnum.AGENT
    assert agent_log["content"] == "test"
    assert agent_log["tool_info"] is None

    for i, expected_content in enumerate(test_case["expected_log_content"]):
        tool_log = ui_chat_logs[i + 1]
        assert tool_log["timestamp"] == "2025-01-01T12:00:00+00:00"
        assert tool_log["message_type"] == MessageTypeEnum.TOOL
        assert tool_log["content"] == expected_content
        assert tool_log["tool_info"] is None


_ACCESS_DENIED = (
    "Access denied: Cannot access '.git/config' as it matches Duo Context Exclusion patterns. "
    "Path '.git/config' matches excluded pattern: '.git'."
)


def _failed_tool_info(tool_call_id: str, args: dict, error: ToolError) -> ToolInfo:
    return ToolInfo(
        name="test_tool",
        args=args,
        tool_response=ToolMessage(
            content=error["message"],
            status="error",
            name="test_tool",
            tool_call_id=tool_call_id,
        ),
        error=error,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    (
        "tool_call",
        "tool_side_effect",
        "tool_args_schema",
        "expected_response",
        "expected_error",
        "expected_log_prefix",
        "expected_tool_info",
        "expected_extra_log",
    ),
    [
        (
            {"id": "1", "name": "test_tool", "args": {}},
            TypeError("Wrong arguments"),
            AddNewTaskInput,
            "Tool test_tool execution failed due to wrong arguments. You must adhere to the tool args schema! The "
            "schema is: {'properties': {'description': {'description': 'The description of the new task to add', "
            "'title': 'Description', 'type': 'string'}}, 'required': ['description'], 'title': 'AddNewTaskInput', "
            "'type': 'object'}",
            False,
            "Failed: Using test_tool:  - Invalid arguments",
            ToolInfo(name="test_tool", args={}),
            {"context": "Tools executor raised TypeError"},
        ),
        (
            {"id": "2", "name": "test_tool", "args": {"invalid": "data"}},
            ValidationError.from_exception_data(
                title="validation_error",
                line_errors=[
                    {
                        "ctx": {"error": "Extra inputs are not permitted"},
                        "input": "data",
                        "loc": ("invalid",),
                        "type": "extra_forbidden",
                    }
                ],
            ),
            None,
            "Tool test_tool raised validation error 1 validation error for validation_error",
            False,
            "Failed: Using test_tool: invalid=data - Validation error",
            _failed_tool_info(
                "2",
                {"invalid": "data"},
                ToolError(message="invalid: Extra inputs are not permitted"),
            ),
            {"tool_call_fields": ["invalid"]},
        ),
        (
            {"id": "3", "name": "test_tool", "args": {"file_path": ".git/config"}},
            ToolException(_ACCESS_DENIED),
            None,  # tool_args_schema
            "Tool test_tool raised ToolException: Access denied: Cannot access '.git/config' as it "
            "matches Duo Context Exclusion patterns. Path '.git/config' matches excluded pattern: '.git'.",
            False,  # expected_error
            "Failed: Using test_tool: file_path=.git/config - Tool call failed: ToolException: "
            "Access denied: Cannot access '.git/config'",
            _failed_tool_info(
                "3", {"file_path": ".git/config"}, ToolError(message=_ACCESS_DENIED)
            ),
            {"context": "Tools executor raised error"},
        ),
    ],
)
@pytest.mark.usefixtures("mock_datetime")
@patch("duo_workflow_service.agents.tools_executor.log_exception")
@patch("duo_workflow_service.agents.tools_executor.duo_workflow_metrics")
async def test_run_error_handling(
    mock_duo_workflow_metrics,
    mock_log_exception,
    workflow_state,
    *,
    tool_call,
    tool_side_effect,
    tool_args_schema,
    internal_event_client: Mock,
    expected_response,
    expected_error,
    expected_log_prefix,
    expected_tool_info,
    expected_extra_log,
    flow_type: GLReportingEventContext,
):
    client_capabilities.set({"feature_a", "shell_command"})
    tool = mock_tool(side_effect=tool_side_effect, args_schema=tool_args_schema)

    mock_toolset = MagicMock(spec=Toolset)

    mock_toolset.resolve_tool_args = MagicMock(
        side_effect=lambda _name, args: dict(args)
    )

    mock_toolset.__contains__ = MagicMock(return_value=True)
    mock_toolset.__getitem__ = MagicMock(return_value=tool)

    tools_executor = ToolsExecutor(
        tools_agent_name="planner",
        toolset=mock_toolset,
        workflow_id="123",
        workflow_type=flow_type,
        internal_event_client=internal_event_client,
    )
    workflow_state["conversation_history"]["planner"] = [
        AIMessage(
            content=[{"type": "text", "text": "test"}],
            tool_calls=[tool_call],
            response_metadata={"stop_reason": "tool_call"},
            id="ai-msg-error-test",
        ),
    ]

    result = await tools_executor.run(workflow_state)

    assert internal_event_client.track_event.call_count == 1
    internal_event_client.track_event.assert_has_calls(
        [
            call(
                event_name=EventEnum.WORKFLOW_TOOL_FAILURE.value,
                additional_properties=InternalEventAdditionalProperties(
                    label=EventLabelEnum.WORKFLOW_TOOL_CALL_LABEL.value,
                    property=mock_tool().name,
                    value="123",
                    error=str(tool_side_effect),
                    error_type=type(tool_side_effect).__name__,
                    client_capabilities=ANY,
                ),
                category=flow_type.value,
            ),
        ]
    )

    assert set(
        internal_event_client.track_event.call_args.kwargs[
            "additional_properties"
        ].extra["client_capabilities"]
    ) == {
        "feature_a",
        "shell_command",
    }

    assert len(result) == 2
    response = cast(dict, result[0])["conversation_history"]["planner"][0]
    assert response.content.startswith(expected_response)

    updates = cast(Command, result[1]).update

    if expected_error:
        assert updates["status"] == WorkflowStatusEnum.ERROR  # type: ignore[index]

    ui_chat_logs = updates["ui_chat_log"]  # type: ignore[index]
    assert len(ui_chat_logs) == 2

    agent_log = ui_chat_logs[0]
    assert agent_log["timestamp"] == "2025-01-01T12:00:00+00:00"
    assert agent_log["message_type"] == MessageTypeEnum.AGENT
    assert agent_log["content"] == "test"
    assert agent_log["tool_info"] is None

    tool_log = ui_chat_logs[1]
    assert tool_log["timestamp"] == "2025-01-01T12:00:00+00:00"
    assert tool_log["message_type"] == MessageTypeEnum.TOOL
    assert tool_log["content"].startswith(expected_log_prefix)
    assert tool_log["tool_info"] == expected_tool_info
    assert_client_valid_tool_info(tool_log["tool_info"])

    mock_duo_workflow_metrics.count_agent_platform_tool_failure.assert_called_once_with(
        flow_type=flow_type.value,
        tool_name=mock_tool().name,
        failure_reason=type(tool_side_effect).__name__,
    )

    mock_log_exception.assert_called_once_with(
        tool_side_effect,
        extra=expected_extra_log,
    )

    tool.ainvoke.assert_called_once()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("tool_side_effect", "expected_response", "expected_card", "expected_tool_info"),
    [
        (
            ToolException("Action error: schema violation: X"),
            "Tool test_tool raised ToolException: Action error: schema violation: X",
            "Failed: Using test_tool:  - Tool call failed: ToolException: Action error: schema violation: X",
            _failed_tool_info(
                "1", {}, ToolError(message="Action error: schema violation: X")
            ),
        ),
        (
            ToolExceptionWithResponse(
                "Action error: schema violation: X", server_error="schema violation: X"
            ),
            "Tool test_tool raised ToolException: Action error: schema violation: X",
            "Failed: Using test_tool:  - Tool call failed: ToolExceptionWithResponse: "
            "schema violation: X",
            _failed_tool_info("1", {}, ToolError(message="schema violation: X")),
        ),
        (
            ToolExceptionWithResponse(
                "Action error: exit status 1", "command output", "exit status 1"
            ),
            "Tool test_tool raised ToolException: Action error: exit status 1 command output",
            "Failed: Using test_tool:  - Tool call failed: ToolExceptionWithResponse: "
            "exit status 1 command output",
            _failed_tool_info(
                "1", {}, ToolError(message="exit status 1", details="command output")
            ),
        ),
        (
            ToolExceptionWithResponse(
                "Action error: bad token glpat-AAAAABBBBCCCCDDDDEEEE",
                "echo glpat-AAAAABBBBCCCCDDDDEEEE",
                "bad token glpat-AAAAABBBBCCCCDDDDEEEE",
            ),
            "Tool test_tool raised ToolException: Action error: bad token glpat-AAAAABBBBCCCCDDDDEEEE "
            "echo glpat-AAAAABBBBCCCCDDDDEEEE",
            "Failed: Using test_tool:  - Tool call failed: ToolExceptionWithResponse: "
            "bad token [REDACTED] echo [REDACTED]",
            _failed_tool_info(
                "1",
                {},
                ToolError(message="bad token [REDACTED]", details="echo [REDACTED]"),
            ),
        ),
        (
            StartFlowError(_MISSING_PROJECT_MESSAGE, response=_MISSING_PROJECT_DETAIL),
            f"Tool test_tool raised ToolException: {_MISSING_PROJECT_MESSAGE} "
            f"{_MISSING_PROJECT_DETAIL}",
            "Failed: Using test_tool:  - Tool call failed: StartFlowError: "
            f"{_MISSING_PROJECT_DETAIL}",
            _failed_tool_info("1", {}, ToolError(message=_MISSING_PROJECT_DETAIL)),
        ),
        (
            StartFlowError(
                "Failed to start flow: HTTP 403: Flow is disabled.",
                response="Flow is disabled.",
            ),
            "Tool test_tool raised ToolException: Failed to start flow: HTTP 403: "
            "Flow is disabled. Flow is disabled.",
            "Failed: Using test_tool:  - Tool call failed: StartFlowError: Flow is disabled.",
            _failed_tool_info("1", {}, ToolError(message="Flow is disabled.")),
        ),
        (
            StartFlowError("Custom catalog flows need a project."),
            "Tool test_tool raised ToolException: Custom catalog flows need a project.",
            "Failed: Using test_tool:  - Tool call failed: StartFlowError: "
            "Custom catalog flows need a project.",
            _failed_tool_info(
                "1", {}, ToolError(message="Custom catalog flows need a project.")
            ),
        ),
        (
            ToolExceptionWithResponse(
                "Action error: exit status 1", "exit status 1", "exit status 1"
            ),
            "Tool test_tool raised ToolException: Action error: exit status 1 exit status 1",
            "Failed: Using test_tool:  - Tool call failed: ToolExceptionWithResponse: "
            "exit status 1",
            _failed_tool_info("1", {}, ToolError(message="exit status 1")),
        ),
        (
            RuntimeError("connection refused: postgres://10.0.0.5:5432"),
            "Tool test_tool raised ToolException: Unexpected error executing tool "
            "test_tool: connection refused: postgres://10.0.0.5:5432",
            "Failed: Using test_tool:  - Tool call failed: ToolException",
            ToolInfo(name="test_tool", args={}),
        ),
    ],
)
@pytest.mark.usefixtures("mock_datetime")
@patch("duo_workflow_service.agents.tools_executor.log_exception")
async def test_run_tool_exception_messages(
    _mock_log_exception,
    workflow_state,
    internal_event_client: Mock,
    flow_type: GLReportingEventContext,
    tool_side_effect,
    expected_response,
    expected_card,
    expected_tool_info,
):
    tool = mock_tool(side_effect=tool_side_effect)
    mock_toolset = MagicMock(spec=Toolset)
    mock_toolset.resolve_tool_args = MagicMock(
        side_effect=lambda _name, args: dict(args)
    )
    mock_toolset.__contains__ = MagicMock(return_value=True)
    mock_toolset.__getitem__ = MagicMock(return_value=tool)

    tools_executor = ToolsExecutor(
        tools_agent_name="planner",
        toolset=mock_toolset,
        workflow_id="123",
        workflow_type=flow_type,
        internal_event_client=internal_event_client,
    )
    workflow_state["conversation_history"]["planner"] = [
        AIMessage(
            content=[{"type": "text", "text": "test"}],
            tool_calls=[{"id": "1", "name": "test_tool", "args": {}}],
            response_metadata={"stop_reason": "tool_call"},
            id="ai-msg-tool-exception-test",
        ),
    ]

    result = await tools_executor.run(workflow_state)

    assert (
        cast(dict, result[0])["conversation_history"]["planner"][0].content
        == expected_response
    )
    tool_log = cast(Command, result[1]).update["ui_chat_log"][1]  # type: ignore[index]
    assert tool_log["content"] == expected_card
    assert tool_log["status"] == ToolStatus.FAILURE
    assert tool_log["tool_info"] == expected_tool_info


@pytest.mark.asyncio
@pytest.mark.usefixtures("mock_datetime")
@patch("duo_workflow_service.agents.tools_executor.duo_workflow_metrics")
async def test_run_error_max_tokens(
    mock_duo_workflow_metrics,
    workflow_state,
    internal_event_client: Mock,
    flow_type: GLReportingEventContext,
):
    mock_toolset = MagicMock(spec=Toolset)
    mock_toolset.resolve_tool_args = MagicMock(
        side_effect=lambda _name, args: dict(args)
    )
    client_capabilities.set({"feature_a", "shell_command"})

    mock_toolset.__contains__ = MagicMock(return_value=True)
    mock_toolset.__getitem__ = MagicMock(return_value=None)

    tool_call = {
        "id": "read-file-max-tokens",
        "name": "read_file",
        "args": {"file_path": "some-long-file-name-that-is-truncated-"},
    }

    tools_executor = ToolsExecutor(
        tools_agent_name="planner",
        toolset=mock_toolset,
        workflow_id="123",
        workflow_type=flow_type,
        internal_event_client=internal_event_client,
    )
    workflow_state["conversation_history"]["planner"] = [
        AIMessage(
            content=[{"type": "text", "text": "test"}],
            tool_calls=[tool_call],
            response_metadata={"finish_reason": "length"},
            id="ai-msg-max-tokens",
        ),
    ]

    result = await tools_executor.run(workflow_state)

    assert internal_event_client.track_event.call_count == 1
    internal_event_client.track_event.assert_has_calls(
        [
            call(
                event_name=EventEnum.WORKFLOW_TOOL_FAILURE.value,
                additional_properties=InternalEventAdditionalProperties(
                    label=EventLabelEnum.WORKFLOW_TOOL_CALL_LABEL.value,
                    property="read_file",
                    value="123",
                    error="Max tokens reached for tool read_file. Try a simpler request or using a different tool.",
                    error_type="IncompleteToolCallDueToMaxTokens",
                    client_capabilities=ANY,
                ),
                category=flow_type.value,
            ),
        ]
    )
    assert set(
        internal_event_client.track_event.call_args.kwargs[
            "additional_properties"
        ].extra["client_capabilities"]
    ) == {
        "feature_a",
        "shell_command",
    }
    assert len(result) == 2
    response = cast(dict, result[0])["conversation_history"]["planner"][0]
    assert response.content.startswith(
        "Tool read_file raised ToolException: Max tokens reached for tool read_file. "
        "Try a simpler request or using a different tool."
    )

    ui_chat_logs = cast(Command, result[1]).update["ui_chat_log"]  # type: ignore[index]
    assert len(ui_chat_logs) == 2

    tool_log = ui_chat_logs[1]
    assert tool_log["timestamp"] == "2025-01-01T12:00:00+00:00"
    assert tool_log["message_type"] == MessageTypeEnum.TOOL
    assert tool_log["content"].startswith(
        "Failed: Using read_file: file_path=some-long-file-name-that-is-truncated-"
        " - Tool call failed: IncompleteToolCallDueToMaxTokens"
    )
    max_tokens_message = (
        "Max tokens reached for tool read_file. "
        "Try a simpler request or using a different tool."
    )
    assert tool_log["tool_info"] == ToolInfo(
        args={"file_path": "some-long-file-name-that-is-truncated-"},
        name="read_file",
        tool_response=ToolMessage(
            content=max_tokens_message,
            status="error",
            name="read_file",
            tool_call_id="read-file-max-tokens",
        ),
        error=ToolError(message=max_tokens_message),
    )

    mock_duo_workflow_metrics.count_agent_platform_tool_failure.assert_called_once_with(
        flow_type=flow_type.value,
        tool_name="read_file",
        failure_reason="IncompleteToolCallDueToMaxTokens",
    )


class MockGetIssueInput(BaseModel):
    project_id: int = Field(description="Id of the project")
    issue_id: int = Field(description="The internal ID of the project issue")


class MockGetIssue(BaseTool):
    name: str = "get_issue"
    description: str = "Get a single issue in a GitLab project"
    args_schema: Type[BaseModel] = MockGetIssueInput

    async def _execute(self) -> str:
        return ""

    def _run(self) -> str:
        return ""

    def format_display_message(
        self, args: MockGetIssueInput, _tool_response: Any = None
    ) -> str:
        return f"Read issue #{args.issue_id} in project {args.project_id}"


@pytest.mark.parametrize("all_tools", [{"get_issue": MockGetIssue()}])
@pytest.mark.parametrize(
    "tool_name, args, expected_message",
    [
        (
            "get_issue",
            {"project_id": 123, "issue_id": 456},
            "Read issue #456 in project 123",
        ),
        ("get_plan", {}, None),  # Hidden tool
    ],
)
def test_get_tool_display_message_tool_lookup(
    tools_executor: ToolsExecutor, tool_name: str, args: dict, expected_message: str
):
    message = tools_executor.get_tool_display_message(tool_name, args)
    assert message == expected_message


@pytest.mark.parametrize("all_tools", [{}])
def test_get_tool_display_message_unknown_tool(tools_executor: ToolsExecutor):
    message = tools_executor.get_tool_display_message(
        "unknown_tool", {"param": "value"}
    )
    assert message == "Using unknown_tool: param=value"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "all_tools",
    [
        {
            "run_command": RunCommand(
                metadata={
                    "outbox": MagicMock(spec=Outbox),
                }
            )
        }
    ],
)
async def test_run_command_card_is_rendered_redacted_and_capped(
    workflow_state, tools_executor, mock_client_event
):
    """The command-output branch overwrites the card built a moment earlier, so it has to redo the same three steps.

    Without them the raw response reached the client uncapped and unscanned by the UI-only entropy detectors.
    """
    token = "glpat-AAAAABBBBCCCCDDDDEEEE"
    mock_client_event.actionResponse.plainTextResponse.response = (
        f'token "{token}"\n' + "x" * (TOOL_RESPONSE_MAX_DISPLAY_MSG * 2)
    )
    outbox_mock = tools_executor._toolset["run_command"].metadata["outbox"]
    outbox_mock.put_action_and_wait_for_response = AsyncMock(
        return_value=mock_client_event
    )
    workflow_state["conversation_history"]["planner"] = [
        AIMessage(
            content="testing",
            tool_calls=[
                {
                    "id": "run-command-secret",
                    "name": "run_command",
                    "args": {"program": "echo", "arguments": ["hi"], "flags": []},
                }
            ],
            id="ai-msg-run-command-secret",
        )
    ]

    result = await tools_executor.run(workflow_state)

    chat_log = cast(Command, result[-1]).update["ui_chat_log"][-1]
    assert chat_log["message_sub_type"] == "command_output"
    tool_info = chat_log["tool_info"]
    response = tool_info["tool_response"]
    assert isinstance(response.content, str)
    assert "[... display truncated:" in response.content
    assert len(response.content) <= TOOL_RESPONSE_MAX_DISPLAY_MSG + 80
    assert token not in response.content
    assert "[REDACTED]" in response.content
    assert response.status == "success"
    assert_client_valid_tool_info(tool_info)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "all_tools",
    [
        {
            "run_command": RunCommand(
                metadata={
                    "outbox": MagicMock(spec=Outbox),
                }
            )
        }
    ],
)
async def test_run_command_output(workflow_state, tools_executor, mock_client_event):
    # Configure the inbox mock to return the mock ClientEvent
    outbox_mock = tools_executor._toolset["run_command"].metadata["outbox"]

    outbox_mock.put_action_and_wait_for_response = AsyncMock(
        return_value=mock_client_event
    )

    workflow_state["conversation_history"]["planner"] = [
        AIMessage(
            content=[{"type": "text", "text": "testing"}],
            tool_calls=[
                {
                    "id": "run-command-test",
                    "name": "run_command",
                    "args": {
                        "program": "echo",
                        "arguments": ["/home"],
                        "flags": ["-l"],
                    },
                }
            ],
            id="ai-msg-run-command",
        )
    ]

    result = await tools_executor.run(workflow_state)

    update = cast(Command, result[-1]).update
    assert update and "ui_chat_log" in update
    ui_chat_logs = update["ui_chat_log"]

    assert ui_chat_logs[-1]["tool_info"]["tool_response"]
    assert ui_chat_logs[-1]["message_sub_type"] == "command_output"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "all_tools",
    [
        {
            "run_command": RunCommand(
                metadata={
                    "outbox": MagicMock(spec=Outbox),
                }
            )
        }
    ],
)
@pytest.mark.parametrize(
    "lsp_error, lsp_response, expected_status",
    [
        (
            "Command timed out after 10s\nPartial output:\nsome partial output",
            "",
            ToolStatus.TIMED_OUT,
        ),
        (
            "Command was interrupted by the user\nPartial output:\nsome partial output",
            "",
            ToolStatus.CANCELLED,
        ),
        (
            "",
            "/home output",
            ToolStatus.SUCCESS,
        ),
        (
            "Process exited with code 1\nsome error output",
            "",
            ToolStatus.FAILURE,
        ),
    ],
)
async def test_run_command_output_status_detection(
    workflow_state,
    tools_executor,
    mock_action_response,
    lsp_error,
    lsp_response,
    expected_status,
):
    """Test that timed-out and cancelled LSP error responses set the correct ToolStatus."""
    mock_action_response.plainTextResponse.error = lsp_error
    mock_action_response.plainTextResponse.response = lsp_response
    mock_client_event = contract_pb2.ClientEvent()
    mock_client_event.actionResponse.CopyFrom(mock_action_response)

    outbox_mock = tools_executor._toolset["run_command"].metadata["outbox"]
    outbox_mock.put_action_and_wait_for_response = AsyncMock(
        return_value=mock_client_event
    )

    workflow_state["conversation_history"]["planner"] = [
        AIMessage(
            content=[{"type": "text", "text": "testing"}],
            tool_calls=[
                {
                    "id": "run-command-status-test",
                    "name": "run_command",
                    "args": {
                        "program": "sleep",
                        "args": "30",
                    },
                }
            ],
            id="ai-msg-run-command-status",
        )
    ]

    result = await tools_executor.run(workflow_state)

    update = cast(Command, result[-1]).update
    assert update and "ui_chat_log" in update
    ui_chat_logs = update["ui_chat_log"]

    command_log = ui_chat_logs[-1]
    assert command_log["message_sub_type"] == "command_output"
    assert command_log["status"] == expected_status
    # The web frontend switches on this, not on the entry status, so a
    # failed command must not carry a card that says "success".
    assert command_log["tool_info"]["tool_response"].status == (
        "success" if expected_status == ToolStatus.SUCCESS else "error"
    )


def _planner_call(name: str, **args: Any) -> dict[str, Any]:
    return {"name": name, "args": args}


def _step(
    task_id: str, description: str, status: TaskStatus = TaskStatus.NOT_STARTED
) -> Task:
    return Task(id=task_id, description=description, status=status)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("tool_calls", "expected_steps"),
    [
        pytest.param(
            [
                _planner_call(
                    "update_task_description", task_id="task-0", new_description="new"
                ),
                _planner_call(
                    "set_task_status",
                    task_id="task-0",
                    status="Completed",
                    description="",
                ),
            ],
            [_step("task-0", "new", TaskStatus.COMPLETED), _step("task-1", "second")],
            id="description_then_status",
        ),
        pytest.param(
            [
                _planner_call(
                    "set_task_status",
                    task_id="task-0",
                    status="Completed",
                    description="",
                ),
                _planner_call(
                    "update_task_description", task_id="task-0", new_description="new"
                ),
            ],
            [_step("task-0", "new", TaskStatus.COMPLETED), _step("task-1", "second")],
            id="status_then_description",
        ),
        pytest.param(
            [
                _planner_call("remove_task", task_id="task-0", description=""),
                _planner_call(
                    "set_task_status",
                    task_id="task-0",
                    status="Completed",
                    description="",
                ),
            ],
            [_step("task-1", "second")],
            id="removed_task_stays_removed",
        ),
        pytest.param(
            [
                _planner_call("add_new_task", description="third"),
                _planner_call("add_new_task", description="fourth"),
            ],
            [
                _step("task-0", "first"),
                _step("task-1", "second"),
                _step("task-2", "third"),
                _step("task-3", "fourth"),
            ],
            id="two_new_tasks",
        ),
        pytest.param(
            [
                _planner_call("remove_task", task_id="task-0", description=""),
                _planner_call("add_new_task", description="third"),
            ],
            [_step("task-1", "second"), _step("task-2", "third")],
            id="new_task_after_removal_keeps_existing_task",
        ),
        pytest.param(
            [
                _planner_call("create_plan", tasks=["only"]),
                _planner_call(
                    "set_task_status",
                    task_id="task-0",
                    status="In Progress",
                    description="",
                ),
            ],
            [_step("task-0", "only", TaskStatus.IN_PROGRESS)],
            id="status_after_create_plan",
        ),
    ],
)
@pytest.mark.parametrize("state_type", [WorkflowState, ChatWorkflowState])
async def test_planner_calls_in_one_response_build_on_each_other(
    workflow_state, tools_executor, state_type, tool_calls, expected_steps
):
    graph_builder = StateGraph(state_type)
    graph_builder.add_node("exec", tools_executor.run)
    graph_builder.set_entry_point("exec")
    graph_builder.set_finish_point("exec")
    state = {
        "plan": Plan(steps=[_step("task-0", "first"), _step("task-1", "second")]),
        "status": workflow_state["status"],
        "conversation_history": {
            "planner": [
                AIMessage(
                    content="",
                    tool_calls=[
                        {**tool_call, "id": f"call-{index}"}
                        for index, tool_call in enumerate(tool_calls)
                    ],
                )
            ]
        },
        "ui_chat_log": [],
    }

    result = await graph_builder.compile().ainvoke(state)

    assert result["plan"]["steps"] == expected_steps


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "all_tools",
    [
        {
            "a": mock_tool(name="a", content="a" * 10000),
            "b": mock_tool(name="b", content="tool b"),
        }
    ],
)
@pytest.mark.usefixtures("mock_datetime")
async def test_multiple_tool_calls(workflow_state, graph):
    workflow_state["conversation_history"]["planner"] = [
        AIMessage(
            content=[{"type": "text", "text": "test"}],
            tool_calls=[
                {"id": "tool-a-call", "name": "a", "args": {"a1": 1}},
                {"id": "tool-b-call", "name": "b", "args": {"b1": 1}},
            ],
            id="ai-msg-multiple-tools",
        )
    ]

    result = await graph.ainvoke(workflow_state)

    assert result["conversation_history"]["planner"][-2:] == [
        ToolMessage(content="a" * 10000, name="a", tool_call_id="fake-call-1"),
        ToolMessage(content="tool b", name="b", tool_call_id="fake-call-1"),
    ]

    # Verify we have agent message + 2 tool messages
    assert len(result["ui_chat_log"]) == 3

    # Verify agent message
    assert result["ui_chat_log"][0] == {
        "message_type": MessageTypeEnum.AGENT,
        "message_sub_type": None,
        "content": "test",
        "timestamp": "2025-01-01T12:00:00+00:00",
        "status": ToolStatus.SUCCESS,
        "tool_info": None,
        "correlation_id": None,
        "additional_context": None,
        "message_id": "ai-msg-multiple-tools",
    }

    # Verify tool messages
    assert result["ui_chat_log"][-2:] == [
        {
            "message_type": MessageTypeEnum.TOOL,
            "message_sub_type": "a",
            "content": "Using a: a1=1",
            "timestamp": "2025-01-01T12:00:00+00:00",
            "status": ToolStatus.SUCCESS,
            "tool_info": {
                "name": "a",
                "args": {"a1": 1},
                "tool_response": ToolMessage(
                    content=render_for_display("a" * 10000, tool_name="a"),
                    name="a",
                    tool_call_id="fake-call-1",
                ),
            },
            "correlation_id": None,
            "additional_context": None,
            "message_id": "tool-a-call",
        },
        {
            "message_type": MessageTypeEnum.TOOL,
            "message_sub_type": "b",
            "content": "Using b: b1=1",
            "timestamp": "2025-01-01T12:00:00+00:00",
            "status": ToolStatus.SUCCESS,
            "tool_info": {
                "name": "b",
                "args": {"b1": 1},
                "tool_response": ToolMessage(
                    content="tool b", name="b", tool_call_id="fake-call-1"
                ),
            },
            "correlation_id": None,
            "additional_context": None,
            "message_id": "tool-b-call",
        },
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "all_tools",
    [
        {
            "a": mock_tool(name="a", content="tool a"),
            "b": mock_tool(name="b", content="tool b"),
        }
    ],
)
async def test_tool_calls_past_max_tool_calls_are_answered_without_running(
    workflow_state, tools_executor, all_tools
):
    """Each skipped call still gets a result and a failed card, so the provider accepts the history and no card
    spins."""
    graph_builder = StateGraph(WorkflowState)
    graph_builder.add_node(
        "exec",
        partial(tools_executor.run, max_tool_calls=1),
    )
    graph_builder.set_entry_point("exec")
    graph_builder.set_finish_point("exec")
    workflow_state["conversation_history"]["planner"] = [
        AIMessage(
            content="",
            tool_calls=[
                {"id": "call-a", "name": "a", "args": {}},
                {"id": "call-b", "name": "b", "args": {}},
            ],
        )
    ]

    result = await graph_builder.compile().ainvoke(workflow_state)

    all_tools["a"].ainvoke.assert_awaited_once()
    all_tools["b"].ainvoke.assert_not_called()
    assert result["conversation_history"]["planner"][-1] == ToolMessage(
        content=SKIPPED_TOOL_CALL_TEMPLATE.format(max_tool_calls=1),
        tool_call_id="call-b",
    )
    card = result["ui_chat_log"][-1]
    assert card["message_id"] == "call-b"
    assert card["status"] == ToolStatus.FAILURE
    assert card["tool_info"]["error"]["message"] == SKIPPED_TOOL_CALL_CARD_TEXT
    assert card["tool_info"]["tool_response"].content == SKIPPED_TOOL_CALL_CARD_TEXT
    assert_client_valid_tool_info(card["tool_info"])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "all_tools",
    [
        {
            "a": mock_tool(name="a", content="tool a"),
            "b": mock_tool(name="b", content="tool b"),
        }
    ],
)
async def test_skipped_tool_calls_get_the_given_notice(
    workflow_state, tools_executor, all_tools
):
    graph_builder = StateGraph(WorkflowState)
    graph_builder.add_node(
        "exec",
        partial(
            tools_executor.run,
            max_tool_calls=1,
            skipped_tool_call_notice="Skipped: limit reached.",
        ),
    )
    graph_builder.set_entry_point("exec")
    graph_builder.set_finish_point("exec")
    workflow_state["conversation_history"]["planner"] = [
        AIMessage(
            content="",
            tool_calls=[
                {"id": "call-a", "name": "a", "args": {}},
                {"id": "call-b", "name": "b", "args": {}},
            ],
        )
    ]

    result = await graph_builder.compile().ainvoke(workflow_state)

    assert result["conversation_history"]["planner"][-1] == ToolMessage(
        content="Skipped: limit reached.", tool_call_id="call-b"
    )
    card = result["ui_chat_log"][-1]
    assert card["tool_info"]["error"]["message"] == SKIPPED_TOOL_CALL_CARD_TEXT


class TestWebSearchLimit:
    @pytest.fixture(name="all_tools")
    def all_tools_fixture(self) -> dict[str, ToolType]:
        web_search = MagicMock(AgentCoreWebSearch)
        web_search.name = "web_search"
        web_search.args_schema = None
        web_search.ainvoke.return_value = ToolMessage(
            content="results", name="web_search", tool_call_id="fake-call-1"
        )
        return {"web_search": web_search, "a": mock_tool(name="a", content="tool a")}

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("earlier", "current", "max_tool_calls", "expected_skipped", "expected_cards"),
        [
            (
                [],
                ["web_search"] * 6 + ["a"],
                None,
                1,
                [None] * 5 + [SEARCH_LIMIT_REACHED_CARD_TEXT, None],
            ),
            (
                _response("r1", *["web_search"] * 3),
                ["web_search"] * 4 + ["a"],
                3,
                1,
                [None] * 2
                + [SEARCH_LIMIT_REACHED_CARD_TEXT]
                + [SKIPPED_TOOL_CALL_CARD_TEXT] * 2,
            ),
        ],
        ids=["over_limit_other_tool_still_runs", "tool_call_limit_applies_first"],
    )
    async def test_searches_past_the_request_limit_are_skipped(
        self,
        workflow_state,
        tools_executor,
        all_tools,
        earlier,
        current,
        max_tool_calls,
        expected_skipped,
        expected_cards,
    ):
        workflow_state["conversation_history"]["planner"] = [
            *earlier,
            *_response("now", *current)[:1],
        ]

        responses = await tools_executor.run(
            workflow_state, max_tool_calls=max_tool_calls
        )

        allowed = current[:max_tool_calls]
        assert (
            all_tools["web_search"].ainvoke.await_count
            == allowed.count("web_search") - expected_skipped
        )
        assert all_tools["a"].ainvoke.await_count == allowed.count("a")
        skipped = [
            r
            for r in responses
            if isinstance(r, dict)
            and r["conversation_history"]["planner"][0].content
            == SEARCH_LIMIT_REACHED_NOTICE
        ]
        assert len(skipped) == expected_skipped
        cards = [
            (
                card["tool_info"]["error"]["message"]
                if card["status"] == ToolStatus.FAILURE
                else None
            )
            for card in responses[-1].update["ui_chat_log"]
        ]
        assert cards == expected_cards


@pytest.mark.asyncio
async def test_run_with_missing_plan_key(tools_executor):
    state_without_plan = {
        "conversation_history": {
            "planner": [
                AIMessage(
                    content=[{"type": "text", "text": "test"}],
                    tool_calls=[
                        {"id": "1", "name": "test_tool", "args": {"param": "value"}}
                    ],
                )
            ]
        },
        "status": WorkflowStatusEnum.EXECUTION,
    }

    result = await tools_executor.run(state_without_plan)

    assert result is not None
    assert isinstance(result, list)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "all_tools",
    [{"secret_tool": mock_tool(name="secret_tool", content="original content")}],
)
@pytest.mark.usefixtures("mock_datetime")
@patch("duo_workflow_service.entities.state.redact_secrets_for_ui")
async def test_tool_response_is_passed_to_redact_secrets_for_ui(
    mock_redact, workflow_state, graph
):
    """The card's content goes through redact_secrets_for_ui as rendered text.

    The result is rendered to a string before redaction, same order as build_tool_info. The redactor must receive that
    string and the tool's name.
    """
    mock_redact.return_value = "original content"

    workflow_state["conversation_history"]["planner"] = [
        AIMessage(
            content=[{"type": "text", "text": "test"}],
            tool_calls=[{"id": "redact-test-call", "name": "secret_tool", "args": {}}],
            id="ai-msg-redact-test",
        )
    ]

    await graph.ainvoke(workflow_state)

    call_args = mock_redact.call_args
    assert call_args.args[0] == "original content"
    assert call_args.kwargs["tool_name"] == "secret_tool"


@pytest.mark.asyncio
@pytest.mark.parametrize("all_tools", [{"test_tool": mock_tool()}])
@pytest.mark.usefixtures("mock_datetime")
async def test_skip_agent_msg_prevents_duplicate_messages(
    all_tools, workflow_state, toolset, flow_type: GLReportingEventContext
):
    """Test that skip_agent_msg=True prevents agent messages from being added to ui_chat_log."""
    tool = all_tools["test_tool"]

    # Create ToolsExecutor with skip_agent_msg=True
    tools_executor = ToolsExecutor(
        tools_agent_name="planner",
        toolset=toolset,
        workflow_id="123",
        workflow_type=flow_type,
        skip_agent_msg=True,
    )

    workflow_state["conversation_history"]["planner"] = [
        AIMessage(
            content=[{"type": "text", "text": "I'll use a tool"}],
            tool_calls=[
                {
                    "id": "skip-agent-msg-tool-call",
                    "name": tool.name,
                    "args": {"tasks": [{"description": "step1"}]},
                }
            ],
            id="ai-msg-skip-test",
        )
    ]

    result = await tools_executor.run(workflow_state)

    update = cast(Command, result[-1]).update
    assert update and "ui_chat_log" in update
    ui_chat_log = update["ui_chat_log"]

    # Verify no agent message was added, only tool message
    assert len(ui_chat_log) == 1
    assert ui_chat_log[0]["message_type"] == MessageTypeEnum.TOOL
    assert (
        ui_chat_log[0]["content"] == "Using test_tool: tasks=[{'description': 'step1'}]"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("all_tools", [{"test_tool": mock_tool()}])
@pytest.mark.usefixtures("mock_datetime")
async def test_skip_agent_msg_false_adds_agent_message(
    all_tools, workflow_state, toolset, flow_type: GLReportingEventContext
):
    """Test that skip_agent_msg=False (default) adds agent messages to ui_chat_log."""
    tool = all_tools["test_tool"]

    # Create ToolsExecutor with skip_agent_msg=False (default)
    tools_executor = ToolsExecutor(
        tools_agent_name="planner",
        toolset=toolset,
        workflow_id="123",
        workflow_type=flow_type,
        skip_agent_msg=False,
    )

    workflow_state["conversation_history"]["planner"] = [
        AIMessage(
            content=[{"type": "text", "text": "I'll use a tool"}],
            tool_calls=[
                {
                    "id": "no-skip-agent-msg-tool-call",
                    "name": tool.name,
                    "args": {"tasks": [{"description": "step1"}]},
                }
            ],
            id="ai-msg-no-skip-test",
        )
    ]

    result = await tools_executor.run(workflow_state)

    update = cast(Command, result[-1]).update
    assert update and "ui_chat_log" in update
    ui_chat_log = update["ui_chat_log"]

    # Verify both agent message and tool message were added
    assert len(ui_chat_log) == 2
    assert ui_chat_log[0]["message_type"] == MessageTypeEnum.AGENT
    assert ui_chat_log[0]["content"] == "I'll use a tool"
    assert ui_chat_log[0]["message_id"] == "ai-msg-no-skip-test"
    assert ui_chat_log[1]["message_type"] == MessageTypeEnum.TOOL
    assert (
        ui_chat_log[1]["content"] == "Using test_tool: tasks=[{'description': 'step1'}]"
    )
    assert ui_chat_log[1]["message_id"] == "no-skip-agent-msg-tool-call"


@pytest.mark.asyncio
@pytest.mark.usefixtures("mock_datetime")
@patch("duo_workflow_service.agents.tools_executor.apply_security_scanning")
@patch("duo_workflow_service.agents.tools_executor.log_exception")
async def test_security_exception_creates_failure_ui_chat_log(
    mock_log_exception,
    mock_apply_security,
    workflow_state,
):
    """SecurityException creates UiChatLog with ToolStatus.FAILURE."""
    scan_result = ScanResult(
        detected=True,
        blocked=True,
        detection_type=DetectionType.PROMPT_INJECTION,
        details="Malicious content detected",
    )
    security_error = PromptInjectionDetectedError(scan_result, "test_tool")
    mock_apply_security.side_effect = security_error

    tool = mock_tool(name="test_tool", content="tool response")
    mock_toolset = MagicMock(spec=Toolset)
    mock_toolset.resolve_tool_args = MagicMock(
        side_effect=lambda _name, args: dict(args)
    )
    mock_toolset.__contains__ = MagicMock(return_value=True)
    mock_toolset.__getitem__ = MagicMock(return_value=tool)
    mock_toolset.get = MagicMock(return_value=tool)

    tools_executor = ToolsExecutor(
        tools_agent_name="planner",
        toolset=mock_toolset,
        workflow_id="123",
        workflow_type=GLReportingEventContext.from_workflow_definition(
            "software_development"
        ),
    )

    workflow_state["conversation_history"]["planner"] = [
        AIMessage(
            content=[{"type": "text", "text": "test"}],
            tool_calls=[{"id": "sec-test-1", "name": "test_tool", "args": {}}],
            id="ai-msg-security-test",
        )
    ]

    result = await tools_executor.run(workflow_state)

    # Verify security exception was logged
    mock_log_exception.assert_called_once()

    # Verify response content contains error message
    assert (
        "Security scan detected potentially malicious content"
        in result[0]["conversation_history"]["planner"][0].content
    )

    # Verify UI chat log has failure status
    update = cast(Command, result[-1]).update
    ui_chat_logs = update["ui_chat_log"]

    # Find the tool log (skip agent message)
    tool_log = next(
        log for log in ui_chat_logs if log["message_type"] == MessageTypeEnum.TOOL
    )

    assert tool_log["status"] == ToolStatus.FAILURE
    assert "Security error" in tool_log["content"]
    assert tool_log["tool_info"]["name"] == "test_tool"


@pytest.mark.asyncio
@pytest.mark.usefixtures("mock_datetime")
async def test_invalid_tool_call_handling(
    workflow_state,
    internal_event_client: Mock,
    flow_type: GLReportingEventContext,
):
    """Test that invalid tool calls are handled gracefully with error messages and UI logs."""
    # Create invalid tool calls
    invalid_tool_calls = [
        InvalidToolCall(
            type="invalid_tool_call",
            id="invalid-call-1",
            error="JSON parsing error: unexpected token",
            name="invalid_tool",
            args="{}",
        ),
    ]

    # Setup workflow state with invalid tool calls
    workflow_state["conversation_history"]["planner"] = [
        AIMessage(
            content=[{"type": "text", "text": "test"}],
            tool_calls=[],  # No valid tool calls
            invalid_tool_calls=invalid_tool_calls,
            id="ai-msg-invalid-tool-test",
        ),
    ]

    # Create ToolsExecutor
    mock_toolset = MagicMock(spec=Toolset)
    mock_toolset.resolve_tool_args = MagicMock(
        side_effect=lambda _name, args: dict(args)
    )
    tools_executor = ToolsExecutor(
        tools_agent_name="planner",
        toolset=mock_toolset,
        workflow_id="123",
        workflow_type=flow_type,
        internal_event_client=internal_event_client,
    )

    # Execute
    result = await tools_executor.run(workflow_state)

    # Verify conversation history contains error response
    assert len(result) == 2
    error_response = cast(dict, result[0])["conversation_history"]["planner"][0]
    assert isinstance(error_response, ToolMessage)
    assert error_response.tool_call_id == "invalid-call-1"
    assert (
        "While processing your request, GitLab Duo Chat encountered a problem making a call to the invalid_tool tool"
        in error_response.content
    )

    # Verify UI chat log
    update = cast(Command, result[-1]).update
    assert update is not None
    ui_chat_logs = update["ui_chat_log"]

    # Should have agent message + invalid tool call error message
    assert len(ui_chat_logs) == 2

    # Verify agent message
    assert ui_chat_logs[0]["message_type"] == MessageTypeEnum.AGENT
    assert ui_chat_logs[0]["content"] == "test"
    assert ui_chat_logs[0]["message_id"] == "ai-msg-invalid-tool-test"
    assert ui_chat_logs[0]["status"] == ToolStatus.SUCCESS
    assert ui_chat_logs[0]["timestamp"] == "2025-01-01T12:00:00+00:00"

    # Verify invalid tool call error message
    assert ui_chat_logs[1]["message_type"] == MessageTypeEnum.TOOL
    assert ui_chat_logs[1]["status"] == ToolStatus.FAILURE
    assert "Tool call error" in ui_chat_logs[1]["content"]
    assert ui_chat_logs[1]["message_id"] == "invalid-call-1"
    assert ui_chat_logs[1]["tool_info"] is None
    assert ui_chat_logs[1]["timestamp"] == "2025-01-01T12:00:00+00:00"


@pytest.mark.asyncio
@pytest.mark.usefixtures("mock_datetime")
async def test_invalid_tool_call_with_valid_tool_calls(
    workflow_state,
    internal_event_client: Mock,
    flow_type: GLReportingEventContext,
):
    """Test that invalid tool calls are handled alongside valid tool calls."""
    # Create mock tool
    tool = mock_tool(name="test_tool", content="test_tool result")

    # Create invalid tool calls
    invalid_tool_calls = [
        InvalidToolCall(
            type="invalid_tool_call",
            id="invalid-call-1",
            error="Malformed JSON",
            name="invalid_tool",
            args="{}",
        ),
    ]

    # Setup workflow state with both valid and invalid tool calls
    workflow_state["conversation_history"]["planner"] = [
        AIMessage(
            content=[{"type": "text", "text": "test"}],
            tool_calls=[
                {
                    "id": "valid-call-1",
                    "name": "test_tool",
                    "args": {"param": "value"},
                }
            ],
            invalid_tool_calls=invalid_tool_calls,
            id="ai-msg-mixed-tools-test",
        ),
    ]

    # Create mock toolset
    mock_toolset = MagicMock(spec=Toolset)
    mock_toolset.resolve_tool_args = MagicMock(
        side_effect=lambda _name, args: dict(args)
    )
    mock_toolset.__contains__ = MagicMock(return_value=True)
    mock_toolset.__getitem__ = MagicMock(return_value=tool)

    # Create ToolsExecutor
    tools_executor = ToolsExecutor(
        tools_agent_name="planner",
        toolset=mock_toolset,
        workflow_id="123",
        workflow_type=flow_type,
        internal_event_client=internal_event_client,
    )

    # Execute
    result = await tools_executor.run(workflow_state)

    # Verify conversation history contains both responses
    assert len(result) == 3  # valid tool response + invalid tool response + Command

    # Verify valid tool response
    valid_response = cast(dict, result[0])["conversation_history"]["planner"][0]
    assert isinstance(valid_response, ToolMessage)
    # The mock tool returns a hardcoded tool_call_id, so we just verify it's a ToolMessage with content
    assert valid_response.content == "test_tool result"

    # Verify invalid tool response
    invalid_response = cast(dict, result[1])["conversation_history"]["planner"][0]
    assert isinstance(invalid_response, ToolMessage)
    assert invalid_response.tool_call_id == "invalid-call-1"
    assert (
        "While processing your request, GitLab Duo Chat encountered a problem making a call to the invalid_tool tool"
        in invalid_response.content
    )

    # Verify UI chat logs
    update = cast(Command, result[-1]).update
    assert update is not None
    ui_chat_logs = update["ui_chat_log"]

    # Should have agent message + valid tool message + invalid tool message
    assert len(ui_chat_logs) == 3

    # Verify agent message
    assert ui_chat_logs[0]["message_type"] == MessageTypeEnum.AGENT

    # Verify valid tool message
    assert ui_chat_logs[1]["message_type"] == MessageTypeEnum.TOOL
    assert ui_chat_logs[1]["status"] == ToolStatus.SUCCESS
    assert ui_chat_logs[1]["message_id"] == "valid-call-1"

    # Verify invalid tool message
    assert ui_chat_logs[2]["message_type"] == MessageTypeEnum.TOOL
    assert ui_chat_logs[2]["status"] == ToolStatus.FAILURE
    assert ui_chat_logs[2]["message_id"] == "invalid-call-1"
    assert ui_chat_logs[2]["message_id"] == "invalid-call-1"


@pytest.mark.asyncio
@pytest.mark.usefixtures("mock_datetime")
async def test_tool_info_args_enriched_with_project_name(
    workflow_state,
    flow_type: GLReportingEventContext,
):
    """Test that tool execution uses resolve_project_name_for_tool to enrich tool_info args."""
    tool = mock_tool(name="get_issue", content="issue details")

    mock_toolset = MagicMock(spec=Toolset)

    mock_toolset.resolve_tool_args = MagicMock(
        side_effect=lambda _name, args: dict(args)
    )
    mock_toolset.__contains__ = MagicMock(return_value=True)
    mock_toolset.__getitem__ = MagicMock(return_value=tool)

    tools_executor = ToolsExecutor(
        tools_agent_name="planner",
        toolset=mock_toolset,
        workflow_id="123",
        workflow_type=flow_type,
    )

    tool_args = {"project_id": 42, "issue_id": 1}
    workflow_state["project"] = {
        "id": 42,
        "name": "my-project",
        "description": "",
        "http_url_to_repo": "",
        "web_url": "",
        "default_branch": "main",
        "languages": [],
        "exclusion_rules": None,
    }
    workflow_state["conversation_history"]["planner"] = [
        AIMessage(
            content=[{"type": "text", "text": "test"}],
            tool_calls=[{"id": "call-1", "name": "get_issue", "args": tool_args}],
            id="ai-msg-project-name-test",
        )
    ]

    with patch(
        "duo_workflow_service.agents.tools_executor.resolve_project_name_for_tool",
        return_value="my-project",
    ) as mock_resolve:
        result = await tools_executor.run(workflow_state)

        mock_resolve.assert_called_once()

    update = cast(Command, result[-1]).update
    assert update is not None
    ui_chat_logs = update["ui_chat_log"]
    tool_log = next(
        log for log in ui_chat_logs if log["message_type"] == MessageTypeEnum.TOOL
    )

    assert tool_log["tool_info"]["args"]["project_name"] == "my-project"


@pytest.mark.asyncio
async def test_handle_tier_access_denied(all_tools, toolset, workflow_state, flow_type):
    tier_tool = mock_tool(
        name="list_vulnerabilities",
        side_effect=TierAccessDeniedException(
            required_plan="ultimate", feature="security_dashboard"
        ),
    )
    all_tools["list_vulnerabilities"] = tier_tool
    toolset = Toolset(pre_approved=set(), all_tools=all_tools)
    executor = ToolsExecutor(
        tools_agent_name="planner",
        toolset=toolset,
        workflow_id="123",
        workflow_type=flow_type,
    )

    workflow_state["conversation_history"]["planner"] = [
        AIMessage(
            content=[{"type": "text", "text": "listing vulnerabilities"}],
            tool_calls=[
                {
                    "id": "call-tier-1",
                    "name": "list_vulnerabilities",
                    "args": {"project_full_path": "ns/project"},
                }
            ],
            id="ai-msg-tier",
        )
    ]

    result = await executor.run(workflow_state)

    tool_msg = result[0]["conversation_history"]["planner"][0]
    response_data = json.loads(tool_msg.content)
    assert response_data["error"] == "tier_access_denied"
    assert response_data["required_plan"] == "ultimate"
    assert (
        response_data["link_url"] == "https://docs.gitlab.com/user/duo_agent_platform/"
    )

    update = cast(Command, result[-1]).update
    ui_chat_logs = update["ui_chat_log"]
    tool_log = next(
        log for log in ui_chat_logs if log.get("message_type") == MessageTypeEnum.TOOL
    )
    assert tool_log["status"] == ToolStatus.FAILURE
    assert "Ultimate" in tool_log["content"]


@pytest.mark.asyncio
async def test_tool_executions_tracked_on_success(
    workflow_state,
    internal_event_client: Mock,
    flow_type: GLReportingEventContext,
):
    """Test that successful tool calls append tool names to tool_executions context var."""
    init_tool_executions()

    mock_toolset = MagicMock(spec=Toolset)

    mock_toolset.resolve_tool_args = MagicMock(
        side_effect=lambda _name, args: dict(args)
    )
    mock_toolset.__contains__ = MagicMock(return_value=True)
    mock_toolset.__getitem__ = MagicMock(return_value=mock_tool())

    client_capabilities.set(set())

    tools_executor = ToolsExecutor(
        tools_agent_name="planner",
        toolset=mock_toolset,
        workflow_id="123",
        workflow_type=flow_type,
        internal_event_client=internal_event_client,
    )

    workflow_state["conversation_history"]["planner"] = [
        AIMessage(
            content=[{"type": "text", "text": "test"}],
            tool_calls=[
                {"id": "call-1", "name": "test_tool", "args": {"param": "value"}},
            ],
            id="ai-msg-tool-exec-tracking",
        )
    ]

    await tools_executor.run(workflow_state)

    assert tool_executions.get() == ["test_tool"]


@pytest.mark.asyncio
async def test_tool_executions_not_tracked_on_failure(
    workflow_state,
    internal_event_client: Mock,
    flow_type: GLReportingEventContext,
):
    """Test that failed tool calls do not append to tool_executions context var."""
    init_tool_executions()

    tool = mock_tool(side_effect=TypeError("Wrong arguments"))
    mock_toolset = MagicMock(spec=Toolset)
    mock_toolset.resolve_tool_args = MagicMock(
        side_effect=lambda _name, args: dict(args)
    )
    mock_toolset.__contains__ = MagicMock(return_value=True)
    mock_toolset.__getitem__ = MagicMock(return_value=tool)

    client_capabilities.set(set())

    tools_executor = ToolsExecutor(
        tools_agent_name="planner",
        toolset=mock_toolset,
        workflow_id="123",
        workflow_type=flow_type,
        internal_event_client=internal_event_client,
    )

    workflow_state["conversation_history"]["planner"] = [
        AIMessage(
            content=[{"type": "text", "text": "test"}],
            tool_calls=[
                {"id": "call-1", "name": "test_tool", "args": {}},
            ],
            id="ai-msg-tool-exec-failure",
        )
    ]

    await tools_executor.run(workflow_state)

    assert tool_executions.get() == []


@pytest.mark.asyncio
async def test_tool_executions_skipped_when_not_initialized(
    workflow_state,
    internal_event_client: Mock,
    flow_type: GLReportingEventContext,
):
    """Test that tool tracking does not raise when tool_executions is not initialized."""

    tool_executions.set(None)

    mock_toolset = MagicMock(spec=Toolset)

    mock_toolset.resolve_tool_args = MagicMock(
        side_effect=lambda _name, args: dict(args)
    )
    mock_toolset.__contains__ = MagicMock(return_value=True)
    mock_toolset.__getitem__ = MagicMock(return_value=mock_tool())

    client_capabilities.set(set())

    tools_executor = ToolsExecutor(
        tools_agent_name="planner",
        toolset=mock_toolset,
        workflow_id="123",
        workflow_type=flow_type,
        internal_event_client=internal_event_client,
    )

    workflow_state["conversation_history"]["planner"] = [
        AIMessage(
            content=[{"type": "text", "text": "test"}],
            tool_calls=[
                {"id": "call-1", "name": "test_tool", "args": {"param": "value"}},
            ],
            id="ai-msg-tool-exec-not-init",
        )
    ]

    await tools_executor.run(workflow_state)
    assert tool_executions.get() is None


def _executor_with_toolset(toolset):
    return ToolsExecutor(
        tools_agent_name="planner",
        toolset=toolset,
        workflow_id="123",
        workflow_type=GLReportingEventContext.from_workflow_definition(
            "software_development"
        ),
    )


def test_tool_version_returns_str_when_tool_in_toolset():
    tool = mock_tool(name="test_tool")
    tool.tool_version = Version("2.3.4")
    toolset = MagicMock(spec=Toolset)
    toolset.resolve_tool_args = MagicMock(side_effect=lambda _name, args: dict(args))
    toolset.__contains__ = MagicMock(return_value=True)
    toolset.__getitem__ = MagicMock(return_value=tool)

    assert _executor_with_toolset(toolset)._tool_version("test_tool") == "2.3.4"


def test_tool_version_none_when_tool_absent():
    toolset = MagicMock(spec=Toolset)
    toolset.resolve_tool_args = MagicMock(side_effect=lambda _name, args: dict(args))
    toolset.__contains__ = MagicMock(return_value=False)

    assert _executor_with_toolset(toolset)._tool_version("missing") is None


def test_tool_version_none_when_tool_has_no_version():
    # In the toolset but the tool exposes no tool_version.
    tool = mock_tool(name="test_tool")
    tool.tool_version = None
    toolset = MagicMock(spec=Toolset)
    toolset.resolve_tool_args = MagicMock(side_effect=lambda _name, args: dict(args))
    toolset.__contains__ = MagicMock(return_value=True)
    toolset.__getitem__ = MagicMock(return_value=tool)

    assert _executor_with_toolset(toolset)._tool_version("test_tool") is None


@pytest.mark.usefixtures("mock_datetime")
def test_create_tool_ui_chat_log_threads_tool_version():
    """The tool's semantic version is stamped onto tool_info so the client can version the tool→component contract for
    generative UI."""
    tool = mock_tool(name="test_tool")
    tool.tool_version = Version("2.3.4")
    toolset = MagicMock(spec=Toolset)
    toolset.resolve_tool_args = MagicMock(side_effect=lambda _name, args: dict(args))
    toolset.__contains__ = MagicMock(return_value=True)
    toolset.__getitem__ = MagicMock(return_value=tool)

    log = _executor_with_toolset(toolset)._create_tool_ui_chat_log(
        {"name": "test_tool", "args": {}, "id": "c1"},
    )

    assert log["tool_info"]["tool_version"] == "2.3.4"


@pytest.mark.usefixtures("mock_datetime")
def test_create_tool_ui_chat_log_omits_version_when_tool_absent():
    toolset = MagicMock(spec=Toolset)
    toolset.resolve_tool_args = MagicMock(side_effect=lambda _name, args: dict(args))
    toolset.__contains__ = MagicMock(return_value=False)

    log = _executor_with_toolset(toolset)._create_tool_ui_chat_log(
        {"name": "unknown_tool", "args": {}, "id": "c1"},
    )

    assert "tool_version" not in log["tool_info"]


def _card_for(tool) -> ToolInfo:
    toolset = MagicMock(spec=Toolset)
    toolset.__contains__ = MagicMock(return_value=True)
    toolset.__getitem__ = MagicMock(return_value=tool)

    log = _executor_with_toolset(toolset)._create_tool_ui_chat_log(
        {"name": "web_search", "args": {"query": "gitlab"}, "id": "c1"},
        tool_response=ToolMessage(content="search output", tool_call_id="c1"),
    )
    return log["tool_info"]


@pytest.mark.usefixtures("mock_datetime")
def test_create_tool_ui_chat_log_adds_display_sources():
    links = [{"title": "GitLab Docs", "url": "https://docs.gitlab.com/"}]
    tool = MagicMock(spec=DuoBaseTool)
    tool.tool_version = None
    tool.display_sources.return_value = links

    assert _card_for(tool)["sources"] == links
    tool.display_sources.assert_called_once_with("search output")


@pytest.mark.usefixtures("mock_datetime")
def test_create_tool_ui_chat_log_omits_empty_display_sources():
    tool = MagicMock(spec=DuoBaseTool)
    tool.tool_version = None
    tool.display_sources.return_value = []

    assert "sources" not in _card_for(tool)


@pytest.mark.usefixtures("mock_datetime")
def test_create_tool_ui_chat_log_omits_sources_for_non_duo_tools():
    tool = mock_tool(name="web_search")
    tool.tool_version = None

    assert "sources" not in _card_for(tool)


def _governance_executor(
    toolset: Toolset,
    internal_event_client: Mock,
    flow_type: GLReportingEventContext,
) -> ToolsExecutor:
    return ToolsExecutor(
        tools_agent_name="planner",
        toolset=toolset,
        workflow_id="123",
        workflow_type=flow_type,
        internal_event_client=internal_event_client,
    )


def _tool_call_state(workflow_state, tool_name: str, args: dict):
    workflow_state["conversation_history"]["planner"] = [
        AIMessage(
            content="test",
            tool_calls=[
                {
                    "id": "call-1",
                    "name": tool_name,
                    "args": args,
                    "type": "tool_call",
                }
            ],
        ),
    ]
    return workflow_state


@pytest.mark.asyncio
async def test_denied_tool_call_tracks_block_event(
    workflow_state,
    all_tools: dict[str, ToolType],
    internal_event_client: Mock,
    flow_type: GLReportingEventContext,
):
    """A call to a tool stripped by governance deny rules tracks a block event."""
    toolset = Toolset(
        pre_approved=set(),
        all_tools=all_tools,
        denied_tools={"denied_tool"},
    )
    tools_executor = _governance_executor(toolset, internal_event_client, flow_type)
    state = _tool_call_state(
        workflow_state, "denied_tool", {"secret_arg": "sensitive-value"}
    )

    result = await tools_executor.run(state)

    internal_event_client.track_event.assert_called_once_with(
        event_name=EventEnum.WORKFLOW_TOOL_BLOCKED.value,
        additional_properties=InternalEventAdditionalProperties(
            label=flow_type.value,
            property="denied_tool",
            value="123",
            tool_name="denied_tool",
        ),
        category=flow_type.value,
    )
    # Privacy: tool arguments must never appear in the payload
    assert "sensitive-value" not in str(
        internal_event_client.track_event.call_args.kwargs
    )
    # Response text stays byte-identical
    assert (
        cast(dict, result[0])["conversation_history"]["planner"][0].content
        == "Tool denied_tool not found"
    )


@pytest.mark.asyncio
async def test_unknown_tool_call_does_not_track_block_event(
    workflow_state,
    all_tools: dict[str, ToolType],
    internal_event_client: Mock,
    flow_type: GLReportingEventContext,
):
    """A hallucinated/unknown tool that was not stripped by deny rules tracks no block event."""
    toolset = Toolset(
        pre_approved=set(),
        all_tools=all_tools,
        denied_tools={"denied_tool"},
    )
    tools_executor = _governance_executor(toolset, internal_event_client, flow_type)
    state = _tool_call_state(workflow_state, "hallucinated_tool", {})

    result = await tools_executor.run(state)

    internal_event_client.track_event.assert_not_called()
    assert (
        cast(dict, result[0])["conversation_history"]["planner"][0].content
        == "Tool hallucinated_tool not found"
    )


class TestStructuredContentInToolCard:
    """The legacy engine's tool card renders structured content as a string, the same way build_tool_info does on the v1
    path, and keeps the ToolMessage wrapper the agentic-chat client reads .content/.status off."""

    async def _card(
        self,
        workflow_state,
        flow_type,
        content,
        name="read_file",
        tool_call_id="call_1",
    ):
        """Run one read_file call whose tool returns *content* and return the card the executor built for it."""
        tool = mock_tool(name="read_file")
        tool.ainvoke.return_value = ToolMessage(
            content=content, name=name, tool_call_id=tool_call_id
        )
        executor = ToolsExecutor(
            tools_agent_name="planner",
            toolset=Toolset(pre_approved=set(), all_tools={"read_file": tool}),
            workflow_id="123",
            workflow_type=flow_type,
        )
        workflow_state["conversation_history"]["planner"] = [
            AIMessage(
                content="reading",
                tool_calls=[
                    {
                        "id": tool_call_id,
                        "name": "read_file",
                        "args": {"file_path": "./f"},
                    }
                ],
                id="ai-msg-card",
            )
        ]

        result = await executor.run(workflow_state)

        tool_log = cast(Command, result[-1]).update["ui_chat_log"][-1]
        assert tool_log["message_type"] == MessageTypeEnum.TOOL
        tool_info = tool_log["tool_info"]
        assert tool_info is not None
        assert_client_valid_tool_info(tool_info)
        return tool_info["tool_response"]

    @pytest.mark.asyncio
    async def test_image_block_list_becomes_placeholder_string(
        self, workflow_state, flow_type
    ):
        payload = "C" * 8192
        response = await self._card(
            workflow_state,
            flow_type,
            [
                {
                    "type": "text",
                    "text": "Read image file: ./shot.png (image/png, 6 KB).",
                },
                {"type": "image", "base64": payload, "mime_type": "image/png"},
            ],
        )

        assert response.content == (
            "Read image file: ./shot.png (image/png, 6 KB).\n"
            "[image/png removed from history after its turn]"
        )
        assert payload not in response.content

    @pytest.mark.asyncio
    async def test_text_only_list_becomes_string(self, workflow_state, flow_type):
        # Without flattening, `[:TOOL_RESPONSE_MAX_DISPLAY_MSG]` sliced a
        # *list*, so up to 4096 dicts landed in a field the client validates
        # as a string.
        response = await self._card(
            workflow_state, flow_type, [{"type": "text", "text": "x"}]
        )

        assert response.content == "x"

    @pytest.mark.asyncio
    async def test_flattened_list_is_capped(self, workflow_state, flow_type):
        blocks = [{"type": "text", "text": "y" * TOOL_RESPONSE_MAX_DISPLAY_MSG}] * 2

        response = await self._card(workflow_state, flow_type, blocks)

        assert response.content.startswith("y" * TOOL_RESPONSE_MAX_DISPLAY_MSG)
        assert "[... display truncated:" in response.content

    @pytest.mark.asyncio
    async def test_flattened_list_is_redacted(self, workflow_state, flow_type):
        token = "glpat-AAAAABBBBCCCCDDDDEEEE"

        response = await self._card(
            workflow_state, flow_type, [{"type": "text", "text": f"token {token}"}]
        )

        assert token not in response.content
        assert "[REDACTED]" in response.content

    @pytest.mark.asyncio
    async def test_string_tool_response_unchanged(self, workflow_state, flow_type):
        response = await self._card(
            workflow_state, flow_type, "ordinary output", tool_call_id="call_2"
        )

        assert response.content == "ordinary output"

    @pytest.mark.asyncio
    async def test_card_name_falls_back_to_the_tool_name(
        self, workflow_state, flow_type
    ):
        """The client validates `name` as a string, and langchain leaves it unset when a tool returns its own
        ToolMessage rather than a raw value."""
        assert ToolMessage(content="out", tool_call_id="call_3").name is None

        card = await self._card(
            workflow_state, flow_type, "out", name=None, tool_call_id="call_3"
        )

        assert isinstance(card, ToolMessage)
        assert card.name == "read_file"


@pytest.mark.asyncio
@pytest.mark.usefixtures("mock_datetime")
@patch("duo_workflow_service.agents.tools_executor.log_exception")
async def test_a_target_rules_denial_is_tracked_as_a_block_not_an_exception(
    mock_log_exception,
    workflow_state,
    internal_event_client: Mock,
    flow_type: GLReportingEventContext,
):
    tool = mock_tool(
        side_effect=ToolCallDeniedByTargetRules(
            "test_tool is denied by the AI tool rules of group-b/project."
        )
    )
    mock_toolset = MagicMock(spec=Toolset)
    mock_toolset.resolve_tool_args = MagicMock(
        side_effect=lambda _name, args: dict(args)
    )
    mock_toolset.__contains__ = MagicMock(return_value=True)
    mock_toolset.__getitem__ = MagicMock(return_value=tool)
    tools_executor = ToolsExecutor(
        tools_agent_name="planner",
        toolset=mock_toolset,
        workflow_id="123",
        workflow_type=flow_type,
        internal_event_client=internal_event_client,
    )
    state = _tool_call_state(workflow_state, "test_tool", {})

    result = await tools_executor.run(state)

    mock_log_exception.assert_not_called()
    tracked = [
        call.kwargs.get("event_name")
        for call in internal_event_client.track_event.call_args_list
    ]
    assert EventEnum.WORKFLOW_TOOL_FAILURE.value not in tracked
    internal_event_client.track_event.assert_any_call(
        event_name=EventEnum.WORKFLOW_TOOL_BLOCKED.value,
        additional_properties=InternalEventAdditionalProperties(
            label=flow_type.value,
            property="test_tool",
            value="123",
            tool_name="test_tool",
        ),
        category=flow_type.value,
    )
    assert "denied by the AI tool rules of group-b/project" in str(
        cast(dict, result[0])["conversation_history"]["planner"][0].content
    )


@pytest.mark.asyncio
@pytest.mark.usefixtures("mock_datetime")
@patch("duo_workflow_service.agents.tools_executor.log_exception")
async def test_a_failed_target_rules_check_is_reported_as_an_exception(
    mock_log_exception,
    workflow_state,
    internal_event_client: Mock,
    flow_type: GLReportingEventContext,
):
    error = TargetToolGovernanceUnavailable(
        "test_tool was not run because GitLab could not check the AI tool rules of its target."
    )
    tool = mock_tool(side_effect=error)
    mock_toolset = MagicMock(spec=Toolset)
    mock_toolset.resolve_tool_args = MagicMock(
        side_effect=lambda _name, args: dict(args)
    )
    mock_toolset.__contains__ = MagicMock(return_value=True)
    mock_toolset.__getitem__ = MagicMock(return_value=tool)
    tools_executor = ToolsExecutor(
        tools_agent_name="planner",
        toolset=mock_toolset,
        workflow_id="123",
        workflow_type=flow_type,
        internal_event_client=internal_event_client,
    )
    state = _tool_call_state(workflow_state, "test_tool", {})

    await tools_executor.run(state)

    mock_log_exception.assert_called_once()
    tracked = [
        call.kwargs.get("event_name")
        for call in internal_event_client.track_event.call_args_list
    ]
    assert EventEnum.WORKFLOW_TOOL_BLOCKED.value not in tracked


@pytest.mark.asyncio
async def test_run_runs_each_tool_as_the_current_tool_call(
    workflow_state, flow_type: GLReportingEventContext
):
    current_calls = []

    async def record_current_call(tool_call):
        current_calls.append((current_tool_call_id.get(), current_tool_call_name.get()))
        return ToolMessage(
            content="done", name="test_tool", tool_call_id=tool_call["id"]
        )

    mock_toolset = MagicMock(spec=Toolset)
    mock_toolset.__contains__ = MagicMock(return_value=True)
    mock_toolset.__getitem__ = MagicMock(
        return_value=mock_tool(side_effect=record_current_call)
    )
    tools_executor = ToolsExecutor(
        tools_agent_name="planner",
        toolset=mock_toolset,
        workflow_id="123",
        workflow_type=flow_type,
    )
    workflow_state["conversation_history"]["planner"] = [
        AIMessage(
            content="test",
            tool_calls=[
                {"id": "call-1", "name": "test_tool", "args": {}},
                {"id": "call-2", "name": "test_tool", "args": {}},
            ],
        ),
    ]

    await tools_executor.run(workflow_state)

    assert current_calls == [("call-1", "test_tool"), ("call-2", "test_tool")]
    assert current_tool_call_id.get() is None
    assert current_tool_call_name.get() is None


class _ProjectEchoTool(BaseTool):
    name: str = "project_echo"
    description: str = "Echoes the project it was given."

    def _run(self, project_id: str, internal: bool = False) -> str:
        return f"project={project_id} internal={internal}"


@pytest.mark.asyncio
@pytest.mark.usefixtures("mock_datetime")
async def test_run_applies_flow_tool_options_before_invoking_the_tool(
    workflow_state,
    internal_event_client: Mock,
    flow_type: GLReportingEventContext,
):
    tool = _ProjectEchoTool()
    toolset = Toolset(
        pre_approved={tool.name},
        all_tools={tool.name: tool},
        tool_options={
            tool.name: {"project_id": WORKFLOW_PROJECT_ID_OPTION, "internal": True}
        },
        project=cast(Project, {"id": 6}),
    )
    tools_executor = ToolsExecutor(
        tools_agent_name="planner",
        toolset=toolset,
        workflow_id="123",
        workflow_type=flow_type,
        internal_event_client=internal_event_client,
    )
    workflow_state["conversation_history"]["planner"] = [
        AIMessage(
            content=[{"type": "text", "text": "test"}],
            tool_calls=[
                {
                    "id": "1",
                    "name": tool.name,
                    "args": {"project_id": "999", "internal": False},
                }
            ],
            response_metadata={"stop_reason": "tool_call"},
            id="ai-msg-tool-options-test",
        ),
    ]

    result = await tools_executor.run(workflow_state)

    assert (
        cast(dict, result[0])["conversation_history"]["planner"][0].content
        == "project=6 internal=True"
    )
