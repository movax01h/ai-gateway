"""Test suite for ToolNodeWithErrorCorrection class."""

# pylint: disable=file-naming-for-tests,import-outside-toplevel

import json
from unittest.mock import AsyncMock, MagicMock, Mock, patch

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import BaseTool
from pydantic import ValidationError, create_model

from duo_workflow_service.agent_platform.utils.exceptions import (
    ToolBlockedByAdministratorError,
)
from duo_workflow_service.agent_platform.utils.tool_event_tracker import (
    ToolEventTracker,
)
from duo_workflow_service.agent_platform.v1.components.one_off.nodes.tool_node_with_error_correction import (
    ATTEMPTS_REMAINING_SENTINEL,
    MAX_ATTEMPTS_SENTINEL,
    NO_TOOL_CALLS_FEEDBACK_PREFIX,
    SUCCESS_SENTINEL,
    ToolExecutionStatus,
    ToolNodeWithErrorCorrection,
)
from duo_workflow_service.agent_platform.v1.components.one_off.ui_log import (
    UILogEventsOneOff,
    UILogWriterOneOffTools,
    one_off_ui_log_writer_class,
)
from duo_workflow_service.agent_platform.v1.state import FlowStateKeys, IOKey
from duo_workflow_service.agent_platform.v1.ui_log import UIHistory
from duo_workflow_service.entities.native_web_history import to_history
from duo_workflow_service.entities.server_tool_blocks import (
    SEARCH_LIMIT_REACHED_CARD_TEXT,
)
from duo_workflow_service.security.prompt_security import SecurityException
from duo_workflow_service.tools.toolset import WORKFLOW_PROJECT_ID_OPTION, Toolset
from duo_workflow_service.tools.web_search import (
    SEARCH_LIMIT_REACHED_NOTICE,
    AgentCoreWebSearch,
)
from lib.context import current_tool_call_id, current_tool_call_name
from lib.internal_events.event_enum import EventEnum
from tests.duo_workflow_service.tools.test_web_search import _response

V1_MODULE = (
    "duo_workflow_service.agent_platform.v1"
    ".components.one_off.nodes.tool_node_with_error_correction"
)


@pytest.fixture(name="mock_prompt_security")
def mock_prompt_security_fixture():
    """Fixture for mocking apply_security_scanning."""
    with patch(f"{V1_MODULE}.apply_security_scanning") as mock_security:
        mock_security.return_value = "Sanitized response"
        yield mock_security


@pytest.fixture(name="mock_logger")
def mock_logger_fixture():
    """Fixture for mocking structlog logger."""
    with patch(f"{V1_MODULE}.structlog") as mock_structlog:
        mock_logger = Mock()
        mock_structlog.stdlib.get_logger.return_value = mock_logger
        yield mock_logger


@pytest.fixture(name="mock_tool_monitoring")
def mock_tool_monitoring_fixture():
    """Fixture for mocking duo_workflow_metrics for tool operations."""

    with (
        patch(f"{V1_MODULE}.duo_workflow_metrics") as mock_metrics,
        patch(
            "duo_workflow_service.agent_platform.utils.tool_event_tracker.duo_workflow_metrics",
            mock_metrics,
        ),
    ):
        mock_context_manager = Mock()
        mock_context_manager.__enter__ = Mock(return_value=mock_context_manager)
        mock_context_manager.__exit__ = Mock(return_value=None)
        mock_metrics.time_tool_call.return_value = mock_context_manager
        yield mock_metrics


@pytest.fixture(name="ui_history_one_off")
def ui_history_one_off_fixture():
    """Fixture for UIHistory with OneOff-specific writer."""
    ui_history = Mock(spec=UIHistory)
    ui_history.log = Mock(spec=UILogWriterOneOffTools)
    ui_history.log.success = Mock()
    ui_history.log.error = Mock()
    ui_history.log._log_tool_call_input = Mock()
    ui_history.log.warning = Mock()
    ui_history.pop_state_updates = Mock(return_value={})
    return ui_history


@pytest.fixture(name="tool_calls_key")
def tool_calls_key_fixture():
    """Fixture for tool calls IOKey."""
    return IOKey(target="context", subkeys=["test_component", "tool_calls"])


@pytest.fixture(name="tool_responses_key")
def tool_responses_key_fixture():
    """Fixture for tool responses IOKey."""
    return IOKey(target="context", subkeys=["test_component", "tool_responses"])


@pytest.fixture(name="execution_result_key")
def execution_result_key_fixture(component_name):
    return IOKey(
        target="context",
        subkeys=[component_name, "execution_result"],
    )


@pytest.fixture(name="conversation_history_key")
def conversation_history_key_fixture(component_name):
    """Fixture for conversation history IOKey."""
    return IOKey(target=FlowStateKeys.CONVERSATION_HISTORY, subkeys=[component_name])


@pytest.fixture(name="tool_node_with_error_correction")
def tool_node_with_error_correction_fixture(  # pylint: disable=unused-argument  # fixture-on-fixture ordering deps
    component_name,
    mock_toolset,
    flow_id,
    flow_type,
    ui_history_one_off,
    mock_internal_event_client,
    tool_calls_key,
    tool_responses_key,
    execution_result_key,
    conversation_history_key,
    mock_tool_monitoring,
    mock_prompt_security,
    mock_logger,
):
    """Fixture for ToolNodeWithErrorCorrection instance."""
    tracker = ToolEventTracker(
        flow_id=flow_id,
        flow_type=flow_type,
        internal_event_client=mock_internal_event_client,
    )
    return ToolNodeWithErrorCorrection(
        name="test_tool_node",
        component_name=component_name,
        toolset=mock_toolset,
        ui_history=ui_history_one_off,
        max_correction_attempts=3,
        tool_calls_key=tool_calls_key,
        tool_responses_key=tool_responses_key,
        execution_result_key=execution_result_key,
        conversation_history_key=conversation_history_key,
        tracker=tracker,
    )


@pytest.fixture(name="flow_state_with_tool_calls_one_off")
def flow_state_with_tool_calls_one_off_fixture(
    component_name, mock_ai_message_with_tool_calls
):
    """Fixture for flow state with tool calls specific to OneOff."""
    return {
        "status": "execution",
        FlowStateKeys.CONVERSATION_HISTORY: {
            component_name: [mock_ai_message_with_tool_calls]
        },
        "ui_chat_log": [],
        "context": {},
    }


class TestToolNodeWithErrorCorrectionInitialization:
    """Test suite for ToolNodeWithErrorCorrection initialization."""

    def test_initialization_with_all_parameters(
        self, tool_node_with_error_correction, component_name, flow_id
    ):
        """Test initialization with all parameters."""
        assert tool_node_with_error_correction.name == "test_tool_node"
        assert tool_node_with_error_correction._component_name == component_name
        assert tool_node_with_error_correction._tracker._flow_id == flow_id
        assert tool_node_with_error_correction.max_correction_attempts == 3

    def test_initialization_with_defaults(
        self,
        component_name,
        mock_toolset,
        flow_id,
        flow_type,
        ui_history_one_off,
        mock_internal_event_client,
        conversation_history_key,
    ):
        tracker = ToolEventTracker(
            flow_id=flow_id,
            flow_type=flow_type,
            internal_event_client=mock_internal_event_client,
        )
        tool_node = ToolNodeWithErrorCorrection(
            name="test_tool_node",
            component_name=component_name,
            toolset=mock_toolset,
            ui_history=ui_history_one_off,
            conversation_history_key=conversation_history_key,
            tracker=tracker,
            # Omitting: max_correction_attempts, tool_calls_key, tool_responses_key, execution_result_key
        )

        assert tool_node.max_correction_attempts == 3
        assert tool_node.tool_calls_key is None
        assert tool_node.tool_responses_key is None
        assert tool_node.execution_result_key is None
        assert tool_node._conversation_history_key == conversation_history_key


class TestToolNodeWithErrorCorrectionRun:
    """Test suite for ToolNodeWithErrorCorrection run method."""

    @pytest.mark.asyncio
    async def test_run_success_single_tool_call(
        self,
        tool_node_with_error_correction,
        flow_state_with_tool_calls_one_off,
        component_name,
        mock_tool,
        mock_tool_call,
        mock_prompt_security,
        ui_history_one_off,
    ):
        """Test successful run with single tool call."""
        result = await tool_node_with_error_correction.run(
            flow_state_with_tool_calls_one_off
        )

        # Verify result structure
        assert FlowStateKeys.CONVERSATION_HISTORY in result
        assert component_name in result[FlowStateKeys.CONVERSATION_HISTORY]

        conversation_messages = result[FlowStateKeys.CONVERSATION_HISTORY][
            component_name
        ]
        # Replace mode: full history (1 existing AIMessage + 1 ToolMessage + 1 success HumanMessage)
        assert len(conversation_messages) == 3

        # Check ToolMessage (index 1, after existing AIMessage)
        tool_message = conversation_messages[1]
        assert isinstance(tool_message, ToolMessage)
        assert tool_message.tool_call_id == mock_tool_call["id"]
        assert tool_message.content == "Sanitized response"

        # Check success message (index 2)
        success_message = conversation_messages[2]
        assert isinstance(success_message, HumanMessage)
        assert SUCCESS_SENTINEL in success_message.content

        # Verify tool execution was called with a ToolCall-shaped dict so
        # tool_call_id threads through to the audit callback handler.
        mock_tool.ainvoke.assert_called_once_with(
            {
                "name": mock_tool_call["name"],
                "args": mock_tool_call["args"],
                "id": mock_tool_call["id"],
                "type": "tool_call",
            }
        )

        # Verify security sanitization was called
        mock_prompt_security.assert_called_once()

        # Verify ui_history methods were called
        ui_history_one_off.log._log_tool_call_input.assert_called_once()
        ui_history_one_off.log.success.assert_called_once()
        ui_history_one_off.pop_state_updates.assert_called_once()

        assert (
            ui_history_one_off.log.success.call_args.kwargs["message_id"]
            == mock_tool_call["id"]
        )

    @pytest.mark.asyncio
    async def test_run_runs_the_tool_as_the_current_tool_call(
        self,
        tool_node_with_error_correction,
        flow_state_with_tool_calls_one_off,
        mock_tool,
        mock_tool_call,
    ):
        current_calls = []

        async def record_current_call(_tool_call):
            current_calls.append(
                (current_tool_call_id.get(), current_tool_call_name.get())
            )
            return "Tool execution result"

        mock_tool.ainvoke = AsyncMock(side_effect=record_current_call)

        await tool_node_with_error_correction.run(flow_state_with_tool_calls_one_off)

        assert current_calls == [(mock_tool_call["id"], mock_tool.name)]

    @pytest.mark.asyncio
    async def test_run_unwraps_tool_message_result(
        self,
        tool_node_with_error_correction,
        flow_state_with_tool_calls_one_off,
        mock_tool,
        mock_tool_call,
        mock_prompt_security,
    ):
        mock_tool.ainvoke.return_value = ToolMessage(
            content="raw tool output", tool_call_id=mock_tool_call["id"]
        )

        await tool_node_with_error_correction.run(flow_state_with_tool_calls_one_off)

        assert mock_prompt_security.call_args.kwargs["response"] == "raw tool output"

    @pytest.mark.asyncio
    async def test_run_with_io_keys_storage(
        self,
        tool_node_with_error_correction,
        flow_state_with_tool_calls_one_off,
    ):
        """Test run method stores tool calls and responses using IOKeys."""
        result = await tool_node_with_error_correction.run(
            flow_state_with_tool_calls_one_off
        )

        # Verify tool calls are stored using IOKey
        assert "context" in result
        assert "test_component" in result["context"]
        assert "tool_calls" in result["context"]["test_component"]

        # Verify tool responses are stored using IOKey
        assert "tool_responses" in result["context"]["test_component"]

    @pytest.mark.asyncio
    async def test_run_tool_not_found(
        self,
        tool_node_with_error_correction,
        flow_state_with_tool_calls_one_off,
        component_name,
        mock_toolset,
        mock_tool_call,
        mock_prompt_security,
    ):
        """Test run when tool is not found in toolset."""
        # Configure toolset to not contain the tool
        mock_toolset.__contains__ = Mock(return_value=False)

        result = await tool_node_with_error_correction.run(
            flow_state_with_tool_calls_one_off
        )

        # Verify error handling
        conversation_messages = result[FlowStateKeys.CONVERSATION_HISTORY][
            component_name
        ]
        # Replace mode: full history (1 existing AIMessage + 1 ToolMessage)
        tool_message = conversation_messages[1]
        assert isinstance(tool_message, ToolMessage)

        security_args = mock_prompt_security.call_args
        assert (
            f"Tool {mock_tool_call['name']} not found" in security_args[1]["response"]
        )

    @pytest.mark.asyncio
    async def test_run_denied_tool_halts_before_sibling_calls_execute(
        self,
        tool_node_with_error_correction,
        component_name,
        mock_toolset,
        mock_tool,
        mock_internal_event_client,
    ):
        """A denied call in a batch halts the flow before any sibling call runs."""
        mock_toolset.__contains__ = Mock(side_effect=lambda name: name == "test_tool")
        mock_toolset.denied_tools = {"denied_tool"}
        message = AIMessage(
            content="",
            tool_calls=[
                {"name": "test_tool", "args": {}, "id": "call_1"},
                {"name": "denied_tool", "args": {}, "id": "call_2"},
            ],
        )
        state = {
            "status": "execution",
            FlowStateKeys.CONVERSATION_HISTORY: {component_name: [message]},
            "ui_chat_log": [],
            "context": {},
        }

        with pytest.raises(ToolBlockedByAdministratorError) as exc_info:
            await tool_node_with_error_correction.run(state)

        assert exc_info.value.tool_names == ["denied_tool"]
        mock_tool.ainvoke.assert_not_called()
        mock_internal_event_client.track_event.assert_called_once()
        assert (
            mock_internal_event_client.track_event.call_args[1]["event_name"]
            == EventEnum.WORKFLOW_TOOL_BLOCKED.value
        )

    @pytest.mark.asyncio
    async def test_run_halts_when_deny_emptied_the_toolset(
        self,
        tool_node_with_error_correction,
        component_name,
        mock_toolset,
        mock_internal_event_client,
    ):
        mock_toolset.__len__ = Mock(return_value=0)
        mock_toolset.denied_tools = {"post_duo_code_review"}
        state = {
            "status": "execution",
            FlowStateKeys.CONVERSATION_HISTORY: {component_name: []},
            "ui_chat_log": [],
            "context": {},
        }

        with pytest.raises(ToolBlockedByAdministratorError) as exc_info:
            await tool_node_with_error_correction.run(state)

        assert exc_info.value.tool_names == ["post_duo_code_review"]
        mock_internal_event_client.track_event.assert_called_once()
        assert (
            mock_internal_event_client.track_event.call_args[1]["event_name"]
            == EventEnum.WORKFLOW_TOOL_BLOCKED.value
        )

    @pytest.mark.asyncio
    async def test_run_with_tool_execution_error(
        self,
        tool_node_with_error_correction,
        flow_state_with_tool_calls_one_off,
        mock_tool,
        mock_tool_call,
        ui_history_one_off,
        mock_prompt_security,
        mock_internal_event_client,
    ):
        """Test run with tool execution error."""
        # Configure tool to raise exception
        mock_tool.ainvoke = AsyncMock(side_effect=Exception("Tool execution failed"))

        await tool_node_with_error_correction.run(flow_state_with_tool_calls_one_off)

        # Check what was passed to apply_security_scanning (the actual error message)
        security_args = mock_prompt_security.call_args
        assert (
            "Tool runtime exception due to Tool execution failed"
            in security_args[1]["response"]
        )

        # Verify internal event tracking
        mock_internal_event_client.track_event.assert_called()
        call_args = mock_internal_event_client.track_event.call_args
        assert call_args[1]["event_name"] == EventEnum.WORKFLOW_TOOL_FAILURE.value

        # Verify error UI logging
        ui_history_one_off.log.error.assert_called_once()

        assert (
            ui_history_one_off.log.error.call_args.kwargs["message_id"]
            == mock_tool_call["id"]
        )

    @pytest.mark.asyncio
    async def test_run_with_type_error(
        self,
        tool_node_with_error_correction,
        flow_state_with_tool_calls_one_off,
        mock_tool,
        mock_internal_event_client,
    ):
        """Test run handles TypeError during tool execution."""
        # Configure tool to raise TypeError
        type_error = TypeError("Invalid argument type")
        mock_tool.ainvoke = AsyncMock(side_effect=type_error)
        mock_tool.args_schema = Mock()
        mock_tool.args_schema.model_json_schema.return_value = {
            "type": "object",
            "properties": {},
        }

        await tool_node_with_error_correction.run(flow_state_with_tool_calls_one_off)

        # Verify error handling and internal event tracking
        mock_internal_event_client.track_event.assert_called()
        call_args = mock_internal_event_client.track_event.call_args
        assert call_args[1]["event_name"] == EventEnum.WORKFLOW_TOOL_FAILURE.value

    @pytest.mark.asyncio
    async def test_run_with_validation_error(
        self,
        tool_node_with_error_correction,
        flow_state_with_tool_calls_one_off,
        component_name,
        mock_tool,
        mock_internal_event_client,
    ):
        """Test run handles ValidationError during tool execution."""
        # Configure tool to raise ValidationError
        validation_error = ValidationError.from_exception_data(
            "ValidationError",
            [{"type": "missing", "loc": ["field"], "msg": "Field required"}],
        )
        mock_tool.ainvoke = AsyncMock(side_effect=validation_error)

        result = await tool_node_with_error_correction.run(
            flow_state_with_tool_calls_one_off
        )

        # Verify error handling
        conversation_messages = result[FlowStateKeys.CONVERSATION_HISTORY][
            component_name
        ]
        # Replace mode: full history (1 existing AIMessage + 1 ToolMessage)
        tool_message = conversation_messages[1]
        assert isinstance(tool_message, ToolMessage)

        # Verify internal event tracking
        mock_internal_event_client.track_event.assert_called()

    @pytest.mark.asyncio
    async def test_run_with_tool_exception(
        self,
        tool_node_with_error_correction,
        flow_state_with_tool_calls_one_off,
        component_name,
        mock_tool,
        mock_internal_event_client,
        mock_prompt_security,
    ):
        """Test run handles ToolException during tool execution."""
        from langchain_core.tools import ToolException

        # Configure tool to raise ToolException
        tool_error = ToolException("Tool validation failed")
        mock_tool.ainvoke = AsyncMock(side_effect=tool_error)

        # Configure security to return the actual error message
        mock_prompt_security.return_value = (
            "Tool exception occurred due to Tool validation failed"
        )

        result = await tool_node_with_error_correction.run(
            flow_state_with_tool_calls_one_off
        )

        # Verify error handling and internal event tracking
        mock_internal_event_client.track_event.assert_called()
        call_args = mock_internal_event_client.track_event.call_args
        assert call_args[1]["event_name"] == EventEnum.WORKFLOW_TOOL_FAILURE.value

        # Verify the error message format
        conversation_messages = result[FlowStateKeys.CONVERSATION_HISTORY][
            component_name
        ]
        # Replace mode: full history (1 existing AIMessage + 1 ToolMessage)
        tool_message = conversation_messages[1]
        assert isinstance(tool_message, ToolMessage)
        # Should contain our specific ToolException format
        assert "tool exception occurred" in tool_message.content.lower()

    @pytest.mark.asyncio
    async def test_run_with_empty_toolset(
        self,
        tool_node_with_error_correction,
        base_flow_state,
        component_name,
        mock_toolset,
    ):
        """Test run when toolset is empty."""
        mock_toolset.__len__ = Mock(return_value=0)

        state = base_flow_state.copy()
        state[FlowStateKeys.CONVERSATION_HISTORY] = {component_name: []}

        result = await tool_node_with_error_correction.run(state)

        # Verify error message in conversation history
        conversation_messages = result[FlowStateKeys.CONVERSATION_HISTORY][
            component_name
        ]
        assert len(conversation_messages) == 1
        assert isinstance(conversation_messages[0], HumanMessage)
        assert "The agent has no tools configured" in conversation_messages[0].content

        # Verify execution result is set to "failed"
        assert result["context"][component_name]["execution_result"] == "failed"

    @pytest.mark.asyncio
    async def test_run_no_tool_calls(
        self,
        tool_node_with_error_correction,
        base_flow_state,
        component_name,
        mock_ai_message_no_tool_calls,
    ):
        """Test run with message that has no tool calls."""
        state = base_flow_state.copy()
        state[FlowStateKeys.CONVERSATION_HISTORY] = {
            component_name: [mock_ai_message_no_tool_calls]
        }

        result = await tool_node_with_error_correction.run(state)

        # Verify error feedback message in conversation history
        conversation_messages = result[FlowStateKeys.CONVERSATION_HISTORY][
            component_name
        ]
        # Replace mode: full history (1 existing AIMessage + 1 HumanMessage feedback)
        assert len(conversation_messages) == 2
        assert isinstance(conversation_messages[1], HumanMessage)
        assert NO_TOOL_CALLS_FEEDBACK_PREFIX in conversation_messages[1].content
        # Verify the message contains the routing sentinel so _tools_router can handle it
        assert ATTEMPTS_REMAINING_SENTINEL in conversation_messages[1].content

    @pytest.mark.asyncio
    @pytest.mark.usefixtures(
        "mock_tool_monitoring", "mock_prompt_security", "mock_logger"
    )
    @pytest.mark.parametrize("searched", [False, True], ids=["plain", "searched"])
    async def test_run_no_tool_calls_reasoning_log_included_in_result(
        self,
        searched,
        component_name,
        mock_toolset,
        flow_id,
        flow_type,
        mock_internal_event_client,
        tool_calls_key,
        tool_responses_key,
        execution_result_key,
        conversation_history_key,
        base_flow_state,
    ):
        """Test that ON_AGENT_REASONING log is included in the result when no tool calls.

        A reply that searched the web is stored with ``to_history`` notes; the log shows only the model's text.
        """
        ui_history = UIHistory(
            events=[UILogEventsOneOff.ON_AGENT_REASONING],
            writer_class=one_off_ui_log_writer_class(component_name=component_name),
        )
        tracker = ToolEventTracker(
            flow_id=flow_id,
            flow_type=flow_type,
            internal_event_client=mock_internal_event_client,
        )
        node = ToolNodeWithErrorCorrection(
            name="test_tool_node",
            component_name=component_name,
            toolset=mock_toolset,
            ui_history=ui_history,
            max_correction_attempts=3,
            tool_calls_key=tool_calls_key,
            tool_responses_key=tool_responses_key,
            execution_result_key=execution_result_key,
            conversation_history_key=conversation_history_key,
            tracker=tracker,
        )

        text = "I cannot determine the exact file path."
        ai_message = AIMessage(
            content=text, id="lc_run--019f65e8-b75a-7141-ae41-de3b46fae734"
        )
        if searched:
            ai_message = to_history(
                AIMessage(
                    content=[
                        {
                            "type": "server_tool_use",
                            "id": "srvtu_1",
                            "name": "web_search",
                            "input": {"query": "file path"},
                        },
                        {
                            "type": "web_search_tool_result",
                            "tool_use_id": "srvtu_1",
                            "content": [
                                {
                                    "type": "web_search_result",
                                    "url": "https://docs.example.com/x",
                                    "title": "Docs",
                                }
                            ],
                        },
                        {"type": "text", "text": text},
                    ],
                    id=ai_message.id,
                )
            )
            assert "web_results_note" in ai_message.text
        state = base_flow_state.copy()
        state[FlowStateKeys.CONVERSATION_HISTORY] = {component_name: [ai_message]}

        result = await node.run(state)

        logs = result.get(FlowStateKeys.UI_CHAT_LOG, [])
        assert len(logs) == 1
        assert logs[0]["content"] == text
        assert logs[0]["message_sub_type"] == "reasoning"
        # The reasoning entry must reuse the originating AIMessage's id so it
        # is consistent with the id used by the streaming path, avoiding a
        # duplicate entry on the client.
        assert logs[0]["message_id"] == "lc_run--019f65e8-b75a-7141-ae41-de3b46fae734"

    @pytest.mark.asyncio
    async def test_run_empty_conversation_history(
        self,
        tool_node_with_error_correction,
        base_flow_state,
        component_name,
    ):
        """Test run with empty conversation history."""
        state = base_flow_state.copy()
        state[FlowStateKeys.CONVERSATION_HISTORY] = {component_name: []}

        result = await tool_node_with_error_correction.run(state)

        # Should handle gracefully with error feedback message
        conversation_messages = result[FlowStateKeys.CONVERSATION_HISTORY][
            component_name
        ]
        assert len(conversation_messages) == 1
        assert isinstance(conversation_messages[0], HumanMessage)
        assert NO_TOOL_CALLS_FEEDBACK_PREFIX in conversation_messages[0].content

    @pytest.mark.asyncio
    async def test_run_no_tool_calls_max_attempts_exceeded(
        self,
        tool_node_with_error_correction,
        base_flow_state,
        component_name,
        mock_ai_message_no_tool_calls,
    ):
        """Test run with no tool calls when max retry attempts are exhausted."""
        state = base_flow_state.copy()
        state[FlowStateKeys.CONVERSATION_HISTORY] = {
            component_name: [mock_ai_message_no_tool_calls]
        }
        # Set context to indicate we're at max attempts (attempt 3 out of 3)
        state["context"] = {component_name: {"correction_attempts": 2}}

        result = await tool_node_with_error_correction.run(state)

        # Verify error feedback message in conversation history
        conversation_messages = result[FlowStateKeys.CONVERSATION_HISTORY][
            component_name
        ]
        # Replace mode: full history (1 existing AIMessage + 1 HumanMessage feedback)
        assert len(conversation_messages) == 2
        assert isinstance(conversation_messages[1], HumanMessage)
        assert (
            "Your last response failed to generate the requested tool calls"
            in conversation_messages[1].content
        )

        # Verify execution result is set to "failed" when max attempts exceeded
        assert result["context"][component_name]["execution_result"] == "failed"
        # Verify context is properly merged in result
        assert "context" in result
        assert component_name in result["context"]


class TestToolNodeWithErrorCorrectionErrorHandling:
    """Test suite for error handling and correction logic."""

    def test_extract_errors_from_responses(self, tool_node_with_error_correction):
        """Test _extract_errors_from_responses method."""
        # Create tool messages with various content matching our specific error formats
        tool_exception_message = ToolMessage(
            content="Tool exception occurred due to invalid input",
            tool_call_id="1",
            status=ToolExecutionStatus.ERROR,
        )
        type_error_message = ToolMessage(
            content="Tool test_tool execution failed due to wrong arguments",
            tool_call_id="2",
            status=ToolExecutionStatus.ERROR,
        )
        validation_error_message = ToolMessage(
            content="Tool test_tool raised validation error: Field required",
            tool_call_id="3",
            status=ToolExecutionStatus.ERROR,
        )
        runtime_error_message = ToolMessage(
            content="Tool runtime exception due to connection timeout",
            tool_call_id="4",
            status=ToolExecutionStatus.ERROR,
        )
        not_found_message = ToolMessage(
            content="Tool xyz not found",
            tool_call_id="5",
            status=ToolExecutionStatus.ERROR,
        )
        success_message = ToolMessage(
            content="Operation completed successfully",
            tool_call_id="6",
            status=ToolExecutionStatus.SUCCESS,
        )

        tool_responses = [
            tool_exception_message,
            type_error_message,
            validation_error_message,
            runtime_error_message,
            not_found_message,
            success_message,
        ]

        errors = tool_node_with_error_correction._extract_errors_from_responses(
            tool_responses
        )

        assert len(errors) == 5  # All error messages should be detected
        assert "Tool exception occurred due to invalid input" in errors
        assert "Tool test_tool execution failed due to wrong arguments" in errors
        assert "Tool test_tool raised validation error: Field required" in errors
        assert "Tool runtime exception due to connection timeout" in errors
        assert "Tool xyz not found" in errors
        assert "Operation completed successfully" not in errors

    def test_create_error_feedback(self, tool_node_with_error_correction):
        """Test _create_error_feedback method."""
        errors = ["Error: Invalid argument", "Tool not found"]
        tool_calls = [
            {"name": "tool1", "args": {"param": "value"}, "id": "1"},
            {"name": "tool2", "args": {"param2": "value2"}, "id": "2"},
        ]

        feedback = tool_node_with_error_correction._create_error_feedback(
            errors, tool_calls, 1, {}
        )

        assert isinstance(feedback, HumanMessage)
        assert "Attempt 1/3" in feedback.content
        assert f"2 {ATTEMPTS_REMAINING_SENTINEL}" in feedback.content
        assert "tool1" in feedback.content
        assert "tool2" in feedback.content
        assert "Error: Invalid argument" in feedback.content
        assert "Tool not found" in feedback.content

    def test_create_error_feedback_final_attempt(self, tool_node_with_error_correction):
        """Test _create_error_feedback method on final attempt."""
        errors = ["Final error"]
        tool_calls = [{"name": "tool1", "args": {}, "id": "1"}]

        feedback = tool_node_with_error_correction._create_error_feedback(
            errors, tool_calls, 3, {}
        )

        assert isinstance(feedback, HumanMessage)
        assert "Attempt 3/3" in feedback.content
        assert MAX_ATTEMPTS_SENTINEL in feedback.content


class TestToolNodeWithErrorCorrectionContextTracking:
    """Test suite for correction_attempts context tracking."""

    @pytest.mark.asyncio
    async def test_run_error_updates_context_with_correction_attempts(
        self,
        tool_node_with_error_correction,
        flow_state_with_tool_calls_one_off,
        component_name,
        mock_tool,
        mock_prompt_security,
    ):
        """Test run updates context with correction_attempts on error."""
        # Configure tool to raise exception
        mock_tool.ainvoke = AsyncMock(side_effect=Exception("Tool execution failed"))
        # Mock security to return error message so it's detected as failed
        mock_prompt_security.return_value = (
            "Tool runtime exception due to Tool execution failed"
        )

        result = await tool_node_with_error_correction.run(
            flow_state_with_tool_calls_one_off
        )

        # Verify context was updated with correction_attempts
        assert "context" in result
        assert component_name in result["context"]
        assert "correction_attempts" in result["context"][component_name]
        assert result["context"][component_name]["correction_attempts"] == 1

    @pytest.mark.asyncio
    async def test_run_error_increments_correction_attempts(
        self,
        tool_node_with_error_correction,
        component_name,
        mock_tool,
        mock_prompt_security,
    ):
        """Test run increments correction_attempts from existing context."""
        # Create state with existing correction_attempts
        state = {
            "status": "execution",
            "conversation_history": {
                component_name: [
                    Mock(
                        tool_calls=[
                            {
                                "name": "test_tool",
                                "args": {"param": "value"},
                                "id": "1",
                            }
                        ]
                    )
                ]
            },
            "ui_chat_log": [],
            "context": {
                component_name: {"correction_attempts": 1, "other_data": "value"}
            },
        }

        # Configure tool to raise exception
        mock_tool.ainvoke = AsyncMock(side_effect=Exception("Tool execution failed"))
        # Mock security to return error message so it's detected as failed
        mock_prompt_security.return_value = (
            "Tool runtime exception due to Tool execution failed"
        )

        result = await tool_node_with_error_correction.run(state)

        # Verify correction_attempts was incremented
        assert result["context"][component_name]["correction_attempts"] == 2
        # Verify other context data is preserved when context_dict is merged
        assert result["context"][component_name]["other_data"] == "value"

    @pytest.mark.asyncio
    async def test_run_error_feedback_includes_attempt_count(
        self,
        tool_node_with_error_correction,
        flow_state_with_tool_calls_one_off,
        component_name,
        mock_tool,
        mock_prompt_security,
    ):
        """Test error feedback message includes correct attempt count."""
        # Configure tool to raise exception
        mock_tool.ainvoke = AsyncMock(side_effect=Exception("Tool execution failed"))
        # Mock security to return error message so it's detected as failed
        mock_prompt_security.return_value = (
            "Tool runtime exception due to Tool execution failed"
        )

        result = await tool_node_with_error_correction.run(
            flow_state_with_tool_calls_one_off
        )

        # Verify error feedback message includes attempt count
        conversation_messages = result[FlowStateKeys.CONVERSATION_HISTORY][
            component_name
        ]
        # Find the error feedback message (should be the last one)
        error_feedback = conversation_messages[-1]
        assert isinstance(error_feedback, HumanMessage)
        assert "Attempt 1/3" in error_feedback.content
        assert f"2 {ATTEMPTS_REMAINING_SENTINEL}" in error_feedback.content

    @pytest.mark.asyncio
    async def test_run_max_attempts_reached_sets_failed_status(
        self,
        component_name,
        mock_toolset,
        flow_id,
        flow_type,
        ui_history_one_off,
        mock_internal_event_client,
        mock_prompt_security,
        tool_calls_key,
        tool_responses_key,
        conversation_history_key,
    ):
        """Test run sets execution status to failed when max attempts reached."""
        execution_result_key = IOKey(
            target="context", subkeys=[component_name, "execution_result"]
        )
        tracker = ToolEventTracker(
            flow_id=flow_id,
            flow_type=flow_type,
            internal_event_client=mock_internal_event_client,
        )
        tool_node = ToolNodeWithErrorCorrection(
            name="test_tool_node",
            component_name=component_name,
            toolset=mock_toolset,
            ui_history=ui_history_one_off,
            max_correction_attempts=3,
            tool_calls_key=tool_calls_key,
            tool_responses_key=tool_responses_key,
            execution_result_key=execution_result_key,
            conversation_history_key=conversation_history_key,
            tracker=tracker,
        )

        # Create state with correction_attempts at max-1
        state = {
            "status": "execution",
            "conversation_history": {
                component_name: [
                    Mock(
                        tool_calls=[
                            {
                                "name": "test_tool",
                                "args": {"param": "value"},
                                "id": "1",
                            }
                        ]
                    )
                ]
            },
            "ui_chat_log": [],
            "context": {component_name: {"correction_attempts": 2}},
        }

        # Configure tool to raise exception
        mock_toolset["test_tool"].ainvoke = AsyncMock(
            side_effect=Exception("Tool execution failed")
        )
        # Mock security to return error message so it's detected as failed
        mock_prompt_security.return_value = (
            "Tool runtime exception due to Tool execution failed"
        )

        result = await tool_node.run(state)

        # Verify execution_result is set to "failed"
        assert result["context"][component_name]["execution_result"] == "failed"
        # Verify correction_attempts was incremented to max
        assert result["context"][component_name]["correction_attempts"] == 3

    @pytest.mark.asyncio
    @pytest.mark.usefixtures("mock_tool", "mock_prompt_security")
    async def test_run_success_does_not_update_correction_attempts(
        self,
        tool_node_with_error_correction,
        flow_state_with_tool_calls_one_off,
        component_name,
    ):
        """Test successful run does not update correction_attempts in context."""
        result = await tool_node_with_error_correction.run(
            flow_state_with_tool_calls_one_off
        )

        # Verify context is not updated with correction_attempts on success
        # (it should only be updated on errors)
        if "context" in result and component_name in result["context"]:
            assert "correction_attempts" not in result["context"][component_name]


class TestToolNodeWithErrorCorrectionSecurity:
    """Test suite for security functionality."""

    @pytest.mark.asyncio
    async def test_run_security_exception_handling(
        self,
        tool_node_with_error_correction,
        flow_state_with_tool_calls_one_off,
        component_name,
        mock_logger,
    ):
        """Test run handles SecurityException during response sanitization."""
        # Configure apply_security_scanning to raise SecurityException
        security_error = SecurityException("Security validation failed")

        with patch(f"{V1_MODULE}.apply_security_scanning") as mock_security:
            mock_security.side_effect = security_error

            # Exception is caught internally, error message is returned
            result = await tool_node_with_error_correction.run(
                flow_state_with_tool_calls_one_off
            )

            # Verify error was logged
            mock_logger.error.assert_called_once()
            assert (
                "Security validation failed for tool test_tool"
                in mock_logger.error.call_args[0][0]
            )

            # Verify error message is in the response
            tool_messages = result[FlowStateKeys.CONVERSATION_HISTORY][component_name]
            # Replace mode: full history (1 existing AIMessage + 1 ToolMessage)
            assert (
                "Security scan detected potentially malicious content"
                in tool_messages[1].content
            )

    def test_sanitize_response_success(self, tool_node_with_error_correction):
        """Test _sanitize_response method with successful sanitization."""
        with patch(f"{V1_MODULE}.apply_security_scanning") as mock_security:
            mock_security.return_value = "Sanitized safe response"

            result = tool_node_with_error_correction._sanitize_response(
                response="Original response", tool_name="test_tool"
            )

            # Verify sanitization was called
            mock_security.assert_called_once()
            call_kwargs = mock_security.call_args[1]
            assert call_kwargs["response"] == "Original response"
            assert call_kwargs["tool_name"] == "test_tool"

            assert result == "Sanitized safe response"


class TestToolNodeWithErrorCorrectionMonitoring:
    """Test suite for monitoring and metrics functionality."""

    @pytest.mark.asyncio
    async def test_run_monitoring_success(
        self,
        tool_node_with_error_correction,
        flow_state_with_tool_calls_one_off,
        mock_tool,
        mock_tool_monitoring,
    ):
        """Test run method monitoring for successful tool execution."""
        await tool_node_with_error_correction.run(flow_state_with_tool_calls_one_off)

        # Verify monitoring was called
        mock_tool_monitoring.time_tool_call.assert_called_once_with(
            tool_name=mock_tool.name,
            flow_type=tool_node_with_error_correction._tracker.flow_type.value,
        )

    def test_a_tool_failure_is_counted_with_the_flows_type(
        self, tool_node_with_error_correction, mock_tool_monitoring
    ):
        """The node's tracker counts a failure through its public path, labelled with the flow's type."""
        tool_node_with_error_correction._tracker.track_internal_event(
            EventEnum.WORKFLOW_TOOL_FAILURE,
            tool_name="test_tool",
            extra={"error_type": "TypeError"},
        )

        mock_tool_monitoring.count_agent_platform_tool_failure.assert_called_once_with(
            flow_type=tool_node_with_error_correction._tracker.flow_type.value,
            tool_name="test_tool",
            failure_reason="TypeError",
        )


class TestToolNodeWithErrorCorrectionMergeRequestCreated:
    """Merge requests created through the one-off tool path are reported."""

    @pytest.mark.asyncio
    async def test_create_merge_request_is_reported(
        self,
        tool_node_with_error_correction,
        flow_state_with_tool_calls_one_off,
        mock_tool,
        mock_internal_event_client,
        flow_id,
    ):
        """A successful create_merge_request reports the MR identifiers and session."""
        mock_tool.name = "create_merge_request"
        mock_tool.ainvoke = AsyncMock(
            return_value=json.dumps({"created_merge_request": {"id": 4242, "iid": 7}})
        )

        await tool_node_with_error_correction.run(flow_state_with_tool_calls_one_off)

        events = {
            call.kwargs["event_name"]: call.kwargs["additional_properties"]
            for call in mock_internal_event_client.track_event.call_args_list
        }
        assert EventEnum.WORKFLOW_MERGE_REQUEST_CREATED.value in events

        reported = events[EventEnum.WORKFLOW_MERGE_REQUEST_CREATED.value]
        assert reported.property == "4242"
        assert reported.value == flow_id
        assert reported.extra["merge_request_iid"] == 7


class TestToolNodeWithErrorCorrectionToolOptions:
    @pytest.mark.asyncio
    @pytest.mark.usefixtures(
        "mock_tool_monitoring", "mock_prompt_security", "mock_logger"
    )
    async def test_flow_tool_options_reach_the_tool_instead_of_the_model_args(
        self,
        component_name,
        mock_tool,
        flow_id,
        flow_type,
        ui_history_one_off,
        mock_internal_event_client,
        tool_calls_key,
        tool_responses_key,
        execution_result_key,
        conversation_history_key,
    ):
        mock_tool.name = "test_tool"
        mock_tool.get_input_schema.return_value = create_model(
            "ToolInput", project_id=(str, ...), ref=(str, "main")
        )
        toolset = Toolset(
            pre_approved={"test_tool"},
            all_tools={"test_tool": mock_tool},
            tool_options={"test_tool": {"project_id": WORKFLOW_PROJECT_ID_OPTION}},
            project={"id": 6},
        )
        node = ToolNodeWithErrorCorrection(
            name="test_tool_node",
            component_name=component_name,
            toolset=toolset,
            ui_history=ui_history_one_off,
            max_correction_attempts=3,
            tool_calls_key=tool_calls_key,
            tool_responses_key=tool_responses_key,
            execution_result_key=execution_result_key,
            conversation_history_key=conversation_history_key,
            tracker=ToolEventTracker(
                flow_id=flow_id,
                flow_type=flow_type,
                internal_event_client=mock_internal_event_client,
            ),
        )
        tool_call = {"name": "test_tool", "args": {"project_id": "999"}, "id": "c1"}
        state = {
            "status": "execution",
            FlowStateKeys.CONVERSATION_HISTORY: {
                component_name: [AIMessage(content="", tool_calls=[tool_call])]
            },
            "ui_chat_log": [],
            "context": {},
        }

        await node.run(state)

        mock_tool.ainvoke.assert_called_once_with(
            {**tool_call, "args": {"project_id": "6"}, "type": "tool_call"}
        )


class TestToolNodeWithErrorCorrectionWebSearchLimit:
    @pytest.fixture(name="web_search")
    def web_search_fixture(self):
        tool = MagicMock(AgentCoreWebSearch)
        tool.name = "web_search"
        tool.ainvoke = AsyncMock(return_value="results")
        return tool

    @pytest.fixture(name="other_tool")
    def other_tool_fixture(self):
        tool = Mock(spec=BaseTool)
        tool.name = "a"
        tool.ainvoke = AsyncMock(return_value="tool a")
        return tool

    @pytest.fixture(name="mock_toolset")
    def mock_toolset_fixture(self, web_search, other_tool):
        return Toolset(
            pre_approved=set(),
            all_tools={"web_search": web_search, "a": other_tool},
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("earlier", "current", "expected_skipped"),
        [
            ([], ["web_search"] * 6 + ["a"], [5]),
            (
                [*_response("r1", *["web_search"] * 5), HumanMessage("Try again")],
                ["web_search", "a"],
                [],
            ),
        ],
        ids=["over_limit_other_tool_still_runs", "limit_resets_after_feedback"],
    )
    async def test_searches_past_the_request_limit_are_skipped(
        self,
        tool_node_with_error_correction,
        component_name,
        ui_history_one_off,
        web_search,
        other_tool,
        earlier,
        current,
        expected_skipped,
    ):
        response = _response("now", *current)[0]
        state = {
            "status": "execution",
            FlowStateKeys.CONVERSATION_HISTORY: {component_name: [*earlier, response]},
            "ui_chat_log": [],
            "context": {},
        }

        result = await tool_node_with_error_correction.run(state)

        tool_messages = result[FlowStateKeys.CONVERSATION_HISTORY][component_name][
            len(earlier) + 1 : -1
        ]
        assert [
            index
            for index, message in enumerate(tool_messages)
            if message.content == SEARCH_LIMIT_REACHED_NOTICE
        ] == expected_skipped
        assert (
            SUCCESS_SENTINEL
            in result[FlowStateKeys.CONVERSATION_HISTORY][component_name][-1].content
        )
        assert web_search.ainvoke.await_count == current.count("web_search") - len(
            expected_skipped
        )
        assert other_tool.ainvoke.await_count == current.count("a")
        skip_cards = [
            call
            for call in ui_history_one_off.log.error.call_args_list
            if call.kwargs.get("message") == SEARCH_LIMIT_REACHED_CARD_TEXT
        ]
        assert [call.kwargs["message_id"] for call in skip_cards] == [
            response.tool_calls[index]["id"] for index in expected_skipped
        ]
