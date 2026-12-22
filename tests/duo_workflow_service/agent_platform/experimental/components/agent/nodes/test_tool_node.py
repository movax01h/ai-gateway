# pylint: disable=inconsistent-return-statements,no-else-return
import asyncio
from unittest.mock import ANY, AsyncMock, Mock, patch

import pytest
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import BaseTool, StructuredTool, ToolException
from pydantic import ValidationError

from duo_workflow_service.agent_platform.experimental.components.agent.nodes.tool_node import (
    ToolNode,
)
from duo_workflow_service.agent_platform.experimental.components.agent.ui_log import (
    UILogEventsAgent,
)
from duo_workflow_service.agent_platform.experimental.state import FlowStateKeys
from duo_workflow_service.agent_platform.experimental.state.base import RuntimeIOKey
from duo_workflow_service.agent_platform.utils.tool_event_tracker import (
    ToolEventTracker,
)
from duo_workflow_service.security.prompt_security import SecurityException
from lib.context.tool_call_recorder import (
    ToolCallRecorder,
    tool_call_recorder,
)
from lib.internal_events.event_enum import EventEnum
from tests.duo_workflow_service.agent_platform.experimental.components.agent.conftest import (
    assert_security_called_with,
)


@pytest.fixture(name="mock_prompt_security")
def mock_prompt_security_fixture():
    """Fixture for mocking apply_security_scanning."""
    with patch(
        "duo_workflow_service.agent_platform.v1.components.agent.nodes.tool_node.apply_security_scanning"
    ) as mock_security:
        mock_security.return_value = "Sanitized response"
        yield mock_security


@pytest.fixture(name="mock_logger")
def mock_logger_fixture():
    """Fixture for mocking structlog logger."""
    with patch(
        "duo_workflow_service.agent_platform.v1.components.agent.nodes.tool_node.structlog"
    ) as mock_structlog:
        mock_logger = Mock()
        mock_structlog.stdlib.get_logger.return_value = mock_logger
        yield mock_logger


@pytest.fixture(name="mock_tool_monitoring")
def mock_tool_monitoring_fixture():
    """Fixture for mocking duo_workflow_metrics for tool operations."""
    with (
        patch(
            "duo_workflow_service.agent_platform.v1.components.agent.nodes.tool_node.duo_workflow_metrics"
        ) as mock_metrics,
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


@pytest.fixture(name="tool_node")
def tool_node_fixture(  # pylint: disable=unused-argument  # fixture-on-fixture ordering deps
    conversation_history_key,
    mock_toolset,
    flow_id,
    flow_type,
    ui_history,
    mock_internal_event_client,
    mock_tool_monitoring,
    mock_prompt_security,
    mock_logger,
):
    """Fixture for ToolNode instance."""
    tracker = ToolEventTracker(
        flow_id=flow_id,
        flow_type=flow_type,
        internal_event_client=mock_internal_event_client,
    )
    return ToolNode(
        name="test_tool_node",
        conversation_history_key=RuntimeIOKey(
            alias="conversation_history", factory=lambda _: conversation_history_key
        ),
        toolset=mock_toolset,
        ui_history=ui_history,
        tracker=tracker,
    )


class TestToolNode:
    """Test suite for ToolNode class focusing on the run method."""

    @pytest.mark.asyncio
    @pytest.mark.usefixtures("mock_tool_monitoring")
    async def test_run_success_single_tool_call(
        self,
        tool_node,
        flow_state_with_tool_calls,
        component_name,
        mock_tool,
        mock_tool_call,
        mock_prompt_security,
        ui_history,
    ):
        """Test successful run with single tool call."""
        # Get existing history
        existing_history = flow_state_with_tool_calls[
            FlowStateKeys.CONVERSATION_HISTORY
        ][component_name]

        result = await tool_node.run(flow_state_with_tool_calls)

        # Verify result structure
        assert FlowStateKeys.CONVERSATION_HISTORY in result
        assert component_name in result[FlowStateKeys.CONVERSATION_HISTORY]

        # Verify component appends tool response to existing conversation history
        result_messages = result[FlowStateKeys.CONVERSATION_HISTORY][component_name]
        assert len(result_messages) == len(existing_history) + 1, (
            "Expected existing messages plus tool response"
        )
        assert result_messages[:-1] == existing_history, (
            "Existing history must be preserved"
        )

        # Verify tool response properties
        tool_message = result_messages[-1]
        assert isinstance(tool_message, ToolMessage)
        assert tool_message.tool_call_id == mock_tool_call["id"]
        assert tool_message.content == "Sanitized response"

        # Verify tool execution was called with a ToolCall-shaped dict so
        # tool_call_id threads through to on_tool_start for approval_source lookup
        mock_tool.ainvoke.assert_called_once_with(
            {
                "name": mock_tool.name,
                "args": mock_tool_call["args"],
                "id": mock_tool_call["id"],
                "type": "tool_call",
            }
        )

        # Verify security sanitization was called
        assert_security_called_with(
            mock_prompt_security, "Tool execution result", mock_tool.name
        )

        # Verify ui_history.log.success was called with the correct parameters
        ui_history.log.success.assert_called_once_with(
            tool=mock_tool,
            tool_call_args=mock_tool_call["args"],
            event=UILogEventsAgent.ON_TOOL_EXECUTION_SUCCESS,
            tool_response="Tool execution result",
            message_id=mock_tool_call["id"],
            subsession_id=None,
        )

        # Verify ui_history.pop_state_updates was called
        ui_history.pop_state_updates.assert_called_once()

    @pytest.mark.asyncio
    async def test_run_success_multiple_tool_calls(
        self,
        tool_node,
        base_flow_state,
        component_name,
        mock_ai_message_with_multiple_tool_calls,
        mock_toolset,
    ):
        """Test successful run with multiple tool calls."""
        # Set up toolset to return different tools
        mock_tool_1 = Mock(spec=BaseTool)
        mock_tool_1.name = "tool_1"
        mock_tool_1.ainvoke = AsyncMock(return_value="Result 1")

        mock_tool_2 = Mock(spec=BaseTool)
        mock_tool_2.name = "tool_2"
        mock_tool_2.ainvoke = AsyncMock(return_value="Result 2")

        def mock_getitem(key):
            if key == "tool_1":
                return mock_tool_1
            elif key == "tool_2":
                return mock_tool_2

        mock_toolset.__getitem__ = Mock(side_effect=mock_getitem)

        # Set up flow state
        state = base_flow_state.copy()
        state["conversation_history"] = {
            component_name: [mock_ai_message_with_multiple_tool_calls]
        }

        result = await tool_node.run(state)

        # Verify all tool responses are appended to conversation history
        result_messages = result[FlowStateKeys.CONVERSATION_HISTORY][component_name]
        assert len(result_messages) == 3, (
            "Expected AI message with 2 tool calls plus 2 tool responses"
        )
        assert result_messages[0] == mock_ai_message_with_multiple_tool_calls
        assert isinstance(result_messages[1], ToolMessage)
        assert isinstance(result_messages[2], ToolMessage)

        # Verify both tools were called with ToolCall-shaped dicts
        mock_tool_1.ainvoke.assert_called_once_with(
            {
                "name": "tool_1",
                "args": {"param1": "value1"},
                "id": "tool_call_id_1",
                "type": "tool_call",
            }
        )
        mock_tool_2.ainvoke.assert_called_once_with(
            {
                "name": "tool_2",
                "args": {"param2": "value2"},
                "id": "tool_call_id_2",
                "type": "tool_call",
            }
        )

    @pytest.mark.asyncio
    @pytest.mark.usefixtures("mock_tool_call")
    async def test_run_tool_not_found(
        self,
        tool_node,
        flow_state_with_tool_calls,
        component_name,
        mock_toolset,
        mock_prompt_security,
    ):
        """Test run when tool is not found in toolset."""
        # Configure toolset to not contain the tool
        mock_toolset.__contains__ = Mock(return_value=False)

        result = await tool_node.run(flow_state_with_tool_calls)

        # Verify result structure
        secutiry_harness_args = mock_prompt_security.call_args
        assert "Tool test_tool not found" in secutiry_harness_args[1]["response"]

        # Verify error response is appended to conversation history
        result_messages = result[FlowStateKeys.CONVERSATION_HISTORY][component_name]
        assert len(result_messages) == 2, "Expected AI message plus error response"
        assert isinstance(result_messages[1], ToolMessage)
        assert result_messages[1].content == "Sanitized response"

    @pytest.mark.asyncio
    async def test_run_type_error_handling(
        self,
        tool_node,
        flow_state_with_tool_calls,
        component_name,
        mock_tool,
        mock_tool_call,
        mock_prompt_security,
        mock_internal_event_client,
        ui_history,
        mock_tool_monitoring,
        flow_type,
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

        result = await tool_node.run(flow_state_with_tool_calls)

        # Verify error message in result
        secutiry_harness_args = mock_prompt_security.call_args
        assert secutiry_harness_args[1]["tool_name"] == mock_tool.name
        assert (
            "Tool test_tool execution failed due to wrong arguments"
            in secutiry_harness_args[1]["response"]
        )
        assert "The schema is:" in secutiry_harness_args[1]["response"]
        result_messages = result[FlowStateKeys.CONVERSATION_HISTORY][component_name]
        assert len(result_messages) == 2, "Expected AI message plus tool response"
        assert isinstance(result_messages[1], ToolMessage)
        assert result_messages[1].content == "Sanitized response"

        # Verify internal event tracking for failure
        mock_internal_event_client.track_event.assert_called_once()
        call_args = mock_internal_event_client.track_event.call_args
        assert call_args[1]["event_name"] == EventEnum.WORKFLOW_TOOL_FAILURE.value

        # Verify ui_history.log.error was called with the correct parameters
        ui_history.log.error.assert_called_once_with(
            tool=mock_tool,
            tool_call_args=mock_tool_call["args"],
            event=UILogEventsAgent.ON_TOOL_EXECUTION_FAILED,
            tool_response="Invalid argument type",
            message_id=mock_tool_call["id"],
            subsession_id=None,
        )

        # Verify ui_history.pop_state_updates was called
        ui_history.pop_state_updates.assert_called_once()

        # Verify tool error metric was called
        mock_tool_monitoring.count_agent_platform_tool_failure.assert_called_once_with(
            flow_type=flow_type.value,
            tool_name=mock_tool.name,
            failure_reason=type(type_error).__name__,
        )

    @pytest.mark.asyncio
    async def test_run_validation_error_handling(
        self,
        tool_node,
        flow_state_with_tool_calls,
        component_name,
        mock_tool,
        mock_tool_call,
        mock_prompt_security,
        mock_internal_event_client,
        ui_history,
        mock_tool_monitoring,
        flow_type,
    ):
        """Test run handles ValidationError during tool execution."""
        # Configure tool to raise ValidationError
        validation_error = ValidationError.from_exception_data(
            "ValidationError",
            [{"type": "missing", "loc": ["field"], "msg": "Field required"}],
        )
        mock_tool.ainvoke = AsyncMock(side_effect=validation_error)

        result = await tool_node.run(flow_state_with_tool_calls)

        # Verify error message in result
        secutiry_harness_args = mock_prompt_security.call_args
        assert secutiry_harness_args[1]["tool_name"] == mock_tool.name
        assert (
            "Tool test_tool raised validation error"
            in secutiry_harness_args[1]["response"]
        )
        result_messages = result[FlowStateKeys.CONVERSATION_HISTORY][component_name]
        assert len(result_messages) == 2, "Expected AI message plus tool response"
        assert isinstance(result_messages[1], ToolMessage)
        assert result_messages[1].content == "Sanitized response"

        # Verify internal event tracking for failure
        mock_internal_event_client.track_event.assert_called_once()
        call_args = mock_internal_event_client.track_event.call_args
        assert call_args[1]["event_name"] == EventEnum.WORKFLOW_TOOL_FAILURE.value

        # Verify ui_history.log.error was called with the correct parameters
        ui_history.log.error.assert_called_once_with(
            tool=mock_tool,
            tool_call_args=mock_tool_call["args"],
            event=UILogEventsAgent.ON_TOOL_EXECUTION_FAILED,
            tool_response=ANY,
            message_id=mock_tool_call["id"],
            subsession_id=None,
        )

        assert ui_history.log.error.call_args.kwargs["tool_response"].startswith(
            "1 validation error"
        )

        # Verify ui_history.pop_state_updates was called
        ui_history.pop_state_updates.assert_called_once()

        # Verify tool error metric was called
        mock_tool_monitoring.count_agent_platform_tool_failure.assert_called_once_with(
            flow_type=flow_type.value,
            tool_name=mock_tool.name,
            failure_reason=type(validation_error).__name__,
        )

    @pytest.mark.asyncio
    async def test_run_generic_exception_handling(
        self,
        tool_node,
        flow_state_with_tool_calls,
        component_name,
        mock_tool,
        mock_tool_call,
        mock_prompt_security,
        mock_internal_event_client,
        ui_history,
        mock_tool_monitoring,
        flow_type,
    ):
        """Test run handles generic exceptions during tool execution."""
        # Configure tool to raise generic exception
        generic_error = Exception("Generic error")
        mock_tool.ainvoke = AsyncMock(side_effect=generic_error)

        result = await tool_node.run(flow_state_with_tool_calls)

        # Verify error message in result
        secutiry_harness_args = mock_prompt_security.call_args
        assert secutiry_harness_args[1]["tool_name"] == mock_tool.name
        assert (
            "Tool runtime exception due to Generic error"
            in secutiry_harness_args[1]["response"]
        )
        result_messages = result[FlowStateKeys.CONVERSATION_HISTORY][component_name]
        assert len(result_messages) == 2, "Expected AI message plus tool response"
        assert isinstance(result_messages[1], ToolMessage)
        assert result_messages[1].content == "Sanitized response"

        # Verify internal event tracking for failure
        mock_internal_event_client.track_event.assert_called_once()
        call_args = mock_internal_event_client.track_event.call_args
        assert call_args[1]["event_name"] == EventEnum.WORKFLOW_TOOL_FAILURE.value

        # Verify ui_history.log.error was called with the correct parameters
        ui_history.log.error.assert_called_once_with(
            tool=mock_tool,
            tool_call_args=mock_tool_call["args"],
            event=UILogEventsAgent.ON_TOOL_EXECUTION_FAILED,
            tool_response="Generic error",
            message_id=mock_tool_call["id"],
            subsession_id=None,
        )

        # Verify ui_history.pop_state_updates was called
        ui_history.pop_state_updates.assert_called_once()

        # Verify tool error metric was called
        mock_tool_monitoring.count_agent_platform_tool_failure.assert_called_once_with(
            flow_type=flow_type.value,
            tool_name=mock_tool.name,
            failure_reason=type(generic_error).__name__,
        )

    @pytest.mark.asyncio
    async def test_run_no_tool_calls(
        self,
        tool_node,
        base_flow_state,
        component_name,
        mock_ai_message_no_tool_calls,
    ):
        """Test run with message that has no tool calls."""
        state = base_flow_state.copy()
        state["conversation_history"] = {
            component_name: [mock_ai_message_no_tool_calls]
        }

        result = await tool_node.run(state)

        # Verify conversation history unchanged when no tool calls present
        assert FlowStateKeys.CONVERSATION_HISTORY in result
        assert component_name in result[FlowStateKeys.CONVERSATION_HISTORY]

        result_messages = result[FlowStateKeys.CONVERSATION_HISTORY][component_name]
        assert len(result_messages) == 1, (
            "Expected original AI message with no tool responses"
        )
        assert result_messages[0] == mock_ai_message_no_tool_calls

    @pytest.mark.asyncio
    async def test_run_tool_call_without_args(
        self,
        tool_node,
        base_flow_state,
        component_name,
        mock_tool,
    ):
        """Test run with tool call that has no args."""
        # Create tool call without args
        tool_call_no_args = {
            "name": "test_tool",
            "id": "test_tool_call_id",
        }

        mock_message = Mock(spec=AIMessage)
        mock_message.tool_calls = [tool_call_no_args]

        state = base_flow_state.copy()
        state["conversation_history"] = {component_name: [mock_message]}

        result = await tool_node.run(state)

        # Verify tool was called with empty args, still wrapped as a ToolCall dict
        mock_tool.ainvoke.assert_called_once_with(
            {
                "name": "test_tool",
                "args": {},
                "id": "test_tool_call_id",
                "type": "tool_call",
            }
        )

        # Verify tool response is appended despite missing args
        result_messages = result[FlowStateKeys.CONVERSATION_HISTORY][component_name]
        assert len(result_messages) == 2, "Expected AI message plus tool response"
        assert result_messages[0] == mock_message
        assert isinstance(result_messages[1], ToolMessage)


class TestToolNodeSecurity:
    """Test suite for ToolNode security functionality."""

    @pytest.mark.asyncio
    async def test_run_security_exception_handling(
        self,
        tool_node,
        flow_state_with_tool_calls,
        component_name,
        mock_logger,
    ):
        """Test run handles SecurityException during response sanitization."""
        # Configure apply_security_scanning to raise SecurityException
        security_error = SecurityException("Security validation failed")

        with patch(
            "duo_workflow_service.agent_platform.v1.components.agent.nodes.tool_node.apply_security_scanning"
        ) as mock_security:
            mock_security.side_effect = security_error

            # Exception is caught internally, error message is returned
            result = await tool_node.run(flow_state_with_tool_calls)

            # Verify error was logged
            mock_logger.error.assert_called_once()
            assert (
                "Security validation failed for tool test_tool"
                in mock_logger.error.call_args[0][0]
            )

            # Verify error message is in the response
            # Index 0 is the original AI message, index 1 is the tool response
            tool_messages = result[FlowStateKeys.CONVERSATION_HISTORY][component_name]
            assert len(tool_messages) == 2, "Expected AI message plus tool response"
            assert isinstance(tool_messages[1], ToolMessage)
            assert (
                "Security scan detected potentially malicious content"
                in tool_messages[1].content
            )

    @pytest.mark.asyncio
    async def test_run_security_sanitization_success(
        self,
        tool_node,
        flow_state_with_tool_calls,
        component_name,
        mock_tool,
    ):
        """Test run with successful security sanitization."""
        with patch(
            "duo_workflow_service.agent_platform.v1.components.agent.nodes.tool_node.apply_security_scanning"
        ) as mock_security:
            mock_security.return_value = "Sanitized safe response"

            result = await tool_node.run(flow_state_with_tool_calls)

            # Verify sanitization was called
            assert_security_called_with(
                mock_security, "Tool execution result", mock_tool.name
            )

            # Verify sanitized content in tool response
            result_messages = result[FlowStateKeys.CONVERSATION_HISTORY][component_name]
            assert len(result_messages) == 2, "Expected AI message plus tool response"
            assert isinstance(result_messages[1], ToolMessage)
            assert result_messages[1].content == "Sanitized safe response"


class TestToolNodeMonitoring:
    """Test suite for ToolNode monitoring functionality."""

    @pytest.mark.asyncio
    async def test_run_monitoring_success(
        self,
        tool_node,
        flow_state_with_tool_calls,
        mock_tool,
        mock_tool_monitoring,
    ):
        """Test run method monitoring for successful tool execution."""
        await tool_node.run(flow_state_with_tool_calls)

        # Verify monitoring was called
        mock_tool_monitoring.time_tool_call.assert_called_once_with(
            tool_name=mock_tool.name,
            flow_type="software_development",
        )

    @pytest.mark.asyncio
    async def test_run_monitoring_with_error(
        self,
        tool_node,
        flow_state_with_tool_calls,
        mock_tool,
        mock_tool_monitoring,
    ):
        """Test run method monitoring when tool execution fails."""
        # Configure tool to raise exception
        mock_tool.ainvoke = AsyncMock(side_effect=Exception("Tool error"))

        await tool_node.run(flow_state_with_tool_calls)

        # Verify monitoring was still called despite error
        mock_tool_monitoring.time_tool_call.assert_called_once_with(
            tool_name=mock_tool.name,
            flow_type="software_development",
        )


class TestToolNodeEventTracking:
    """Test suite for ToolNode internal event tracking."""

    @pytest.mark.asyncio
    async def test_run_tracks_success_event(
        self,
        tool_node,
        flow_state_with_tool_calls,
        mock_internal_event_client,
    ):
        """Test run method tracks success event."""
        await tool_node.run(flow_state_with_tool_calls)

        # Verify internal event tracking for success
        mock_internal_event_client.track_event.assert_called_once()
        call_args = mock_internal_event_client.track_event.call_args
        assert call_args[1]["event_name"] == EventEnum.WORKFLOW_TOOL_SUCCESS.value
        assert call_args[1]["category"] == "software_development"

    @pytest.mark.asyncio
    async def test_run_tracks_failure_event_with_extra_data(
        self,
        tool_node,
        flow_state_with_tool_calls,
        mock_tool,
        mock_internal_event_client,
    ):
        """Test run method tracks failure event with extra error data."""
        # Configure tool to raise exception
        error_message = "Specific tool error"
        mock_tool.ainvoke = AsyncMock(side_effect=Exception(error_message))

        await tool_node.run(flow_state_with_tool_calls)

        # Verify internal event tracking includes error details
        mock_internal_event_client.track_event.assert_called_once()
        call_args = mock_internal_event_client.track_event.call_args

        # Check that additional_properties contains error information
        additional_props = call_args[1]["additional_properties"]
        assert hasattr(additional_props, "property")
        assert additional_props.property == mock_tool.name


@pytest.fixture(name="recorder")
def recorder_fixture():
    """A recorder that allows ``read_file``, set for the duration of the test."""
    recorder = ToolCallRecorder(frozenset({"read_file"}))
    token = tool_call_recorder.set(recorder)
    yield recorder
    tool_call_recorder.reset(token)


@pytest.fixture(name="read_file_tool")
def read_file_tool_fixture(mock_tool):
    """The shared mock tool, under a name the recorder keeps an argument for."""
    mock_tool.name = "read_file"
    return mock_tool


@pytest.fixture(name="read_file_state")
def read_file_state_fixture(base_flow_state, component_name):
    message = Mock(spec=AIMessage)
    message.tool_calls = [
        {"name": "read_file", "args": {"file_path": "a.py"}, "id": "call-1"}
    ]
    state = base_flow_state.copy()
    state["conversation_history"] = {component_name: [message]}
    return state


class TestToolNodeCallRecording:
    """What the node leaves in the recorder of the enclosing scope, if there is one."""

    @pytest.mark.asyncio
    async def test_no_recorder_changes_nothing(
        self, tool_node, read_file_tool, read_file_state, component_name
    ):
        assert tool_call_recorder.get() is None

        result = await tool_node.run(read_file_state)

        messages = result[FlowStateKeys.CONVERSATION_HISTORY][component_name]
        assert isinstance(messages[-1], ToolMessage)
        assert tool_call_recorder.get() is None

    @pytest.mark.asyncio
    async def test_a_successful_call_is_recorded_ok(
        self, tool_node, read_file_tool, read_file_state, recorder
    ):
        await tool_node.run(read_file_state)

        assert recorder.calls == [
            {"tool": "read_file", "args": {"file_path": "a.py"}, "ok": True}
        ]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "error", [Exception("boom"), TypeError("bad"), ValueError("worse")]
    )
    async def test_a_failing_call_is_recorded_not_ok(
        self, tool_node, read_file_tool, read_file_state, recorder, error
    ):
        read_file_tool.ainvoke = AsyncMock(side_effect=error)
        read_file_tool.args_schema = Mock()
        read_file_tool.args_schema.model_json_schema.return_value = {}

        await tool_node.run(read_file_state)

        assert recorder.calls == [
            {"tool": "read_file", "args": {"file_path": "a.py"}, "ok": False}
        ]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("missing", [False, True])
    async def test_a_tool_message_preserves_the_tool_outcome_in_the_record(
        self, tool_node, read_file_tool, read_file_state, recorder, missing
    ):
        async def read_file(file_path: str) -> str:
            if missing:
                raise ToolException(f"no such file: {file_path}")
            return "content"

        tool = StructuredTool.from_function(
            coroutine=read_file,
            description="Read a file.",
            handle_tool_error=True,
        )
        read_file_tool.ainvoke = tool.ainvoke

        await tool_node.run(read_file_state)

        assert recorder.calls == [
            {"tool": "read_file", "args": {"file_path": "a.py"}, "ok": not missing}
        ]

    @pytest.mark.asyncio
    async def test_a_tool_that_is_not_allowed_is_not_recorded(
        self, tool_node, mock_tool, flow_state_with_tool_calls, recorder
    ):
        assert mock_tool.name not in recorder.allowed

        await tool_node.run(flow_state_with_tool_calls)

        assert recorder.calls == []

    @pytest.mark.asyncio
    async def test_the_args_after_the_toolset_resolved_them_are_recorded(
        self, tool_node, read_file_tool, read_file_state, mock_toolset, recorder
    ):
        mock_toolset.resolve_tool_args = Mock(
            side_effect=lambda _name, args: {**args, "file_path": "pinned.py"}
        )

        await tool_node.run(read_file_state)

        assert recorder.calls[0]["args"] == {"file_path": "pinned.py"}

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "args,expected_error",
        [
            (None, "execution failed due to wrong arguments"),
            ("bad", "Tool runtime exception"),
        ],
    )
    async def test_malformed_args_are_handled_without_reserving_a_call(
        self, tool_node, read_file_tool, recorder, args, expected_error
    ):
        read_file_tool.ainvoke = AsyncMock()
        read_file_tool.args_schema = None

        result = await tool_node._execute_tool(  # pylint: disable=protected-access
            args, read_file_tool, "call-1"
        )

        assert expected_error in result
        read_file_tool.ainvoke.assert_not_awaited()
        assert recorder.calls == []

    @pytest.mark.asyncio
    async def test_a_cancelled_call_keeps_the_original_model_args(
        self, tool_node, read_file_tool, mock_toolset, recorder
    ):
        started = asyncio.Event()

        mock_toolset.resolve_tool_args = Mock(return_value={"file_path": "pinned.py"})

        seen_args = []

        async def hang(call):
            seen_args.append(call["args"])
            started.set()
            await asyncio.Event().wait()

        read_file_tool.ainvoke = hang

        task = asyncio.create_task(
            tool_node._execute_tool(  # pylint: disable=protected-access
                {"file_path": "a.py"}, read_file_tool, "call-1"
            )
        )
        await started.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

        assert seen_args == [{"file_path": "pinned.py"}]
        assert recorder.calls == [
            {"tool": "read_file", "args": {"file_path": "a.py"}, "ok": False}
        ]

    @pytest.mark.asyncio
    async def test_a_tool_not_in_the_toolset_is_not_recorded(
        self, tool_node, read_file_state, mock_toolset, recorder
    ):
        mock_toolset.__contains__ = Mock(return_value=False)

        await tool_node.run(read_file_state)

        assert recorder.calls == []

    @pytest.mark.asyncio
    async def test_a_tool_blocked_by_an_administrator_is_not_recorded(
        self, tool_node, read_file_state, mock_toolset, recorder
    ):
        mock_toolset.__contains__ = Mock(return_value=False)
        mock_toolset.denied_tools = {"read_file"}
        tool_node._halt_on_denied_tool = False  # pylint: disable=protected-access

        await tool_node.run(read_file_state)

        assert recorder.calls == []

    @pytest.mark.asyncio
    async def test_a_search_over_the_limit_is_not_recorded(
        self, tool_node, read_file_state, recorder
    ):
        with patch(
            "duo_workflow_service.agent_platform.v1.components.agent.nodes.tool_node.searches_over_limit",
            return_value=frozenset({0}),
        ):
            await tool_node.run(read_file_state)

        assert recorder.calls == []

    @pytest.mark.asyncio
    async def test_parallel_calls_are_recorded_in_call_order(
        self, tool_node, read_file_tool, base_flow_state, component_name, recorder
    ):
        """The first call finishes last, and is still recorded first."""
        release_first = asyncio.Event()

        async def ainvoke(call):
            if call["args"]["file_path"] == "first.py":
                await release_first.wait()
            else:
                release_first.set()
            return "content"

        read_file_tool.ainvoke = ainvoke
        message = Mock(spec=AIMessage)
        message.tool_calls = [
            {"name": "read_file", "args": {"file_path": "first.py"}, "id": "c1"},
            {"name": "read_file", "args": {"file_path": "second.py"}, "id": "c2"},
        ]
        state = base_flow_state.copy()
        state["conversation_history"] = {component_name: [message]}

        await tool_node.run(state)

        assert [call["args"]["file_path"] for call in recorder.calls] == [
            "first.py",
            "second.py",
        ]
        assert all(call["ok"] for call in recorder.calls)
