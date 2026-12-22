# pylint: disable=file-naming-for-tests,too-many-lines
import asyncio
import json
from unittest.mock import ANY, AsyncMock, MagicMock, Mock, patch

import pytest
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import BaseTool
from pydantic import ValidationError

from duo_workflow_service.agent_platform.utils.exceptions import (
    TOOL_BLOCKED_BY_ADMINISTRATOR_RESULT,
    ToolBlockedByAdministratorError,
)
from duo_workflow_service.agent_platform.utils.tool_event_tracker import (
    ToolEventTracker,
)
from duo_workflow_service.agent_platform.v1.components.agent.nodes._loop_detection import (
    IDENTICAL_CALL_SKIPPED_UI_MESSAGE,
    IDENTICAL_CALL_WRAP_UP,
    is_guard_nudge,
)
from duo_workflow_service.agent_platform.v1.components.agent.nodes.agent_node import (
    AgentStuckError,
)
from duo_workflow_service.agent_platform.v1.components.agent.nodes.tool_node import (
    ToolNode,
)
from duo_workflow_service.agent_platform.v1.components.agent.ui_log import (
    UILogEventsAgent,
    agent_tools_ui_log_writer_class,
)
from duo_workflow_service.agent_platform.v1.state import (
    FlowStateKeys,
    IOKey,
    RuntimeIOKey,
)
from duo_workflow_service.agent_platform.v1.state.base import NoneIOKey
from duo_workflow_service.agent_platform.v1.ui_log import UIHistory
from duo_workflow_service.entities import WorkflowStatusEnum
from duo_workflow_service.entities.server_tool_blocks import (
    SEARCH_LIMIT_REACHED_CARD_TEXT,
)
from duo_workflow_service.security.prompt_security import SecurityException
from duo_workflow_service.tools.toolset import WORKFLOW_PROJECT_ID_OPTION, Toolset
from duo_workflow_service.tools.web_search import (
    SEARCH_LIMIT_REACHED_NOTICE,
    AgentCoreWebSearch,
    WebSearchInput,
    next_call_unbilled,
)
from lib.context import current_tool_call_id, current_tool_call_name
from lib.context.orbit import orbit_tool_call_count, total_tool_call_count
from lib.context.tool_loop import init_tool_loop_counters, tool_loop_stats
from lib.internal_events import InternalEventAdditionalProperties
from lib.internal_events.event_enum import EventEnum
from tests.duo_workflow_service.agent_platform.v1.components.agent.conftest import (
    assert_security_called_with,
)
from tests.duo_workflow_service.tools.test_web_search import _response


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


@pytest.fixture(name="build_tool_node")
def build_tool_node_fixture(  # pylint: disable=unused-argument  # fixture-on-fixture ordering deps
    component_name,
    mock_toolset,
    flow_id,
    flow_type,
    ui_history,
    mock_internal_event_client,
    mock_tool_monitoring,
    mock_prompt_security,
    mock_logger,
):
    """Factory for a ToolNode instance, so tests needing non-default constructor args don't have to duplicate this
    wiring."""
    static_key = IOKey(
        target="conversation_history",
        subkeys=[component_name],
        optional=True,
    )
    conversation_history_key = RuntimeIOKey(
        alias="conversation_history", factory=lambda _: static_key
    )

    def _build(**kwargs):
        return ToolNode(
            name="test_tool_node",
            conversation_history_key=conversation_history_key,
            toolset=mock_toolset,
            ui_history=ui_history,
            tracker=ToolEventTracker(
                flow_id=flow_id,
                flow_type=flow_type,
                internal_event_client=mock_internal_event_client,
            ),
            **kwargs,
        )

    return _build


@pytest.fixture(name="tool_node")
def tool_node_fixture(build_tool_node):
    """Fixture for ToolNode instance."""
    return build_tool_node()


class TestToolNode:
    """Test suite for ToolNode class focusing on the run method."""

    @pytest.mark.asyncio
    async def test_run_success_single_tool_call(
        self,
        tool_node,
        flow_state_with_tool_calls,
        component_name,
        mock_tool,
        mock_tool_call,
        mock_prompt_security,
        ui_history,
        mock_ai_message_with_tool_calls,
    ):
        """Test successful run with single tool call."""
        result = await tool_node.run(flow_state_with_tool_calls)

        # Verify result structure
        assert FlowStateKeys.CONVERSATION_HISTORY in result
        assert component_name in result[FlowStateKeys.CONVERSATION_HISTORY]

        # With replace mode, result includes full history (original AI message + tool responses)
        messages = result[FlowStateKeys.CONVERSATION_HISTORY][component_name]
        assert len(messages) == 2  # AI message + tool response
        assert messages[0] == mock_ai_message_with_tool_calls
        assert isinstance(messages[1], ToolMessage)
        assert messages[1].tool_call_id == mock_tool_call["id"]
        assert messages[1].content == "Sanitized response"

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
            return mock_tool_2

        mock_toolset.__getitem__ = Mock(side_effect=mock_getitem)

        # Set up flow state
        state = base_flow_state.copy()
        state["conversation_history"] = {
            component_name: [mock_ai_message_with_multiple_tool_calls]
        }

        result = await tool_node.run(state)

        # Verify result structure (with replace mode: AI message + 2 tool responses)
        messages = result[FlowStateKeys.CONVERSATION_HISTORY][component_name]
        assert len(messages) == 3  # AI message + 2 tool responses
        assert messages[0] == mock_ai_message_with_multiple_tool_calls
        assert isinstance(messages[1], ToolMessage)
        assert isinstance(messages[2], ToolMessage)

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
        mock_ai_message_with_tool_calls,
    ):
        """Test run when tool is not found in toolset."""
        # Configure toolset to not contain the tool
        mock_toolset.__contains__ = Mock(return_value=False)

        result = await tool_node.run(flow_state_with_tool_calls)

        # Verify result structure (with replace mode: AI message + tool response)
        secutiry_harness_args = mock_prompt_security.call_args
        assert "Tool test_tool not found" in secutiry_harness_args[1]["response"]
        messages = result[FlowStateKeys.CONVERSATION_HISTORY][component_name]
        assert len(messages) == 2  # AI message + tool response
        assert messages[0] == mock_ai_message_with_tool_calls
        assert isinstance(messages[1], ToolMessage)
        assert messages[1].content == "Sanitized response"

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
        mock_ai_message_with_tool_calls,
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
        messages = result[FlowStateKeys.CONVERSATION_HISTORY][component_name]
        assert len(messages) == 2  # AI message + tool response
        assert messages[0] == mock_ai_message_with_tool_calls
        assert isinstance(messages[1], ToolMessage)
        assert messages[1].content == "Sanitized response"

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
        mock_ai_message_with_tool_calls,
    ):
        """Test run handles ValidationError during tool execution."""
        # Configure tool to raise ValidationError
        validation_error = ValidationError.from_exception_data(
            "ValidationError",
            [{"type": "missing", "loc": ("field",), "input": None}],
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
        messages = result[FlowStateKeys.CONVERSATION_HISTORY][component_name]
        assert len(messages) == 2  # AI message + tool response
        assert messages[0] == mock_ai_message_with_tool_calls
        assert isinstance(messages[1], ToolMessage)
        assert messages[1].content == "Sanitized response"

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
        mock_ai_message_with_tool_calls,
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
        messages = result[FlowStateKeys.CONVERSATION_HISTORY][component_name]
        assert len(messages) == 2  # AI message + tool response
        assert messages[0] == mock_ai_message_with_tool_calls
        assert isinstance(messages[1], ToolMessage)
        assert messages[1].content == "Sanitized response"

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

        # Verify result structure (with replace mode: AI message + no tool responses)
        assert FlowStateKeys.CONVERSATION_HISTORY in result
        assert component_name in result[FlowStateKeys.CONVERSATION_HISTORY]

        messages = result[FlowStateKeys.CONVERSATION_HISTORY][component_name]
        assert len(messages) == 1  # Only AI message, no tool responses
        assert messages[0] == mock_ai_message_no_tool_calls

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

        # Verify result structure (with replace mode: AI message + tool response)
        messages = result[FlowStateKeys.CONVERSATION_HISTORY][component_name]
        assert len(messages) == 2  # AI message + tool response
        assert messages[0] == mock_message
        assert isinstance(messages[1], ToolMessage)


class TestToolNodeSecurity:
    """Test suite for ToolNode security functionality."""

    @pytest.mark.asyncio
    async def test_run_security_exception_handling(
        self,
        tool_node,
        flow_state_with_tool_calls,
        component_name,
        mock_logger,
        mock_ai_message_with_tool_calls,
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

            # Verify error message is in the response (with replace mode: AI message + tool response)
            messages = result[FlowStateKeys.CONVERSATION_HISTORY][component_name]
            assert len(messages) == 2  # AI message + tool response
            assert messages[0] == mock_ai_message_with_tool_calls
            assert (
                "Security scan detected potentially malicious content"
                in messages[1].content
            )

    @pytest.mark.asyncio
    @pytest.mark.usefixtures("mock_tool_call")
    async def test_run_security_sanitization_success(
        self,
        tool_node,
        flow_state_with_tool_calls,
        component_name,
        mock_tool,
        mock_ai_message_with_tool_calls,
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

            # Verify sanitized response in result (with replace mode: AI message + tool response)
            messages = result[FlowStateKeys.CONVERSATION_HISTORY][component_name]
            assert len(messages) == 2  # AI message + tool response
            assert messages[0] == mock_ai_message_with_tool_calls
            assert messages[1].content == "Sanitized safe response"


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

    @pytest.mark.asyncio
    @pytest.mark.usefixtures("mock_tool_call")
    async def test_run_denied_tool_tracks_block_event_and_halts(
        self,
        tool_node,
        flow_state_with_tool_calls,
        mock_toolset,
        mock_internal_event_client,
        mock_prompt_security,
        flow_id,
        flow_type,
    ):
        """A call to a tool stripped by governance deny rules tracks a block event and halts the flow."""
        mock_toolset.__contains__ = Mock(return_value=False)
        mock_toolset.denied_tools = {"test_tool"}

        with pytest.raises(ToolBlockedByAdministratorError) as exc_info:
            await tool_node.run(flow_state_with_tool_calls)

        assert exc_info.value.tool_names == ["test_tool"]
        mock_prompt_security.assert_not_called()

        mock_internal_event_client.track_event.assert_called_once_with(
            event_name=EventEnum.WORKFLOW_TOOL_BLOCKED.value,
            additional_properties=InternalEventAdditionalProperties(
                label=flow_type.value,
                property="test_tool",
                value=flow_id,
                tool_name="test_tool",
            ),
            category=flow_type.value,
        )

    @pytest.mark.asyncio
    @pytest.mark.usefixtures("mock_tool_call")
    async def test_run_denied_tool_returns_blocked_result_when_not_halting(
        self,
        build_tool_node,
        flow_state_with_tool_calls,
        component_name,
        mock_toolset,
        mock_internal_event_client,
        mock_prompt_security,
    ):
        tool_node = build_tool_node(halt_on_denied_tool=False)
        mock_toolset.__contains__ = Mock(return_value=False)
        mock_toolset.denied_tools = {"test_tool"}

        result = await tool_node.run(flow_state_with_tool_calls)

        assert component_name in result[FlowStateKeys.CONVERSATION_HISTORY]
        assert mock_prompt_security.call_args.kwargs[
            "response"
        ] == TOOL_BLOCKED_BY_ADMINISTRATOR_RESULT.format(tool_name="test_tool")
        mock_internal_event_client.track_event.assert_called_once()
        assert (
            mock_internal_event_client.track_event.call_args[1]["event_name"]
            == EventEnum.WORKFLOW_TOOL_BLOCKED.value
        )

    @pytest.mark.asyncio
    async def test_run_denied_tool_halts_before_sibling_calls_execute(
        self,
        tool_node,
        base_flow_state,
        component_name,
        mock_toolset,
        mock_tool,
        mock_internal_event_client,
    ):
        """A denied call in a batch halts the flow before any sibling call runs."""
        mock_toolset.__contains__ = Mock(side_effect=lambda name: name == "test_tool")
        mock_toolset.denied_tools = {"denied_tool"}
        message = Mock(spec=AIMessage)
        message.tool_calls = [
            {"name": "test_tool", "args": {}, "id": "call_1"},
            {"name": "denied_tool", "args": {}, "id": "call_2"},
        ]
        state = base_flow_state.copy()
        state["conversation_history"] = {component_name: [message]}

        with pytest.raises(ToolBlockedByAdministratorError) as exc_info:
            await tool_node.run(state)

        assert exc_info.value.tool_names == ["denied_tool"]
        mock_tool.ainvoke.assert_not_called()
        mock_internal_event_client.track_event.assert_called_once()
        assert (
            mock_internal_event_client.track_event.call_args[1]["event_name"]
            == EventEnum.WORKFLOW_TOOL_BLOCKED.value
        )

    @pytest.mark.asyncio
    @pytest.mark.usefixtures("mock_tool_call")
    async def test_run_unknown_tool_does_not_track_block_event(
        self,
        tool_node,
        flow_state_with_tool_calls,
        mock_toolset,
        mock_internal_event_client,
    ):
        """A hallucinated/unknown tool that was not stripped by deny rules tracks no block event."""
        mock_toolset.__contains__ = Mock(return_value=False)
        mock_toolset.denied_tools = {"some_other_denied_tool"}

        await tool_node.run(flow_state_with_tool_calls)

        mock_internal_event_client.track_event.assert_not_called()


class TestToolNodeComponentIdentity:
    """Test suite for ToolNode component_name and subsession_id attribution in UiChatLog entries.

    ``component_name`` is now embedded in the ``UILogWriterAgentTools`` writer at
    construction time (via ``agent_tools_ui_log_writer_class``).  These tests
    verify that the writer correctly stores and uses ``component_name``, and that
    ``subsession_id`` is still resolved at runtime from state via ``session_id_key``.
    """

    def _make_tool_node(
        self,
        component_name,
        mock_toolset,
        flow_id,
        flow_type,
        mock_internal_event_client,
        *,
        writer_component_name=None,
        session_id_key=NoneIOKey(alias="session_id"),
    ):
        """Helper to build a ToolNode with a real UIHistory using the writer factory."""
        tracker = ToolEventTracker(
            flow_id=flow_id,
            flow_type=flow_type,
            internal_event_client=mock_internal_event_client,
        )
        static_key = IOKey(
            target="conversation_history",
            subkeys=[component_name],
            optional=True,
        )
        conversation_history_key = RuntimeIOKey(
            alias="conversation_history", factory=lambda _: static_key
        )
        ui_history = UIHistory(
            events=[
                UILogEventsAgent.ON_TOOL_EXECUTION_SUCCESS,
                UILogEventsAgent.ON_TOOL_EXECUTION_FAILED,
            ],
            writer_class=agent_tools_ui_log_writer_class(
                component_name=writer_component_name,
            ),
        )
        return (
            ToolNode(
                name="test_tool_node",
                conversation_history_key=conversation_history_key,
                toolset=mock_toolset,
                ui_history=ui_history,
                tracker=tracker,
                session_id_key=session_id_key,
            ),
            ui_history,
        )

    @pytest.mark.asyncio
    @pytest.mark.usefixtures(
        "mock_tool_monitoring", "mock_prompt_security", "mock_logger"
    )
    async def test_component_name_embedded_in_writer(
        self,
        component_name,
        mock_toolset,
        flow_id,
        flow_type,
        mock_internal_event_client,
        flow_state_with_tool_calls,
    ):
        """Test that component_name set in the writer is embedded in UiChatLog entries."""
        node, _ = self._make_tool_node(
            component_name,
            mock_toolset,
            flow_id,
            flow_type,
            mock_internal_event_client,
            writer_component_name=component_name,
        )

        result = await node.run(flow_state_with_tool_calls)

        # Verify the log entry has the correct component_name from the writer
        logs = result.get("ui_chat_log", [])
        assert len(logs) == 1
        assert logs[0]["component_name"] == component_name
        assert logs[0]["subsession_id"] is None

    @pytest.mark.asyncio
    @pytest.mark.usefixtures(
        "mock_tool_monitoring", "mock_prompt_security", "mock_logger"
    )
    async def test_session_id_resolved_from_state_on_success(
        self,
        component_name,
        mock_toolset,
        flow_id,
        flow_type,
        mock_internal_event_client,
        flow_state_with_tool_calls,
    ):
        """Test that subsession_id is resolved from state via session_id_key and embedded in log entries."""
        # Build a session_id_key that reads context.active_subsession directly (no RuntimeIOKey needed)
        session_id_key = IOKey(
            target="context",
            subkeys=["supervisor", "active_subsession"],
            optional=True,
        )

        node, _ = self._make_tool_node(
            component_name,
            mock_toolset,
            flow_id,
            flow_type,
            mock_internal_event_client,
            writer_component_name=component_name,
            session_id_key=session_id_key,
        )

        # Inject active_subsession into state
        state = flow_state_with_tool_calls.copy()
        state["context"] = {
            **state.get("context", {}),
            "supervisor": {"active_subsession": 3},
        }

        result = await node.run(state)

        logs = result.get("ui_chat_log", [])
        assert len(logs) == 1
        assert logs[0]["component_name"] == component_name
        assert logs[0]["subsession_id"] == "3"

    @pytest.mark.asyncio
    @pytest.mark.usefixtures(
        "mock_tool_monitoring", "mock_prompt_security", "mock_logger"
    )
    async def test_component_name_embedded_in_error_log(
        self,
        component_name,
        mock_toolset,
        flow_id,
        flow_type,
        mock_internal_event_client,
        mock_tool,
        flow_state_with_tool_calls,
    ):
        """Test that component_name from the writer is embedded in error UiChatLog entries."""
        mock_tool.ainvoke = AsyncMock(side_effect=Exception("Tool failed"))

        node, _ = self._make_tool_node(
            component_name,
            mock_toolset,
            flow_id,
            flow_type,
            mock_internal_event_client,
            writer_component_name=component_name,
        )

        result = await node.run(flow_state_with_tool_calls)

        logs = result.get("ui_chat_log", [])
        assert len(logs) == 1
        assert logs[0]["component_name"] == component_name
        assert logs[0]["subsession_id"] is None

    @pytest.mark.asyncio
    @pytest.mark.usefixtures(
        "mock_tool_monitoring", "mock_prompt_security", "mock_logger"
    )
    async def test_session_id_none_when_no_session_id_key(
        self,
        component_name,
        mock_toolset,
        flow_id,
        flow_type,
        mock_internal_event_client,
        flow_state_with_tool_calls,
    ):
        """Test that subsession_id is None when no session_id_key is provided (standalone mode)."""
        node, _ = self._make_tool_node(
            component_name,
            mock_toolset,
            flow_id,
            flow_type,
            mock_internal_event_client,
            # No session_id_key — standalone mode
        )

        result = await node.run(flow_state_with_tool_calls)

        logs = result.get("ui_chat_log", [])
        assert len(logs) == 1
        assert logs[0]["subsession_id"] is None


class TestToolNodeMergeRequestCreated:
    """Merge requests created through the agent tool path are reported."""

    @pytest.mark.asyncio
    async def test_create_merge_request_is_reported(
        self,
        tool_node,
        flow_state_with_tool_calls,
        mock_tool,
        mock_internal_event_client,
        flow_id,
    ):
        """A successful create_merge_request reports the MR identifiers and session."""
        mock_tool.name = "create_merge_request"
        mock_tool.ainvoke = AsyncMock(
            return_value=json.dumps({"created_merge_request": {"id": 4242, "iid": 7}})
        )

        await tool_node.run(flow_state_with_tool_calls)

        events = {
            call.kwargs["event_name"]: call.kwargs["additional_properties"]
            for call in mock_internal_event_client.track_event.call_args_list
        }
        assert EventEnum.WORKFLOW_MERGE_REQUEST_CREATED.value in events

        reported = events[EventEnum.WORKFLOW_MERGE_REQUEST_CREATED.value]
        assert reported.property == "4242"
        assert reported.value == flow_id
        assert reported.extra["merge_request_iid"] == 7


class TestToolNodeOrbitTracking:
    """Test suite for Orbit-specific event tracking in ToolNode."""

    @pytest.fixture(name="orbit_tool")
    def orbit_tool_fixture(self):
        mock_tool = Mock(spec=BaseTool)
        mock_tool.name = "orbit_query_graph"
        mock_tool.ainvoke = AsyncMock(return_value="Orbit query result")
        return mock_tool

    @pytest.fixture(name="orbit_toolset")
    def orbit_toolset_fixture(self, orbit_tool):
        mock_toolset = Mock()
        mock_toolset.resolve_tool_args = Mock(
            side_effect=lambda _name, args: dict(args)
        )
        mock_toolset.__contains__ = Mock(return_value=True)
        mock_toolset.__getitem__ = Mock(return_value=orbit_tool)
        mock_toolset.get = Mock(return_value=orbit_tool)
        mock_toolset.bindable = [orbit_tool]
        return mock_toolset

    @pytest.fixture(name="orbit_tool_node")
    def orbit_tool_node_fixture(
        self,
        component_name,
        orbit_toolset,
        flow_id,
        flow_type,
        ui_history,
        mock_internal_event_client,
    ):
        tracker = ToolEventTracker(
            flow_id=flow_id,
            flow_type=flow_type,
            internal_event_client=mock_internal_event_client,
        )
        static_key = IOKey(
            target="conversation_history",
            subkeys=[component_name],
            optional=True,
        )
        conversation_history_key = RuntimeIOKey(
            alias="conversation_history", factory=lambda _: static_key
        )
        return ToolNode(
            name="test_tool_node",
            conversation_history_key=conversation_history_key,
            toolset=orbit_toolset,
            ui_history=ui_history,
            tracker=tracker,
        )

    @pytest.fixture(name="orbit_flow_state")
    def orbit_flow_state_fixture(self, base_flow_state, component_name):
        orbit_tool_call = {
            "name": "orbit_query_graph",
            "args": {"query": "MATCH (p:Project) RETURN p"},
            "id": "orbit_tool_call_id",
        }
        mock_message = Mock(spec=AIMessage)
        mock_message.tool_calls = [orbit_tool_call]
        state = base_flow_state.copy()
        state["conversation_history"] = {component_name: [mock_message]}
        return state

    @pytest.fixture(autouse=True)
    def reset_orbit_counters(self):
        orbit_tool_call_count.set(0)
        total_tool_call_count.set(0)
        yield

    @pytest.mark.asyncio
    async def test_orbit_tool_success_fires_orbit_event(
        self,
        orbit_tool_node,
        orbit_flow_state,
        mock_internal_event_client,
    ):
        """Orbit tool success fires both WORKFLOW_TOOL_SUCCESS and ORBIT_DAP_TOOL_CALLED."""
        await orbit_tool_node.run(orbit_flow_state)

        assert mock_internal_event_client.track_event.call_count == 2
        event_names = [
            call[1]["event_name"]
            for call in mock_internal_event_client.track_event.call_args_list
        ]
        assert EventEnum.WORKFLOW_TOOL_SUCCESS.value in event_names
        assert EventEnum.ORBIT_DAP_TOOL_CALLED.value in event_names

    @pytest.mark.asyncio
    async def test_orbit_tool_success_increments_counters(
        self,
        orbit_tool_node,
        orbit_flow_state,
    ):
        """Orbit tool success increments both orbit and total counters."""
        await orbit_tool_node.run(orbit_flow_state)

        assert orbit_tool_call_count.get() == 1
        assert total_tool_call_count.get() == 1

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "error_kind",
        ["generic_exception", "type_error", "validation_error"],
    )
    async def test_orbit_tool_failure_fires_orbit_failed_event(
        self,
        orbit_tool_node,
        orbit_flow_state,
        orbit_tool,
        mock_internal_event_client,
        error_kind,
    ):
        """Orbit failure fires WORKFLOW_TOOL_FAILURE + ORBIT_DAP_TOOL_FAILED for all three error branches."""
        if error_kind == "generic_exception":
            orbit_tool.ainvoke = AsyncMock(side_effect=Exception("GKG query timeout"))
        elif error_kind == "type_error":
            orbit_tool.ainvoke = AsyncMock(side_effect=TypeError("bad arg type"))
            orbit_tool.args_schema = Mock()
            orbit_tool.args_schema.model_json_schema.return_value = {
                "type": "object",
                "properties": {},
            }
        else:
            orbit_tool.ainvoke = AsyncMock(
                side_effect=ValidationError.from_exception_data(
                    "ValidationError",
                    [{"type": "missing", "loc": ["field"], "msg": "Field required"}],
                )
            )

        await orbit_tool_node.run(orbit_flow_state)

        assert mock_internal_event_client.track_event.call_count == 2
        event_names = [
            call[1]["event_name"]
            for call in mock_internal_event_client.track_event.call_args_list
        ]
        assert EventEnum.WORKFLOW_TOOL_FAILURE.value in event_names
        assert EventEnum.ORBIT_DAP_TOOL_FAILED.value in event_names

    @pytest.mark.asyncio
    async def test_orbit_tool_failure_increments_counters(
        self,
        orbit_tool_node,
        orbit_flow_state,
        orbit_tool,
    ):
        """Orbit tool failure still increments orbit and total counters."""
        orbit_tool.ainvoke = AsyncMock(side_effect=Exception("GKG query timeout"))

        await orbit_tool_node.run(orbit_flow_state)

        assert orbit_tool_call_count.get() == 1
        assert total_tool_call_count.get() == 1

    @pytest.mark.asyncio
    async def test_non_orbit_tool_does_not_fire_orbit_events(
        self,
        tool_node,
        flow_state_with_tool_calls,
        mock_internal_event_client,
    ):
        """Non-orbit tool only fires WORKFLOW_TOOL_SUCCESS, not orbit events."""
        await tool_node.run(flow_state_with_tool_calls)

        mock_internal_event_client.track_event.assert_called_once()
        call_args = mock_internal_event_client.track_event.call_args
        assert call_args[1]["event_name"] == EventEnum.WORKFLOW_TOOL_SUCCESS.value

    @pytest.mark.asyncio
    async def test_non_orbit_tool_increments_total_only(
        self,
        tool_node,
        flow_state_with_tool_calls,
    ):
        """Non-orbit tool increments total counter but not orbit counter."""
        await tool_node.run(flow_state_with_tool_calls)

        assert orbit_tool_call_count.get() == 0
        assert total_tool_call_count.get() == 1

    @pytest.mark.asyncio
    async def test_orbit_event_carries_required_properties(
        self,
        orbit_tool_node,
        orbit_flow_state,
        mock_internal_event_client,
        flow_id,
    ):
        """ORBIT_DAP_TOOL_CALLED carries label/property/value/client_capabilities per YAML."""
        await orbit_tool_node.run(orbit_flow_state)

        orbit_call = next(
            call
            for call in mock_internal_event_client.track_event.call_args_list
            if call[1]["event_name"] == EventEnum.ORBIT_DAP_TOOL_CALLED.value
        )
        props = orbit_call[1]["additional_properties"]
        assert props.label == "workflow_tool_call"
        assert props.property == "orbit_query_graph"
        assert props.value == flow_id
        assert "client_capabilities" in props.extra


class TestToolNodeTodoWriteContextWrite:
    """Tests for todo_write context capture behaviour in ToolNode."""

    def _make_tool_node(
        self,
        component_name,
        mock_toolset,
        ui_history,
        flow_id,
        flow_type,
        mock_internal_event_client,
    ):
        tracker = ToolEventTracker(
            flow_id=flow_id,
            flow_type=flow_type,
            internal_event_client=mock_internal_event_client,
        )
        static_key = IOKey(
            target="conversation_history", subkeys=[component_name], optional=True
        )
        conversation_history_key = RuntimeIOKey(
            alias="conversation_history", factory=lambda _: static_key
        )
        return ToolNode(
            name=f"{component_name}#tools",
            conversation_history_key=conversation_history_key,
            toolset=mock_toolset,
            ui_history=ui_history,
            tracker=tracker,
        )

    def _make_state(self, component_name, tool_name, tool_args, tool_call_id="call-1"):
        ai_msg = Mock(spec=AIMessage)
        ai_msg.tool_calls = [{"name": tool_name, "args": tool_args, "id": tool_call_id}]
        return {
            "status": "Execution",
            "conversation_history": {component_name: [ai_msg]},
            "ui_chat_log": [],
            "context": {},
            "agent_context_limits": {},
        }

    @pytest.mark.asyncio
    async def test_todo_write_writes_args_to_context(
        self,
        component_name,
        mock_toolset,
        ui_history,
        flow_id,
        flow_type,
        mock_internal_event_client,
        mock_prompt_security,
        mock_tool_monitoring,
    ):
        """When todo_write is called, its args are written to context.<component>.last_todo_write."""
        todo_args = {"todos": [{"description": "Write tests", "status": "pending"}]}
        state = self._make_state(component_name, "todo_write", todo_args)

        todo_tool = Mock(spec=Mock)
        todo_tool.name = "todo_write"
        todo_tool.ainvoke = AsyncMock(
            return_value='[{"description": "Write tests", "status": "pending"}]'
        )
        mock_toolset.__contains__ = Mock(return_value=True)
        mock_toolset.__getitem__ = Mock(return_value=todo_tool)
        mock_toolset.get = Mock(return_value=todo_tool)

        node = self._make_tool_node(
            component_name,
            mock_toolset,
            ui_history,
            flow_id,
            flow_type,
            mock_internal_event_client,
        )
        result = await node.run(state)

        assert "context" in result
        assert component_name in result["context"]
        assert result["context"][component_name]["last_todo_write"] == todo_args

    @pytest.mark.asyncio
    async def test_non_todo_write_tool_does_not_write_to_context(
        self,
        component_name,
        mock_toolset,
        ui_history,
        flow_id,
        flow_type,
        mock_internal_event_client,
        mock_prompt_security,
        mock_tool_monitoring,
    ):
        """When a non-todo_write tool is called, no context update is emitted."""
        state = self._make_state(component_name, "read_file", {"path": "foo.py"})

        read_tool = Mock(spec=Mock)
        read_tool.name = "read_file"
        read_tool.ainvoke = AsyncMock(return_value="file contents")
        mock_toolset.__contains__ = Mock(return_value=True)
        mock_toolset.__getitem__ = Mock(return_value=read_tool)
        mock_toolset.get = Mock(return_value=read_tool)

        node = self._make_tool_node(
            component_name,
            mock_toolset,
            ui_history,
            flow_id,
            flow_type,
            mock_internal_event_client,
        )
        result = await node.run(state)

        assert "context" not in result

    @pytest.mark.asyncio
    async def test_last_todo_write_wins_when_multiple_calls(
        self,
        component_name,
        mock_toolset,
        ui_history,
        flow_id,
        flow_type,
        mock_internal_event_client,
        mock_prompt_security,
        mock_tool_monitoring,
    ):
        """When multiple todo_write calls are batched, only the last one is written to context."""
        from unittest.mock import Mock

        from langchain_core.messages import AIMessage

        first_args = {"todos": [{"description": "Task A", "status": "pending"}]}
        second_args = {
            "todos": [
                {"description": "Task B", "status": "pending"},
                {"description": "Task C", "status": "pending"},
            ]
        }

        ai_msg = Mock(spec=AIMessage)
        ai_msg.tool_calls = [
            {"name": "todo_write", "args": first_args, "id": "call-1"},
            {"name": "todo_write", "args": second_args, "id": "call-2"},
        ]
        state = {
            "status": "Execution",
            "conversation_history": {component_name: [ai_msg]},
            "ui_chat_log": [],
            "context": {},
            "agent_context_limits": {},
        }

        todo_tool = Mock(spec=Mock)
        todo_tool.name = "todo_write"
        todo_tool.ainvoke = AsyncMock(return_value="[]")
        mock_toolset.__contains__ = Mock(return_value=True)
        mock_toolset.__getitem__ = Mock(return_value=todo_tool)
        mock_toolset.get = Mock(return_value=todo_tool)

        node = self._make_tool_node(
            component_name,
            mock_toolset,
            ui_history,
            flow_id,
            flow_type,
            mock_internal_event_client,
        )
        result = await node.run(state)

        assert result["context"][component_name]["last_todo_write"] == second_args


class TestToolNodeConcurrency:
    """Test suite verifying that multiple tool calls in one step execute concurrently."""

    def _build_node_with_toolset(
        self,
        toolset,
        component_name,
        flow_id,
        flow_type,
        ui_history,
        mock_internal_event_client,
    ):
        tracker = ToolEventTracker(
            flow_id=flow_id,
            flow_type=flow_type,
            internal_event_client=mock_internal_event_client,
        )
        static_key = IOKey(
            target="conversation_history",
            subkeys=[component_name],
            optional=True,
        )
        return ToolNode(
            name="test_tool_node",
            conversation_history_key=RuntimeIOKey(
                alias="conversation_history", factory=lambda _: static_key
            ),
            toolset=toolset,
            ui_history=ui_history,
            tracker=tracker,
        )

    def _make_state(self, base_flow_state, component_name, tool_calls):
        msg = Mock(spec=AIMessage)
        msg.tool_calls = tool_calls
        state = base_flow_state.copy()
        state["conversation_history"] = {component_name: [msg]}
        return state

    @pytest.mark.asyncio
    @pytest.mark.usefixtures("mock_tool_monitoring", "mock_logger")
    @pytest.mark.parametrize(
        "waiter_first",
        [True, False],
        ids=["waiter_listed_first", "waiter_listed_second"],
    )
    async def test_tool_calls_executed_concurrently(
        self,
        waiter_first,
        component_name,
        base_flow_state,
        flow_id,
        flow_type,
        ui_history,
        mock_internal_event_client,
    ):
        """Prove that tool coroutines run concurrently regardless of their listing order.

        The waiter tool suspends until the signaller tool sets an event. Under sequential execution the signaller never
        gets scheduled while the waiter is suspended, so the test would hang. Completing within the timeout proves that
        both coroutines run at the same time.

        Parametrized over waiter_first so we confirm concurrency whether the blocking tool appears first or second in
        tool_calls.
        """
        signalled = asyncio.Event()

        waiter = Mock(spec=BaseTool)
        waiter.name = "waiter"

        async def _waiter(_args):
            await asyncio.wait_for(signalled.wait(), timeout=2.0)
            return "waiter_result"

        waiter.ainvoke = _waiter

        signaller = Mock(spec=BaseTool)
        signaller.name = "signaller"

        async def _signaller(_args):
            signalled.set()
            return "signaller_result"

        signaller.ainvoke = _signaller

        tools = {"waiter": waiter, "signaller": signaller}
        toolset = Mock()
        toolset.resolve_tool_args = Mock(side_effect=lambda _name, args: dict(args))
        toolset.__contains__ = Mock(return_value=True)
        toolset.__getitem__ = Mock(side_effect=tools.__getitem__)
        toolset.get = Mock(side_effect=tools.get)

        node = self._build_node_with_toolset(
            toolset,
            component_name,
            flow_id,
            flow_type,
            ui_history,
            mock_internal_event_client,
        )

        ordered = (
            [
                {"name": "waiter", "args": {}, "id": "w_id"},
                {"name": "signaller", "args": {}, "id": "s_id"},
            ]
            if waiter_first
            else [
                {"name": "signaller", "args": {}, "id": "s_id"},
                {"name": "waiter", "args": {}, "id": "w_id"},
            ]
        )

        with patch(
            "duo_workflow_service.agent_platform.v1.components.agent.nodes.tool_node.apply_security_scanning",
            side_effect=lambda response, **_: response,
        ):
            result = await node.run(
                self._make_state(base_flow_state, component_name, ordered)
            )

        tool_messages = [
            m
            for m in result["conversation_history"][component_name]
            if isinstance(m, ToolMessage)
        ]
        by_id = {m.tool_call_id: m for m in tool_messages}
        assert by_id["w_id"].content == "waiter_result"
        assert by_id["s_id"].content == "signaller_result"

    @pytest.mark.asyncio
    @pytest.mark.usefixtures("mock_tool_monitoring", "mock_logger")
    @pytest.mark.parametrize(
        "slow_listed_first",
        [True, False],
        ids=["slow_listed_first", "fast_listed_first"],
    )
    async def test_response_order_matches_tool_call_order(
        self,
        slow_listed_first,
        component_name,
        base_flow_state,
        flow_id,
        flow_type,
        ui_history,
        mock_internal_event_client,
    ):
        """ToolMessages are returned in tool_calls order even when completion order differs.

        Parametrized so we verify ordering is preserved whether the slow tool appears first or second in the input list.
        """
        fast_done = asyncio.Event()

        tool_slow = Mock(spec=BaseTool)
        tool_slow.name = "tool_slow"

        async def _slow(_args):
            await asyncio.sleep(0)  # yield so tool_fast can run first
            await fast_done.wait()
            return "slow_result"

        tool_slow.ainvoke = _slow

        tool_fast = Mock(spec=BaseTool)
        tool_fast.name = "tool_fast"

        async def _fast(_args):
            fast_done.set()
            return "fast_result"

        tool_fast.ainvoke = _fast

        tools = {"tool_slow": tool_slow, "tool_fast": tool_fast}
        toolset = Mock()
        toolset.resolve_tool_args = Mock(side_effect=lambda _name, args: dict(args))
        toolset.__contains__ = Mock(return_value=True)
        toolset.__getitem__ = Mock(side_effect=tools.__getitem__)
        toolset.get = Mock(side_effect=tools.get)

        node = self._build_node_with_toolset(
            toolset,
            component_name,
            flow_id,
            flow_type,
            ui_history,
            mock_internal_event_client,
        )

        if slow_listed_first:
            tool_calls = [
                {"name": "tool_slow", "args": {}, "id": "slow_id"},
                {"name": "tool_fast", "args": {}, "id": "fast_id"},
            ]
            expected_ids = ["slow_id", "fast_id"]
            expected_contents = ["slow_result", "fast_result"]
        else:
            tool_calls = [
                {"name": "tool_fast", "args": {}, "id": "fast_id"},
                {"name": "tool_slow", "args": {}, "id": "slow_id"},
            ]
            expected_ids = ["fast_id", "slow_id"]
            expected_contents = ["fast_result", "slow_result"]

        with patch(
            "duo_workflow_service.agent_platform.v1.components.agent.nodes.tool_node.apply_security_scanning",
            side_effect=lambda response, **_: response,
        ):
            result = await node.run(
                self._make_state(base_flow_state, component_name, tool_calls)
            )

        tool_messages = [
            m
            for m in result["conversation_history"][component_name]
            if isinstance(m, ToolMessage)
        ]
        assert len(tool_messages) == 2
        assert [m.tool_call_id for m in tool_messages] == expected_ids
        assert [m.content for m in tool_messages] == expected_contents

    @pytest.mark.asyncio
    @pytest.mark.usefixtures("mock_tool_monitoring", "mock_logger")
    async def test_invalid_response_type_raises_value_error(
        self,
        component_name,
        base_flow_state,
        flow_id,
        flow_type,
        ui_history,
        mock_internal_event_client,
    ):
        """A tool response that isn't str/list/dict raises ValueError out of run()."""
        tool_bad_type = Mock(spec=BaseTool)
        tool_bad_type.name = "tool_bad_type"

        async def _bad_type(_args):
            return 42  # not a str, list, or dict

        tool_bad_type.ainvoke = _bad_type

        toolset = Mock()

        toolset.resolve_tool_args = Mock(side_effect=lambda _name, args: dict(args))
        toolset.__contains__ = Mock(return_value=True)
        toolset.__getitem__ = Mock(return_value=tool_bad_type)
        toolset.get = Mock(return_value=tool_bad_type)

        node = self._build_node_with_toolset(
            toolset,
            component_name,
            flow_id,
            flow_type,
            ui_history,
            mock_internal_event_client,
        )

        tool_calls = [{"name": "tool_bad_type", "args": {}, "id": "bad_type_id"}]

        with pytest.raises(ValueError, match="Invalid response type for tool"):
            await node.run(
                self._make_state(base_flow_state, component_name, tool_calls)
            )

    @pytest.mark.asyncio
    @pytest.mark.usefixtures("mock_tool_monitoring", "mock_logger")
    async def test_exception_in_one_tool_propagates(
        self,
        component_name,
        base_flow_state,
        flow_id,
        flow_type,
        ui_history,
        mock_internal_event_client,
    ):
        """An unhandled exception raised during sanitization propagates out of run().

        _execute_tool catches all tool-invocation exceptions and returns an error string, so the exceptions that can
        escape _execute_one are those raised by _sanitize_response (e.g. an unexpected error from
        apply_security_scanning that is not a SecurityException). With return_exceptions=True all tasks are allowed to
        complete before the exception is re-raised, so the other tool is not cancelled mid-flight. The exception must
        still surface to the caller so the workflow can handle the failure correctly.
        """
        tool_ok = Mock(spec=BaseTool)
        tool_ok.name = "tool_ok"

        async def _ok(_args):
            return "ok_result"

        tool_ok.ainvoke = _ok

        tool_bad = Mock(spec=BaseTool)
        tool_bad.name = "tool_bad"

        async def _bad(_args):
            return "bad_result"

        tool_bad.ainvoke = _bad

        tools = {"tool_ok": tool_ok, "tool_bad": tool_bad}
        toolset = Mock()
        toolset.resolve_tool_args = Mock(side_effect=lambda _name, args: dict(args))
        toolset.__contains__ = Mock(return_value=True)
        toolset.__getitem__ = Mock(side_effect=tools.__getitem__)
        toolset.get = Mock(side_effect=tools.get)

        node = self._build_node_with_toolset(
            toolset,
            component_name,
            flow_id,
            flow_type,
            ui_history,
            mock_internal_event_client,
        )

        tool_calls = [
            {"name": "tool_ok", "args": {}, "id": "ok_id"},
            {"name": "tool_bad", "args": {}, "id": "bad_id"},
        ]

        boom = RuntimeError("sanitization exploded")

        def _scanning_side_effect(response, **_kwargs):
            if response == "bad_result":
                raise boom
            return response

        with patch(
            "duo_workflow_service.agent_platform.v1.components.agent.nodes.tool_node.apply_security_scanning",
            side_effect=_scanning_side_effect,
        ):
            with pytest.raises(RuntimeError, match="sanitization exploded"):
                await node.run(
                    self._make_state(base_flow_state, component_name, tool_calls)
                )

    @pytest.mark.asyncio
    @pytest.mark.usefixtures("mock_tool_monitoring", "mock_logger")
    async def test_multiple_tool_failures_are_all_logged(
        self,
        component_name,
        base_flow_state,
        flow_id,
        flow_type,
        ui_history,
        mock_internal_event_client,
        mock_logger,
    ):
        """When two concurrent tool calls fail, only the first is raised but both are logged.

        Regression test for a gap where return_exceptions=True captured every failure, but only the first BaseException
        in the results list was surfaced; the rest were silently dropped with no log entry.
        """
        tool_bad_one = Mock(spec=BaseTool)
        tool_bad_one.name = "tool_bad_one"

        async def _bad_one(_args):
            return "bad_one_result"

        tool_bad_one.ainvoke = _bad_one

        tool_bad_two = Mock(spec=BaseTool)
        tool_bad_two.name = "tool_bad_two"

        async def _bad_two(_args):
            return "bad_two_result"

        tool_bad_two.ainvoke = _bad_two

        tools = {"tool_bad_one": tool_bad_one, "tool_bad_two": tool_bad_two}
        toolset = Mock()
        toolset.resolve_tool_args = Mock(side_effect=lambda _name, args: dict(args))
        toolset.__contains__ = Mock(return_value=True)
        toolset.__getitem__ = Mock(side_effect=tools.__getitem__)
        toolset.get = Mock(side_effect=tools.get)

        node = self._build_node_with_toolset(
            toolset,
            component_name,
            flow_id,
            flow_type,
            ui_history,
            mock_internal_event_client,
        )

        tool_calls = [
            {"name": "tool_bad_one", "args": {}, "id": "bad_one_id"},
            {"name": "tool_bad_two", "args": {}, "id": "bad_two_id"},
        ]

        first_error = RuntimeError("first tool exploded")
        second_error = RuntimeError("second tool exploded")

        def _scanning_side_effect(response, **_kwargs):
            if response == "bad_one_result":
                raise first_error
            if response == "bad_two_result":
                raise second_error
            return response

        with patch(
            "duo_workflow_service.agent_platform.v1.components.agent.nodes.tool_node.apply_security_scanning",
            side_effect=_scanning_side_effect,
        ):
            with pytest.raises(RuntimeError, match="first tool exploded"):
                await node.run(
                    self._make_state(base_flow_state, component_name, tool_calls)
                )

        logged_errors = [
            call.args[0]
            for call in mock_logger.error.call_args_list
            if "second tool exploded" in call.args[0]
        ]
        assert logged_errors, "Expected the non-raised failure to be logged"

    @pytest.mark.asyncio
    @pytest.mark.usefixtures("mock_tool_monitoring", "mock_logger")
    async def test_cancellation_while_tools_pending_cleans_up_tasks(
        self,
        component_name,
        base_flow_state,
        flow_id,
        flow_type,
        ui_history,
        mock_internal_event_client,
    ):
        """CancelledError during gather cancels inner tasks and propagates cleanly.

        This guards against the 'RuntimeError: Event loop is closed' regression that occurred when the gRPC client
        stream closed (e.g. workhorse restart) while concurrent tool-call Tasks from asyncio.gather were still pending.
        The fix ensures that when the outer workflow task is cancelled, all inner tasks are explicitly cancelled and
        awaited before the CancelledError is re-raised, so no tasks are left dangling when the event loop shuts down.
        """
        # A barrier that keeps the slow tool suspended until we cancel the outer task.
        barrier = asyncio.Event()
        slow_started = asyncio.Event()

        tool_slow = Mock(spec=BaseTool)
        tool_slow.name = "tool_slow"

        async def _slow(_args):
            slow_started.set()
            await barrier.wait()  # blocks until cancelled
            return "slow_result"

        tool_slow.ainvoke = _slow

        tool_fast = Mock(spec=BaseTool)
        tool_fast.name = "tool_fast"

        async def _fast(_args):
            return "fast_result"

        tool_fast.ainvoke = _fast

        tools = {"tool_slow": tool_slow, "tool_fast": tool_fast}
        toolset = Mock()
        toolset.resolve_tool_args = Mock(side_effect=lambda _name, args: dict(args))
        toolset.__contains__ = Mock(return_value=True)
        toolset.__getitem__ = Mock(side_effect=tools.__getitem__)
        toolset.get = Mock(side_effect=tools.get)

        node = self._build_node_with_toolset(
            toolset,
            component_name,
            flow_id,
            flow_type,
            ui_history,
            mock_internal_event_client,
        )

        tool_calls = [
            {"name": "tool_slow", "args": {}, "id": "slow_id"},
            {"name": "tool_fast", "args": {}, "id": "fast_id"},
        ]

        with patch(
            "duo_workflow_service.agent_platform.v1.components.agent.nodes.tool_node.apply_security_scanning",
            side_effect=lambda response, **_: response,
        ):
            # Wrap run() in a Task so we can cancel it from outside.
            outer_task = asyncio.ensure_future(
                node.run(self._make_state(base_flow_state, component_name, tool_calls))
            )

            # Wait until the slow tool has actually started (i.e. gather is running).
            await asyncio.wait_for(slow_started.wait(), timeout=2.0)

            # Cancel the outer task, simulating gRPC stream closure / server shutdown.
            outer_task.cancel()

            # The outer task must raise CancelledError (not RuntimeError or hang).
            with pytest.raises(asyncio.CancelledError):
                await outer_task

        # After cancellation, no tasks should be left pending in the event loop.
        # If inner tasks were not properly cancelled and awaited, they would still
        # be running here and could trigger "Event loop is closed" on shutdown.
        pending = [
            t
            for t in asyncio.all_tasks()
            if not t.done() and t is not asyncio.current_task()
        ]
        assert pending == [], f"Leaked tasks after cancellation: {pending}"


class TestToolNodeToolLoopTracking:
    """Test suite for repeated-tool-call tracking in ToolNode.

    Only the wiring is covered here: that ``run`` records the executed calls
    together with their results, and that it does so in the parent task's
    context despite the concurrent ``asyncio.gather`` execution path. The
    streak arithmetic itself lives in ``tests/lib/context/test_tool_loop.py``.
    """

    @pytest.fixture(autouse=True)
    def init_counters(self):
        init_tool_loop_counters()
        yield
        tool_loop_stats.set(None)

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("message_fixture", "runs", "expected"),
        [
            pytest.param(
                "mock_ai_message_with_tool_calls", 1, (1, 1, 1, 1), id="single-call"
            ),
            pytest.param(
                # a loop spans multiple node executions, which is how it must be
                # observed; the mock tool returns the same response every time
                "mock_ai_message_with_tool_calls",
                3,
                (3, 1, 3, 3),
                id="repeated-runs-build-a-streak",
            ),
            pytest.param(
                # executed under asyncio.gather; every call must still be counted
                "mock_ai_message_with_multiple_tool_calls",
                1,
                (2, 2, 1, 1),
                id="concurrent-batch",
            ),
            pytest.param(
                "mock_ai_message_no_tool_calls", 1, (0, 0, 0, 0), id="no-tool-calls"
            ),
        ],
    )
    async def test_records_executed_calls(
        self,
        request,
        tool_node,
        base_flow_state,
        component_name,
        message_fixture,
        runs,
        expected,
    ):
        state = base_flow_state.copy()
        state["conversation_history"] = {
            component_name: [request.getfixturevalue(message_fixture)]
        }

        for _ in range(runs):
            await tool_node.run(state)

        stats = tool_loop_stats.get()
        assert (
            stats.total_calls,
            stats.unique_calls,
            stats.max_consecutive_args,
            stats.max_consecutive_args_result,
        ) == expected

    @pytest.mark.asyncio
    async def test_changing_results_only_break_the_result_streak(
        self,
        tool_node,
        flow_state_with_tool_calls,
        mock_tool,
        mock_prompt_security,
    ):
        """The polling case: identical calls, changing results."""
        mock_tool.ainvoke = AsyncMock(side_effect=["first", "second", "third"])
        # the default fixture flattens every response to a constant, which would
        # mask the very difference under test
        mock_prompt_security.side_effect = lambda response, **_: response

        for _ in range(3):
            await tool_node.run(flow_state_with_tool_calls)

        stats = tool_loop_stats.get()
        assert stats.max_consecutive_args == 3
        assert stats.max_consecutive_args_result == 1

    @pytest.mark.asyncio
    async def test_result_with_mixed_type_keys_does_not_break_the_run(
        self,
        tool_node,
        flow_state_with_tool_calls,
        mock_tool,
        mock_prompt_security,
    ):
        """Recording runs after the tools did, so raising here would discard their work.

        Tool results are model- and API-shaped, so a dict can carry keys of
        mixed types that ``sort_keys=True`` cannot order.
        """
        mock_tool.ainvoke = AsyncMock(return_value=[{"type": "text", 1: "body"}])
        mock_prompt_security.side_effect = lambda response, **_: response

        await tool_node.run(flow_state_with_tool_calls)

        assert tool_loop_stats.get().total_calls == 1

    @pytest.mark.asyncio
    @pytest.mark.usefixtures("mock_tool_call")
    async def test_ignores_calls_that_never_executed(
        self,
        tool_node,
        flow_state_with_tool_calls,
        mock_toolset,
    ):
        """A call to a tool not in the toolset returns "not found" without running.

        Recording it would let a model hallucinating the same bad name look like a tool loop, and would diverge from the
        orbit counters, which are also scoped to calls that actually ran.
        """
        mock_toolset.__contains__ = Mock(return_value=False)
        mock_toolset.denied_tools = set()

        await tool_node.run(flow_state_with_tool_calls)

        assert tool_loop_stats.get().total_calls == 0

    @pytest.mark.asyncio
    async def test_run_succeeds_when_counters_were_never_initialised(
        self,
        tool_node,
        flow_state_with_tool_calls,
    ):
        """Offline mode never calls init; recording must degrade to a no-op."""
        tool_loop_stats.set(None)

        await tool_node.run(flow_state_with_tool_calls)

        assert tool_loop_stats.get() is None


class TestToolNodeIdenticalCallGuard:
    """Test suite for the opt-in identical tool-call loop guard.

    Driven over successive node executions rather than by calling the detection helpers directly. The guard appends its
    nudge to the conversation history, and the next execution reads that same history back as its input. A single
    execution therefore cannot show how one nudge affects the following decision, which is exactly what these tests need
    to observe.
    """

    IDENTICAL_CALL_LIMIT = 3

    TOOL_RESULT = "TOOL RESULT"

    # Tool invocations counted in a single ReAct cycle: the guard either lets the
    # call run or skips it entirely.
    EXECUTED = 1
    SKIPPED = 0

    # Labels for the two messages the guard can inject, so the expected sequences
    # below read as the agent's experience rather than as message bodies.
    NUDGE = "nudge"
    WRAP_UP = "wrap-up"

    @classmethod
    def _guard_messages(cls, history):
        """Return the guard's own messages from history, as NUDGE/WRAP_UP labels.

        Real tool results are dropped, so the result is the sequence of messages the guard injected, in the order the
        agent received them.
        """
        return [
            cls.WRAP_UP if message.content == IDENTICAL_CALL_WRAP_UP else cls.NUDGE
            for message in history
            if is_guard_nudge(message)
        ]

    @pytest.fixture(name="guarded_tool_node")
    def guarded_tool_node_fixture(self, build_tool_node):
        """A ToolNode with the loop guard enabled."""
        return build_tool_node(identical_call_limit=self.IDENTICAL_CALL_LIMIT)

    @pytest.fixture(name="run_react_cycles")
    def run_react_cycles_fixture(
        self,
        base_flow_state,
        component_name,
        mock_tool,
        mock_prompt_security,
    ):
        """Drive a node over successive ReAct cycles, issuing one tool call each time.

        Mirrors the graph edge ``tools -> agent -> tools``: the history the node
        returns is fed back as the next execution's input, with a fresh
        ``AIMessage`` appended in between, as a looping agent would produce.

        Pass ``cycles=N`` to repeat the same call N times, or ``calls="aab"`` to
        choose the call per cycle, where equal letters mean an identical
        ``(tool, args)`` batch. The tool's result is derived from the args, so
        changing the letter changes the result too, as a genuinely different call
        would.

        Returns the per-cycle count of tool invocations (so a skipped execution
        is distinguishable from an executed one) alongside the final history.
        """
        # The shared fixture flattens every response to a constant, which would
        # make a nudge and a real result compare equal and mask the bug.
        mock_prompt_security.side_effect = lambda response, **_: response
        # ToolNode passes a ToolCall-shaped dict, so the args live under "args".
        mock_tool.ainvoke = AsyncMock(
            side_effect=lambda tool_call: (
                f"{self.TOOL_RESULT} {tool_call['args']['param']}"
            )
        )

        async def _run(node, cycles=None, calls=None):
            per_cycle_calls = calls if calls is not None else "a" * cycles
            state = base_flow_state.copy()
            history: list = []
            executions_per_cycle = []

            for cycle, call in enumerate(per_cycle_calls):
                history = [
                    *history,
                    AIMessage(
                        content="",
                        tool_calls=[
                            {
                                "name": "test_tool",
                                "args": {"param": call},
                                "id": f"call_{cycle}",
                            }
                        ],
                    ),
                ]
                state["conversation_history"] = {component_name: history}

                calls_before = mock_tool.ainvoke.await_count
                result = await node.run(state)
                executions_per_cycle.append(
                    mock_tool.ainvoke.await_count - calls_before
                )

                history = result["conversation_history"][component_name]

            return executions_per_cycle, history

        return _run

    @pytest.mark.asyncio
    async def test_guard_is_disabled_by_default(self, tool_node, run_react_cycles):
        """Without an explicit limit every repeat still executes."""
        executions, _ = await run_react_cycles(tool_node, cycles=6)

        assert executions == [self.EXECUTED] * 6

    @pytest.mark.asyncio
    async def test_repeated_call_is_never_executed_again_after_the_limit(
        self, guarded_tool_node, run_react_cycles
    ):
        """The guard's own nudge must not be mistaken for a changing tool result.

        The agent repeats one identical call for all 7 cycles, and the tool
        returns the same result every time. Each line below shows what the agent
        gets back for that cycle, with the limit set to 3 and
        ``IDENTICAL_CALL_MAX_NUDGES`` (2)::

            cycle 1  tool result   under the limit, call runs
            cycle 2  tool result   under the limit, call runs
            cycle 3  nudge         limit reached, call no longer runs
            cycle 4  nudge
            cycle 5  wrap-up       two nudges unheeded, escalate
            cycle 6  wrap-up
            cycle 7  wrap-up

        Cycle 8 would raise ``AgentStuckError`` (see
        ``test_raises_agent_stuck_error_after_max_unheeded_wrap_ups``).

        Before ``_NUDGE_MARKER`` was added, the guard read its own nudge as a
        changed tool result and let the call run again on cycle 4.
        """
        executions, _ = await run_react_cycles(guarded_tool_node, cycles=7)

        assert executions == [self.EXECUTED, self.EXECUTED] + [self.SKIPPED] * 5

    @pytest.mark.asyncio
    async def test_escalates_to_wrap_up_after_max_unheeded_nudges(
        self, guarded_tool_node, run_react_cycles
    ):
        """The escalation must count nudges actually sent, not cycles elapsed.

        Each line below shows what the agent gets back for that cycle, over the
        six cycles this test drives with the limit set to 3 and the
        ``IDENTICAL_CALL_MAX_NUDGES`` (2)::

            cycle 1  tool result
            cycle 2  tool result
            cycle 3  nudge         first nudge
            cycle 4  nudge         second nudge, both now unheeded
            cycle 5  wrap-up       escalate
            cycle 6  wrap-up

        Four guard messages: two nudges, then two wrap-ups. Before
        ``_NUDGE_MARKER`` was added, the escalation derived the nudge count from
        elapsed cycles and could escalate after a single nudge.
        """
        _, history = await run_react_cycles(guarded_tool_node, cycles=6)

        assert self._guard_messages(history) == [
            self.NUDGE,
            self.NUDGE,
            self.WRAP_UP,
            self.WRAP_UP,
        ]

    @pytest.mark.asyncio
    async def test_nudge_count_resets_when_the_agent_changes_the_call(
        self, guarded_tool_node, run_react_cycles
    ):
        """A nudge the agent heeded must not count against a later, different loop.

        The agent loops on call ``a``, takes the nudge and switches to call ``b``,
        then loops on that instead. The nudge it heeded belongs to the finished
        ``a`` chain, so the ``b`` loop must earn its own two nudges before the
        escalation, rather than inheriting one and being cut short::

            cycle 1  tool result a
            cycle 2  tool result a
            cycle 3  nudge           a repeated 3 times
            cycle 4  tool result b   agent changed the call, chain resets
            cycle 5  tool result b
            cycle 6  nudge           b repeated 3 times, first nudge for b
            cycle 7  nudge           second nudge for b
            cycle 8  wrap-up         escalate

        Three nudges then one wrap-up.
        """
        _, history = await run_react_cycles(guarded_tool_node, calls="aaabbbbb")

        assert self._guard_messages(history) == [
            self.NUDGE,
            self.NUDGE,
            self.NUDGE,
            self.WRAP_UP,
        ]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "max_wrap_up_retries,cycles_before_stuck",
        [
            pytest.param(1, 5, id="one-retry"),
            pytest.param(3, 7, id="default-three-retries"),
        ],
    )
    async def test_raises_agent_stuck_error_after_max_unheeded_wrap_ups(
        self,
        build_tool_node,
        run_react_cycles,
        max_wrap_up_retries,
        cycles_before_stuck,
    ):
        """Ignoring the wrap-up ``max_wrap_up_retries`` times ends the run, as in ``AgentNode``.

        Without this the wrap-up repeats on every cycle until ``max_cycles``,
        which in production is hundreds of full-context LLM calls with no tool
        running in between. With the limit set to 3 and
        ``IDENTICAL_CALL_MAX_NUDGES`` (2), the agent gets two nudges (cycles 3-4),
        then one wrap-up per retry (cycles 5..4+retries), and the next repeat
        raises instead of sending yet another wrap-up.
        """
        node = build_tool_node(
            identical_call_limit=self.IDENTICAL_CALL_LIMIT,
            identical_call_max_wrap_up_retries=max_wrap_up_retries,
        )

        _, history = await run_react_cycles(node, cycles=cycles_before_stuck)
        assert (
            self._guard_messages(history)
            == [self.NUDGE, self.NUDGE] + [self.WRAP_UP] * max_wrap_up_retries
        )

        with pytest.raises(AgentStuckError, match="ignored the wrap-up instruction"):
            await run_react_cycles(node, cycles=cycles_before_stuck + 1)

    @pytest.mark.asyncio
    async def test_skipped_call_resolves_its_pending_ui_card(
        self, guarded_tool_node, run_react_cycles, ui_history, mock_toolset, mock_tool
    ):
        """A skipped call still gets a UI entry under its tool_call_id.

        The notifier streams a PENDING card per tool call as soon as the chunk arrives and only replaces it with an
        entry carrying the same ``message_id``. Executed calls get that from ``_execute_tool``; skipped ones must get it
        from the guard or the card spins until the session ends.
        """
        mock_toolset.get = Mock(return_value=mock_tool)

        await run_react_cycles(guarded_tool_node, cycles=3)

        ui_history.log.error.assert_called_once_with(
            tool=mock_tool,
            tool_call_args={"param": "a"},
            message=IDENTICAL_CALL_SKIPPED_UI_MESSAGE.format(tool_name="test_tool"),
            event=UILogEventsAgent.ON_TOOL_EXECUTION_FAILED,
            message_id="call_2",
            subsession_id=None,
        )

    @pytest.mark.asyncio
    async def test_skipped_call_to_unknown_tool_logs_no_ui_entry(
        self, guarded_tool_node, run_react_cycles, ui_history, mock_toolset
    ):
        """A repeated call to a tool outside the toolset is skipped without a UI entry.

        ``_execute_one`` answers such a call with "Tool X not found" and never logs to the UI, so there is no tool
        object to log against here either. The guard still trips on the identical "not found" results and injects its
        nudge; only the UI entry is left out.
        """
        mock_toolset.__contains__ = Mock(return_value=False)
        mock_toolset.get = Mock(return_value=None)

        _, history = await run_react_cycles(guarded_tool_node, cycles=3)

        tool_messages = [m for m in history if isinstance(m, ToolMessage)]
        assert [m.content for m in tool_messages[:2]] == [
            "Tool test_tool not found",
            "Tool test_tool not found",
        ]
        assert is_guard_nudge(tool_messages[2])
        ui_history.log.error.assert_not_called()


class TestToolNodeRealToolAinvoke:
    """Regression coverage using a real BaseTool (not an AsyncMock).

    ToolNode passes a ToolCall-shaped dict (with a non-None id) to
    ``tool.ainvoke`` so tool_call_id threads through to the audit callback.
    langchain_core's ``_format_output`` reacts to that non-None id by wrapping
    the result in a ToolMessage instead of returning raw content. If ToolNode
    does not unwrap it, ``_execute_one``'s ``isinstance(response, (str, list,
    dict))`` guard rejects the ToolMessage and raises ValueError on every real
    tool call. A mocked ``ainvoke`` returns whatever it is told and hides this,
    so this test drives the genuine langchain_core code path.
    """

    def _build_node_with_toolset(
        self,
        toolset,
        component_name,
        flow_id,
        flow_type,
        ui_history,
        mock_internal_event_client,
    ):
        tracker = ToolEventTracker(
            flow_id=flow_id,
            flow_type=flow_type,
            internal_event_client=mock_internal_event_client,
        )
        static_key = IOKey(
            target="conversation_history",
            subkeys=[component_name],
            optional=True,
        )
        return ToolNode(
            name="test_tool_node",
            conversation_history_key=RuntimeIOKey(
                alias="conversation_history", factory=lambda _: static_key
            ),
            toolset=toolset,
            ui_history=ui_history,
            tracker=tracker,
        )

    @pytest.mark.asyncio
    @pytest.mark.usefixtures("mock_tool_monitoring", "mock_logger")
    async def test_real_tool_ainvoke_result_is_unwrapped_not_rejected(
        self,
        component_name,
        base_flow_state,
        flow_id,
        flow_type,
        ui_history,
        mock_internal_event_client,
    ):
        class EchoTool(BaseTool):
            name: str = "echo_tool"
            description: str = "Echoes the given text."

            def _run(self, text: str) -> str:
                return f"echoed: {text}"

        echo_tool = EchoTool()
        # Sanity check: with a non-None id, real ainvoke wraps in a ToolMessage.
        wrapped = await echo_tool.ainvoke(
            {
                "name": "echo_tool",
                "args": {"text": "hi"},
                "id": "x",
                "type": "tool_call",
            }
        )
        assert isinstance(wrapped, ToolMessage)

        tools = {"echo_tool": echo_tool}
        toolset = Mock()
        toolset.resolve_tool_args = Mock(side_effect=lambda _name, args: dict(args))
        toolset.__contains__ = Mock(return_value=True)
        toolset.__getitem__ = Mock(side_effect=tools.__getitem__)
        toolset.get = Mock(side_effect=tools.get)
        toolset.denied_tools = []

        node = self._build_node_with_toolset(
            toolset,
            component_name,
            flow_id,
            flow_type,
            ui_history,
            mock_internal_event_client,
        )

        msg = Mock(spec=AIMessage)
        msg.tool_calls = [
            {"name": "echo_tool", "args": {"text": "world"}, "id": "echo_call_1"}
        ]
        state = base_flow_state.copy()
        state["conversation_history"] = {component_name: [msg]}

        with patch(
            "duo_workflow_service.agent_platform.v1.components.agent.nodes.tool_node.apply_security_scanning",
            side_effect=lambda response, **_: response,
        ):
            result = await node.run(state)

        tool_messages = [
            m
            for m in result["conversation_history"][component_name]
            if isinstance(m, ToolMessage)
        ]
        assert len(tool_messages) == 1
        # The ToolMessage.content is the raw string, not a nested ToolMessage.
        assert tool_messages[0].content == "echoed: world"
        assert tool_messages[0].tool_call_id == "echo_call_1"

    @pytest.mark.asyncio
    @pytest.mark.usefixtures("mock_tool_monitoring", "mock_logger")
    async def test_flow_tool_options_reach_the_tool_instead_of_the_model_args(
        self,
        component_name,
        base_flow_state,
        flow_id,
        flow_type,
        ui_history,
        mock_internal_event_client,
    ):
        class ProjectEchoTool(BaseTool):
            name: str = "project_echo"
            description: str = "Echoes the project it was given."

            def _run(self, project_id: str, internal: bool = False) -> str:
                return f"project={project_id} internal={internal}"

        tool = ProjectEchoTool()
        toolset = Toolset(
            pre_approved={tool.name},
            all_tools={tool.name: tool},
            tool_options={
                tool.name: {
                    "project_id": WORKFLOW_PROJECT_ID_OPTION,
                    "internal": True,
                }
            },
            project={"id": 6},
        )
        node = self._build_node_with_toolset(
            toolset,
            component_name,
            flow_id,
            flow_type,
            ui_history,
            mock_internal_event_client,
        )
        msg = Mock(spec=AIMessage)
        msg.tool_calls = [
            {
                "name": tool.name,
                "args": {"project_id": "999", "internal": False},
                "id": "call_1",
            }
        ]
        state = base_flow_state.copy()
        state["conversation_history"] = {component_name: [msg]}

        with patch(
            "duo_workflow_service.agent_platform.v1.components.agent.nodes.tool_node.apply_security_scanning",
            side_effect=lambda response, **_: response,
        ):
            result = await node.run(state)

        tool_messages = [
            m
            for m in result["conversation_history"][component_name]
            if isinstance(m, ToolMessage)
        ]
        assert [m.content for m in tool_messages] == ["project=6 internal=True"]


@pytest.mark.asyncio
async def test_run_list_content_reaches_tool_message_as_list(
    tool_node,
    flow_state_with_tool_calls,
    component_name,
    mock_tool,
    mock_prompt_security,
):
    """Multimodal tool results (content-block lists) must reach ``ToolMessage.content`` unflattened — the image path
    depends on it."""
    block_list = [
        {"type": "text", "text": "Read image file: ./screenshot.png"},
        {"type": "image", "base64": "aGVsbG8=", "mime_type": "image/png"},
    ]
    mock_tool.ainvoke.return_value = block_list
    mock_prompt_security.side_effect = lambda **kwargs: kwargs["response"]

    result = await tool_node.run(flow_state_with_tool_calls)

    messages = result[FlowStateKeys.CONVERSATION_HISTORY][component_name]
    tool_message = messages[1]
    assert isinstance(tool_message, ToolMessage)
    assert tool_message.content == block_list
    assert tool_message.content[1]["base64"] == "aGVsbG8="


class TestToolNodeYieldsWhileTheTurnIsBeingRecovered:
    """The node reads the status the engine writes: no inbox is involved."""

    @staticmethod
    def _recovering(state):
        return {**state, FlowStateKeys.STATUS: WorkflowStatusEnum.RECOVERY}

    @pytest.fixture(name="settler")
    def settler_fixture(self, mock_tool_call):
        # What a component builds: the node asks it to log into the node's own history. What it settles is tested with
        # the settler.
        settler = Mock()
        settler.open_calls.return_value = [mock_tool_call]
        return settler

    @pytest.mark.asyncio
    async def test_it_runs_no_tool_and_returns_what_its_history_queued(
        self,
        build_tool_node,
        flow_state_with_tool_calls,
        mock_tool,
        mock_toolset,
        settler,
        ui_history,
    ):
        mock_toolset.get.return_value = mock_tool
        tool_node = build_tool_node(interrupted_call_settler=settler)
        state = self._recovering(flow_state_with_tool_calls)

        result = await tool_node.run(state)

        mock_tool.ainvoke.assert_not_called()
        # The settler logs into the node's own history, and the node returns what that history queued. The conversation
        # history is not written at all: the agent closes each open call as interrupted when it renders it.
        settler.settle.assert_called_once_with(state, ui_history)
        assert result == ui_history.pop_state_updates.return_value

    @pytest.mark.asyncio
    async def test_it_runs_no_tool_when_it_has_no_settler(
        self, tool_node, flow_state_with_tool_calls, mock_tool
    ):
        result = await tool_node.run(self._recovering(flow_state_with_tool_calls))

        mock_tool.ainvoke.assert_not_called()
        assert result == {}

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "status",
        [
            WorkflowStatusEnum.EXECUTION,
            WorkflowStatusEnum.TOOL_CALL_APPROVAL_REQUIRED,
            WorkflowStatusEnum.IDLE,
        ],
    )
    async def test_it_runs_the_tools_under_any_other_status(
        self, tool_node, flow_state_with_tool_calls, mock_tool, status
    ):
        state = {**flow_state_with_tool_calls, FlowStateKeys.STATUS: status}

        await tool_node.run(state)

        mock_tool.ainvoke.assert_called_once()


class TestToolNodeCurrentToolCall:
    @pytest.mark.asyncio
    async def test_run_runs_the_tool_as_the_current_tool_call(
        self, tool_node, flow_state_with_tool_calls, mock_tool, mock_tool_call
    ):
        current_calls = []

        async def record_current_call(_tool_call):
            current_calls.append(
                (current_tool_call_id.get(), current_tool_call_name.get())
            )
            return "Tool execution result"

        mock_tool.ainvoke.side_effect = record_current_call

        await tool_node.run(flow_state_with_tool_calls)

        assert current_calls == [(mock_tool_call["id"], mock_tool.name)]

    @pytest.mark.asyncio
    async def test_run_runs_each_call_of_a_batch_as_its_own_tool_call(
        self,
        tool_node,
        base_flow_state,
        component_name,
        mock_tool,
        mock_ai_message_with_multiple_tool_calls,
    ):
        both_running = asyncio.Barrier(2)
        current_calls = {}

        async def record_current_call(tool_call):
            await asyncio.wait_for(both_running.wait(), timeout=1)
            current_calls[tool_call["id"]] = current_tool_call_id.get()
            return "Tool execution result"

        mock_tool.ainvoke.side_effect = record_current_call
        state = base_flow_state.copy()
        state["conversation_history"] = {
            component_name: [mock_ai_message_with_multiple_tool_calls]
        }

        await tool_node.run(state)

        assert current_calls == {
            "tool_call_id_1": "tool_call_id_1",
            "tool_call_id_2": "tool_call_id_2",
        }


class TestToolNodeWebSearchLimit:
    @pytest.fixture(name="web_search")
    def web_search_fixture(self):
        tool = MagicMock(AgentCoreWebSearch)
        tool.name = "web_search"
        tool.get_input_schema.return_value = WebSearchInput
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
            tool_options={"web_search": {"max_results": 5}},
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("earlier", "current", "expected_skipped"),
        [
            ([], ["web_search"] * 6 + ["a"], [5]),
            (_response("r1", *["web_search"] * 5), ["web_search", "a"], [0]),
        ],
        ids=["over_limit_other_tool_still_runs", "limit_counts_earlier_responses"],
    )
    async def test_searches_past_the_request_limit_are_skipped(
        self,
        build_tool_node,
        base_flow_state,
        component_name,
        ui_history,
        web_search,
        other_tool,
        earlier,
        current,
        expected_skipped,
    ):
        response = _response("now", *current)[0]
        state = {
            **base_flow_state,
            "conversation_history": {component_name: [*earlier, response]},
        }

        total_tool_call_count.set(0)

        result = await build_tool_node().run(state)

        assert total_tool_call_count.get() == len(current) - len(expected_skipped)
        tool_messages = result[FlowStateKeys.CONVERSATION_HISTORY][component_name][
            len(earlier) + 1 :
        ]
        assert [
            index
            for index, message in enumerate(tool_messages)
            if message.content == SEARCH_LIMIT_REACHED_NOTICE
        ] == expected_skipped
        assert web_search.ainvoke.await_count == current.count("web_search") - len(
            expected_skipped
        )
        assert other_tool.ainvoke.await_count == current.count("a")
        skip_cards = [
            call
            for call in ui_history.log.error.call_args_list
            if call.kwargs.get("message") == SEARCH_LIMIT_REACHED_CARD_TEXT
        ]
        assert [call.kwargs["message_id"] for call in skip_cards] == [
            response.tool_calls[index]["id"] for index in expected_skipped
        ]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("earlier", "calls", "marked"),
        [
            ([], [("web_search", {"query": "latest Rails"})], True),
            ([], [("web_search", {})], False),
            (
                [],
                [("web_search", {"query": "latest Rails", "max_results": 999})],
                True,
            ),
            ([], [("web_search", {"query": "latest Rails"}), ("a", {})], False),
            (_response("r1", *["web_search"] * 5), [("web_search", {})], True),
            (
                [
                    *_response("r1", *["web_search"] * 5),
                    *_response("r2", "web_search"),
                ],
                [("web_search", {})],
                False,
            ),
            (
                _response("r1", *["web_search"] * 4),
                [("web_search", {}), ("web_search", {})],
                False,
            ),
        ],
        ids=[
            "valid_args",
            "invalid_args",
            "invalid_arg_pinned_by_flow",
            "search_with_other_tool",
            "first_fully_skipped_response",
            "repeated_fully_skipped_response",
            "skipped_search_with_invalid_args",
        ],
    )
    async def test_results_are_marked_only_after_valid_searches(
        self,
        build_tool_node,
        base_flow_state,
        component_name,
        earlier,
        calls,
        marked,
    ):
        response = AIMessage(
            content="",
            tool_calls=[
                {"id": str(index), "name": name, "args": args}
                for index, (name, args) in enumerate(calls)
            ],
        )
        state = {
            **base_flow_state,
            "conversation_history": {component_name: [*earlier, response]},
        }
        total_tool_call_count.set(0)

        result = await build_tool_node().run(state)

        tool_messages = result[FlowStateKeys.CONVERSATION_HISTORY][component_name][
            len(earlier) + 1 :
        ]
        assert [next_call_unbilled(message) for message in tool_messages] == [
            marked
        ] * len(calls)
