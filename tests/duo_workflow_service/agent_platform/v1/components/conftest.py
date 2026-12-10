"""Shared fixtures for v1 component tests."""

from unittest.mock import AsyncMock, Mock

import pytest
from langchain_core.tools import BaseTool
from langgraph.runtime import ExecutionInfo, Runtime

from ai_gateway.prompts.registry import LocalPromptRegistry
from duo_workflow_service.agent_platform.core.inbox import RunInbox
from duo_workflow_service.tools.toolset import Toolset
from lib.events import GLReportingEventContext
from lib.internal_events import InternalEventsClient


@pytest.fixture(name="flow_id")
def flow_id_fixture():
    """Fixture for flow ID."""
    return "test_flow_id"


@pytest.fixture(name="flow_type")
def flow_type_fixture() -> GLReportingEventContext:
    """Fixture for flow type."""
    return GLReportingEventContext.from_workflow_definition("software_development")


@pytest.fixture(name="runtime_with_inbox")
def runtime_with_inbox_fixture():
    """Build the runtime of one task in a run with an inbox that holds the given messages.

    A test calls it, since an inbox belongs to the event loop it's made on.
    """

    def _runtime(*messages):
        inbox = RunInbox()
        for message in messages:
            inbox.put(message)
        return Runtime(
            context=inbox,
            execution_info=ExecutionInfo(
                checkpoint_id="checkpoint-1", checkpoint_ns="", task_id="task-1"
            ),
        )

    return _runtime


@pytest.fixture(name="mock_internal_event_client")
def mock_internal_event_client_fixture():
    """Fixture for mock internal event client."""
    return Mock(spec=InternalEventsClient)


@pytest.fixture(name="mock_tool")
def mock_tool_fixture():
    """Fixture for mock tool."""
    mock_tool = Mock(spec=BaseTool)
    mock_tool.name = "test_tool"
    mock_tool.ainvoke = AsyncMock(return_value="Tool execution result")
    return mock_tool


@pytest.fixture(name="mock_toolset")
def mock_toolset_fixture(mock_tool):
    """Fixture for mock toolset."""
    mock_toolset = Mock(spec=Toolset)
    mock_toolset.resolve_tool_args = Mock(side_effect=lambda _name, args: dict(args))
    mock_toolset.__contains__ = Mock(return_value=True)
    mock_toolset.__getitem__ = Mock(return_value=mock_tool)
    mock_toolset.bindable = [mock_tool]
    return mock_toolset


@pytest.fixture(name="mock_prompt_registry")
def mock_prompt_registry_fixture():
    """Fixture for mock prompt registry."""
    mock_registry = Mock(spec=LocalPromptRegistry)
    mock_prompt = Mock()
    mock_prompt.model = Mock()
    mock_prompt.model.model_name = "claude-3-sonnet"
    mock_registry.get_on_behalf.return_value = mock_prompt
    mock_registry.get_required_variables.return_value = set()
    return mock_registry
