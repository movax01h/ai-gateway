"""Test suite for AgentComponent class."""

# pylint: disable=too-many-lines
from typing import ClassVar, Literal
from unittest.mock import AsyncMock, Mock, patch

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.graph import END, StateGraph
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from ai_gateway.response_schemas import (
    BaseResponseSchemaRegistry,
    InlineResponseSchemaRegistry,
)
from ai_gateway.response_schemas.base import BaseAgentOutput
from ai_gateway.response_schemas.registry import ResponseSchemaRegistry
from duo_workflow_service.agent_platform.experimental.components.agent.component import (
    AgentComponent,
    AgentComponentBase,
    RoutingError,
)
from duo_workflow_service.agent_platform.experimental.components.agent.nodes.agent_node import (
    AgentStuckError,
)
from duo_workflow_service.agent_platform.experimental.components.agent.ui_log import (
    UILogEventsAgent,
)
from duo_workflow_service.agent_platform.experimental.state import (
    FlowState,
    FlowStateKeys,
)
from duo_workflow_service.agent_platform.experimental.state.base import (
    IOKey,
    RuntimeIOKey,
)
from duo_workflow_service.agent_platform.experimental.ui_log import UIHistory
from duo_workflow_service.agent_platform.utils.exceptions import (
    NotifiableAgentException,
)
from duo_workflow_service.entities.state import MessageTypeEnum, WorkflowStatusEnum
from lib.feature_flags.context import FeatureFlag


@pytest.fixture(name="prompt_id")
def prompt_id_fixture():
    """Fixture for prompt ID."""
    return "test_prompt_id"


@pytest.fixture(name="prompt_version")
def prompt_version_fixture():
    """Fixture for prompt version."""
    return "v1.0"


@pytest.fixture(name="ui_log_events")
def ui_log_events_fixture():
    return []


@pytest.fixture(name="ui_role_as")
def ui_role_as_fixture() -> Literal["agent", "tool"]:
    return "agent"


@pytest.fixture(name="agent_component")
def agent_component_fixture(
    component_name,
    flow_id,
    flow_type,
    user,
    prompt_id,
    prompt_version,
    ui_log_events,
    ui_role_as,
    mock_toolset,
    mock_prompt_registry,
    mock_internal_event_client,
):
    """Fixture for AgentComponent instance."""
    return AgentComponent(
        name=component_name,
        flow_id=flow_id,
        flow_type=flow_type,
        user=user,
        inputs=["context:user_input", "context:task_description"],
        prompt_id=prompt_id,
        prompt_version=prompt_version,
        toolset=mock_toolset,
        prompt_registry=mock_prompt_registry,
        internal_event_client=mock_internal_event_client,
        ui_log_events=ui_log_events,
        ui_role_as=ui_role_as,
    )


@pytest.fixture(name="make_agent_component")
def make_agent_component_fixture(
    component_name,
    flow_id,
    flow_type,
    user,
    mock_toolset,
    mock_prompt_registry,
    mock_internal_event_client,
):
    """Factory building a minimal AgentComponent, overridable per test."""

    def _make(**overrides):
        kwargs = {
            "name": component_name,
            "flow_id": flow_id,
            "flow_type": flow_type,
            "user": user,
            "inputs": [],
            "prompt_id": "test",
            "toolset": mock_toolset,
            "prompt_registry": mock_prompt_registry,
            "internal_event_client": mock_internal_event_client,
        }
        kwargs.update(overrides)
        return AgentComponent(**kwargs)

    return _make


@pytest.fixture(name="agent_component_with_custom_schema")
def agent_component_with_custom_schema_fixture(
    component_name,
    flow_id,
    flow_type,
    user,
    prompt_id,
    prompt_version,
    ui_log_events,
    ui_role_as,
    mock_toolset,
    mock_prompt_registry,
    mock_internal_event_client,
    mock_schema_registry,
):
    """Fixture for AgentComponent instance with custom response schema."""
    # Exclude response schema tool from toolset to avoid collision
    mock_schema = mock_schema_registry.get.return_value
    mock_toolset.__contains__ = lambda self, name: name != mock_schema.tool_title

    return AgentComponent(
        name=component_name,
        flow_id=flow_id,
        flow_type=flow_type,
        user=user,
        inputs=["context:user_input", "context:task_description"],
        prompt_id=prompt_id,
        prompt_version=prompt_version,
        toolset=mock_toolset,
        prompt_registry=mock_prompt_registry,
        internal_event_client=mock_internal_event_client,
        ui_log_events=ui_log_events,
        ui_role_as=ui_role_as,
        response_schema_id="general/structured_response",
        response_schema_version="1.0.0",
        schema_registry=mock_schema_registry,
    )


@pytest.fixture(name="agent_component_no_output")
def agent_component_no_output_fixture(
    component_name,
    flow_id,
    flow_type,
    user,
    prompt_id,
    prompt_version,
    ui_log_events,
    ui_role_as,
    mock_toolset,
    mock_prompt_registry,
    mock_internal_event_client,
):
    """Fixture for AgentComponent instance without output."""
    return AgentComponent(
        name=component_name,
        flow_id=flow_id,
        flow_type=flow_type,
        user=user,
        inputs=["context:user_input", "context:task_description"],
        prompt_id=prompt_id,
        prompt_version=prompt_version,
        toolset=mock_toolset,
        prompt_registry=mock_prompt_registry,
        internal_event_client=mock_internal_event_client,
        ui_log_events=ui_log_events,
        ui_role_as=ui_role_as,
    )


@pytest.fixture(name="mock_agent_node_cls")
def mock_agent_node_cls_fixture(component_name):
    """Fixture for mocked AgentNode class."""
    with patch(
        "duo_workflow_service.agent_platform.experimental.components.agent.component.AgentNode"
    ) as mock_cls:
        mock_agent_node = Mock()
        mock_agent_node.name = f"{component_name}#agent"
        mock_cls.return_value = mock_agent_node

        yield mock_cls


@pytest.fixture(name="mock_tool_node_cls")
def mock_tool_node_cls_fixture(component_name):
    """Fixture for mocked ToolNode class."""
    with patch(
        "duo_workflow_service.agent_platform.experimental.components.agent.component.ToolNode"
    ) as mock_cls:
        mock_tool_node = Mock()
        mock_tool_node.name = f"{component_name}#tools"
        mock_cls.return_value = mock_tool_node

        yield mock_cls


@pytest.fixture(name="mock_final_response_node_cls")
def mock_final_response_node_cls_fixture(component_name):
    """Fixture for mocked FinalResponseNode class."""
    with patch(
        "duo_workflow_service.agent_platform.experimental.components.agent.component.FinalResponseNode"
    ) as mock_cls:
        mock_final_response_node = Mock()
        mock_final_response_node.name = f"{component_name}#final_response"
        mock_cls.return_value = mock_final_response_node

        yield mock_cls


@pytest.fixture(name="mock_tool_approval_request_node_cls")
def mock_tool_approval_request_node_cls_fixture(component_name):
    """Fixture for mocked ToolApprovalRequestNode class."""
    with patch(
        "duo_workflow_service.agent_platform.experimental.components.agent.component.ToolApprovalRequestNode"
    ) as mock_cls:
        mock_node = Mock()
        mock_node.name = f"{component_name}#tool_approval_request"
        mock_cls.return_value = mock_node

        yield mock_cls


@pytest.fixture(name="mock_tool_approval_fetch_node_cls")
def mock_tool_approval_fetch_node_cls_fixture(component_name):
    """Fixture for mocked ToolApprovalFetchNode class."""
    with patch(
        "duo_workflow_service.agent_platform.experimental.components.agent.component.ToolApprovalFetchNode"
    ) as mock_cls:
        mock_node = Mock()
        mock_node.name = f"{component_name}#tool_approval_fetch"
        mock_cls.return_value = mock_node

        yield mock_cls


@pytest.fixture(name="mock_schema_registry")
def mock_schema_registry_fixture():
    """Fixture for mock schema registry."""
    mock_registry = Mock(spec=BaseResponseSchemaRegistry)

    # Create a mock custom schema class
    class CustomResponseTool(BaseModel):
        model_config = ConfigDict(frozen=True)

        tool_title: ClassVar[str] = "custom_response_tool"

        summary: str = Field(description="Summary")
        score: int = Field(description="Score")

        @classmethod
        def from_ai_message(cls, msg):
            return cls(**msg.tool_calls[0]["args"])

    mock_registry.get.return_value = CustomResponseTool
    return mock_registry


class TestAgentComponentBase:
    """Test suite for AgentComponentBase abstract stubs."""

    def test_agent_node_invoke_config_raises_not_implemented(
        self,
        component_name,
        flow_id,
        flow_type,
        user,
        mock_toolset,
        mock_prompt_registry,
        mock_internal_event_client,
    ):
        """Base _agent_node_invoke_config must raise NotImplementedError."""

        class ConcreteBase(AgentComponentBase):
            pass

        component = ConcreteBase(
            name=component_name,
            flow_id=flow_id,
            flow_type=flow_type,
            user=user,
            inputs=[],
            prompt_id="test",
            toolset=mock_toolset,
            prompt_registry=mock_prompt_registry,
            internal_event_client=mock_internal_event_client,
        )
        with pytest.raises(NotImplementedError):
            component._agent_node_invoke_config()

    def test_agent_node_router_raises_not_implemented(
        self,
        component_name,
        flow_id,
        flow_type,
        user,
        mock_toolset,
        mock_prompt_registry,
        mock_internal_event_client,
    ):
        """Base _agent_node_router must raise NotImplementedError."""

        class ConcreteBase(AgentComponentBase):
            pass

        component = ConcreteBase(
            name=component_name,
            flow_id=flow_id,
            flow_type=flow_type,
            user=user,
            inputs=[],
            prompt_id="test",
            toolset=mock_toolset,
            prompt_registry=mock_prompt_registry,
            internal_event_client=mock_internal_event_client,
        )
        with pytest.raises(NotImplementedError):
            component._agent_node_router({})

    def test_attach_raises_not_implemented(
        self,
        component_name,
        flow_id,
        flow_type,
        user,
        mock_toolset,
        mock_prompt_registry,
        mock_internal_event_client,
        mock_state_graph,
        mock_router,
    ):
        """Base attach must raise NotImplementedError."""

        class ConcreteBase(AgentComponentBase):
            pass

        component = ConcreteBase(
            name=component_name,
            flow_id=flow_id,
            flow_type=flow_type,
            user=user,
            inputs=[],
            prompt_id="test",
            toolset=mock_toolset,
            prompt_registry=mock_prompt_registry,
            internal_event_client=mock_internal_event_client,
        )
        with pytest.raises(NotImplementedError):
            component.attach(mock_state_graph, mock_router)

    def test_entry_hook_returns_correct_node_name(
        self,
        component_name,
        flow_id,
        flow_type,
        user,
        mock_toolset,
        mock_prompt_registry,
        mock_internal_event_client,
    ):
        """Base __entry_hook__ returns the agent entry node name."""

        class ConcreteBase(AgentComponentBase):
            pass

        component = ConcreteBase(
            name=component_name,
            flow_id=flow_id,
            flow_type=flow_type,
            user=user,
            inputs=[],
            prompt_id="test",
            toolset=mock_toolset,
            prompt_registry=mock_prompt_registry,
            internal_event_client=mock_internal_event_client,
        )
        assert component.__entry_hook__() == f"{component_name}#agent"

    def test_default_conversation_history_key_returns_correct_runtime_io_key(
        self,
        component_name,
        flow_id,
        flow_type,
        user,
        mock_toolset,
        mock_prompt_registry,
        mock_internal_event_client,
    ):
        """_default_conversation_history_key returns a RuntimeIOKey wrapping the correct static IOKey."""

        class ConcreteBase(AgentComponentBase):
            pass

        component = ConcreteBase(
            name=component_name,
            flow_id=flow_id,
            flow_type=flow_type,
            user=user,
            inputs=[],
            prompt_id="test",
            toolset=mock_toolset,
            prompt_registry=mock_prompt_registry,
            internal_event_client=mock_internal_event_client,
        )
        runtime_key = component._default_conversation_history_key
        assert isinstance(runtime_key, RuntimeIOKey)

        iokey = runtime_key.to_iokey({})
        assert iokey.target == "conversation_history"
        assert iokey.subkeys == [component_name]
        assert iokey.optional is True

    @pytest.mark.parametrize(
        ("schema_id", "schema_version", "should_raise"),
        [
            ("test/schema", "^1.0.0", False),  # Both provided — registry mode, valid
            (None, None, False),  # Neither provided — text-only mode, valid
            ("test/schema", None, False),  # ID only — inline mode, valid
            (None, "^1.0.0", True),  # Version only (no ID) — invalid
        ],
    )
    def test_response_schema_id_and_version_combinations(
        self,
        component_name,
        flow_id,
        flow_type,
        user,
        prompt_id,
        prompt_version,
        mock_toolset,
        mock_prompt_registry,
        mock_schema_registry,
        mock_internal_event_client,
        schema_id,
        schema_version,
        should_raise,
    ):
        """response_schema_id alone = inline mode; both = registry mode; version alone = invalid."""

        class ConcreteBase(AgentComponentBase):
            pass

        if should_raise:
            with pytest.raises(ValueError, match="requires response_schema_id"):
                ConcreteBase(
                    name=component_name,
                    flow_id=flow_id,
                    flow_type=flow_type,
                    user=user,
                    inputs=["context:user_input"],
                    prompt_id=prompt_id,
                    prompt_version=prompt_version,
                    toolset=mock_toolset,
                    response_schema_id=schema_id,
                    response_schema_version=schema_version,
                    prompt_registry=mock_prompt_registry,
                    internal_event_client=mock_internal_event_client,
                )
        else:
            if schema_id:
                mock_schema = mock_schema_registry.get.return_value
                mock_toolset.__contains__ = lambda self, name: (
                    name != mock_schema.tool_title
                )

            component = ConcreteBase(
                name=component_name,
                flow_id=flow_id,
                flow_type=flow_type,
                user=user,
                inputs=["context:user_input"],
                prompt_id=prompt_id,
                prompt_version=prompt_version,
                toolset=mock_toolset,
                response_schema_id=schema_id,
                response_schema_version=schema_version,
                schema_registry=mock_schema_registry,
                prompt_registry=mock_prompt_registry,
                internal_event_client=mock_internal_event_client,
            )
            assert component.response_schema_id == schema_id
            assert component.response_schema_version == schema_version

    def test_tool_name_collision_with_response_schema(
        self,
        component_name,
        flow_id,
        flow_type,
        user,
        prompt_id,
        prompt_version,
        mock_toolset,
        mock_prompt_registry,
        mock_schema_registry,
        mock_internal_event_client,
    ):
        """Response schema tool title colliding with an existing tool raises ValueError."""

        class ConcreteBase(AgentComponentBase):
            pass

        mock_schema = Mock()
        mock_schema.tool_title = "colliding_response_tool"
        mock_schema_registry.get.return_value = mock_schema
        mock_toolset.__contains__ = lambda self, name: name == "colliding_response_tool"

        with pytest.raises(ValueError, match="collides with existing tool"):
            ConcreteBase(
                name=component_name,
                flow_id=flow_id,
                flow_type=flow_type,
                user=user,
                inputs=["context:user_input"],
                prompt_id=prompt_id,
                prompt_version=prompt_version,
                toolset=mock_toolset,
                response_schema_id="test/schema",
                response_schema_version="1.0.0",
                schema_registry=mock_schema_registry,
                prompt_registry=mock_prompt_registry,
                internal_event_client=mock_internal_event_client,
            )


class TestResponseSchemaDefinition:
    """Tests for inline response schemas via the response_schemas flow config block."""

    INLINE_SCHEMA_ID = "my_inline_schema"

    @pytest.fixture(name="simple_inline_schema")
    def simple_inline_schema_fixture(self):
        return {
            "type": "object",
            "properties": {
                "summary": {"type": "string"},
                "score": {"type": "integer", "minimum": 1, "maximum": 10},
            },
            "required": ["summary", "score"],
        }

    @pytest.fixture(name="inline_schema_registry")
    def inline_schema_registry_fixture(self, simple_inline_schema):
        """An InlineResponseSchemaRegistry pre-loaded with the simple inline schema."""
        registry = InlineResponseSchemaRegistry(ResponseSchemaRegistry())
        registry.register_schema(self.INLINE_SCHEMA_ID, simple_inline_schema)
        return registry

    def _make_component(
        self,
        inline_schema_registry,
        component_name,
        flow_id,
        flow_type,
        user,
        mock_toolset,
        mock_prompt_registry,
        mock_internal_event_client,
        extra_kwargs=None,
    ):
        """Helper to construct a ConcreteBase AgentComponent."""

        class ConcreteBase(AgentComponentBase):
            pass

        kwargs = {
            "name": component_name,
            "flow_id": flow_id,
            "flow_type": flow_type,
            "user": user,
            "inputs": ["context:user_input"],
            "prompt_id": "test_prompt",
            "toolset": mock_toolset,
            "prompt_registry": mock_prompt_registry,
            "internal_event_client": mock_internal_event_client,
            "schema_registry": inline_schema_registry,
        }
        if extra_kwargs:
            kwargs.update(extra_kwargs)
        return ConcreteBase(**kwargs)

    def test_inline_schema_resolves_response_schema(
        self,
        component_name,
        flow_id,
        flow_type,
        user,
        mock_toolset,
        mock_prompt_registry,
        mock_internal_event_client,
        inline_schema_registry,
    ):
        """response_schema_id with no version resolves an inline BaseAgentOutput subclass."""
        inline_schema_id = self.INLINE_SCHEMA_ID
        mock_toolset.__contains__ = lambda _self, name: name != inline_schema_id

        component = self._make_component(
            inline_schema_registry,
            component_name,
            flow_id,
            flow_type,
            user,
            mock_toolset,
            mock_prompt_registry,
            mock_internal_event_client,
            extra_kwargs={"response_schema_id": self.INLINE_SCHEMA_ID},
        )
        assert component._response_schema is not None
        assert issubclass(component._response_schema, BaseAgentOutput)
        assert component._response_schema.tool_title == self.INLINE_SCHEMA_ID

    @pytest.mark.asyncio
    async def test_text_only_turn_loops_until_schema_tool_call_ends_run(
        self,
        component_name,
        flow_id,
        flow_type,
        user,
        mock_toolset,
        mock_prompt_registry,
        mock_internal_event_client,
        inline_schema_registry,
        base_flow_state,
    ):
        """Under "auto" a text-only turn re-enters the agent; only the schema tool call ends the run, validated."""
        mock_toolset.__contains__ = lambda _self, name: name != self.INLINE_SCHEMA_ID
        final_call = {
            "id": "call_1",
            "name": self.INLINE_SCHEMA_ID,
            "args": {"summary": "done", "score": 7},
        }
        prompt = mock_prompt_registry.get_on_behalf.return_value
        prompt.ainvoke = AsyncMock(
            side_effect=[
                AIMessage(content="Let me consolidate first."),
                AIMessage(content="", tool_calls=[final_call]),
            ]
        )
        component = AgentComponent(
            name=component_name,
            flow_id=flow_id,
            flow_type=flow_type,
            user=user,
            inputs=["context:user_input"],
            prompt_id="test_prompt",
            toolset=mock_toolset,
            prompt_registry=mock_prompt_registry,
            internal_event_client=mock_internal_event_client,
            schema_registry=inline_schema_registry,
            response_schema_id=self.INLINE_SCHEMA_ID,
        )
        router = Mock()
        router.route.return_value = END
        graph = StateGraph(FlowState)
        component.attach(graph, router)
        graph.set_entry_point(component.__entry_hook__())

        result = await graph.compile().ainvoke(base_flow_state)

        assert prompt.ainvoke.await_count == 2
        assert result["context"][component_name]["final_answer"] == {
            "summary": "done",
            "score": 7,
        }

    @pytest.mark.asyncio
    async def test_text_only_forever_raises_agent_stuck_error(
        self,
        component_name,
        flow_id,
        flow_type,
        user,
        mock_toolset,
        mock_prompt_registry,
        mock_internal_event_client,
        inline_schema_registry,
        base_flow_state,
    ):
        """A model that never calls the schema tool is bounded by max_cycles plus the wrap-up retries."""
        mock_toolset.__contains__ = lambda _self, name: name != self.INLINE_SCHEMA_ID
        prompt = mock_prompt_registry.get_on_behalf.return_value
        prompt.ainvoke = AsyncMock(return_value=AIMessage(content="Still thinking."))
        component = AgentComponent(
            name=component_name,
            flow_id=flow_id,
            flow_type=flow_type,
            user=user,
            inputs=["context:user_input"],
            prompt_id="test_prompt",
            toolset=mock_toolset,
            prompt_registry=mock_prompt_registry,
            internal_event_client=mock_internal_event_client,
            schema_registry=inline_schema_registry,
            response_schema_id=self.INLINE_SCHEMA_ID,
            max_cycles=2,
        )
        router = Mock()
        router.route.return_value = END
        graph = StateGraph(FlowState)
        component.attach(graph, router)
        graph.set_entry_point(component.__entry_hook__())

        # A small recursion limit makes a regression fail fast instead of hanging.
        with pytest.raises(AgentStuckError):
            await graph.compile().ainvoke(
                base_flow_state, config={"recursion_limit": 10}
            )

        assert prompt.ainvoke.await_count == 4

    def test_no_schema_fields_gives_none_response_schema(
        self,
        component_name,
        flow_id,
        flow_type,
        user,
        mock_toolset,
        mock_prompt_registry,
        mock_internal_event_client,
        inline_schema_registry,
    ):
        """Component with no schema fields has _response_schema = None (default text mode)."""
        component = self._make_component(
            inline_schema_registry,
            component_name,
            flow_id,
            flow_type,
            user,
            mock_toolset,
            mock_prompt_registry,
            mock_internal_event_client,
        )
        assert component._response_schema is None


class TestAgentComponentInitialization:
    """Test suite for AgentComponent initialization."""

    @pytest.mark.parametrize(
        ("input_output"),
        [
            "context:user_input",
            "conversation_history:agent_component",
            "status",
            "ui_chat_log",
        ],
    )
    def test_allowed_targets_through_validation(
        self,
        component_name,
        flow_id,
        flow_type,
        user,
        prompt_id,
        prompt_version,
        mock_toolset,
        mock_prompt_registry,
        mock_internal_event_client,
        input_output,
    ):
        """Test that component validates input targets correctly."""
        # This should succeed without raising an exception
        AgentComponent(
            name=component_name,
            flow_id=flow_id,
            flow_type=flow_type,
            user=user,
            inputs=[input_output],
            prompt_id=prompt_id,
            prompt_version=prompt_version,
            toolset=mock_toolset,
            prompt_registry=mock_prompt_registry,
            internal_event_client=mock_internal_event_client,
        )


class TestAgentComponentEntryHook:
    """Test suite for AgentComponent entry hook."""

    def test_entry_hook_returns_correct_node_name(
        self, agent_component, component_name
    ):
        """Test that __entry_hook__ returns the correct node name."""
        expected_entry_node = f"{component_name}#agent"
        assert agent_component.__entry_hook__() == expected_entry_node


class TestAgentComponentAttachNodes:
    """Test suite for AgentComponent attach method."""

    @pytest.mark.parametrize(
        ("ui_log_events", "ui_role_as"),
        [
            ([], "agent"),
            # Default values
            ([UILogEventsAgent.ON_AGENT_FINAL_ANSWER], "agent"),
            # Custom events, default role
            ([], "tool"),
            # Default events, custom role
            (
                [
                    UILogEventsAgent.ON_AGENT_FINAL_ANSWER,
                    UILogEventsAgent.ON_TOOL_EXECUTION_SUCCESS,
                ],
                "tool",
            ),
            # Custom values
        ],
    )
    # pylint: disable=too-many-arguments,too-many-positional-arguments
    def test_attach_creates_nodes_with_correct_parameters(  # ruff: ignore[PLR0913, PLR0917]
        self,
        mock_final_response_node_cls,
        mock_tool_node_cls,
        mock_agent_node_cls,
        agent_component,
        mock_state_graph,
        mock_router,
        component_name,
        flow_id,
        flow_type,
        user,
        inputs,
        mock_toolset,
        mock_internal_event_client,
        mock_prompt_registry,
        prompt_id,
        prompt_version,
        ui_log_events,
        ui_role_as,  # pylint: disable=unused-argument  # parametrize value
    ):
        """Test that nodes are created with correct parameters."""
        agent_component.attach(mock_state_graph, mock_router)

        # Verify prompt registry is called with correct parameters
        mock_prompt_registry.get_on_behalf.assert_called_once_with(
            user,
            prompt_id,
            prompt_version,
            tools=mock_toolset.bindable,
            tool_choice="auto",
            is_graph_node=True,
            internal_event_extra={
                "agent_name": component_name,
                "workflow_id": flow_id,
                "workflow_type": flow_type.value,
            },
        )

        # Verify AgentNode creation
        mock_agent_node_cls.assert_called_once()
        agent_call_kwargs = mock_agent_node_cls.call_args[1]
        assert agent_call_kwargs["name"] == f"{component_name}#agent"
        assert isinstance(agent_call_kwargs["conversation_history_key"], RuntimeIOKey)
        assert (
            agent_call_kwargs["prompt"]
            == mock_prompt_registry.get_on_behalf.return_value
        )
        assert agent_call_kwargs["inputs"] == inputs
        # The agent reports through the same tracker as the tool and final response nodes of its component.
        agent_tracker = agent_call_kwargs["tracker"]
        assert agent_tracker.flow_id == flow_id
        assert agent_tracker.flow_type == flow_type
        assert agent_tracker._internal_event_client == mock_internal_event_client
        # Agent Node UI logging
        assert "ui_history" in agent_call_kwargs
        assert isinstance(agent_call_kwargs["ui_history"], UIHistory)
        assert agent_call_kwargs["ui_history"].events == ui_log_events

        # Verify ToolNode creation
        mock_tool_node_cls.assert_called_once()
        tool_call_kwargs = mock_tool_node_cls.call_args[1]
        tracker = tool_call_kwargs["tracker"]
        assert tool_call_kwargs["name"] == f"{component_name}#tools"
        assert isinstance(tool_call_kwargs["conversation_history_key"], RuntimeIOKey)
        assert tool_call_kwargs["toolset"] == mock_toolset
        assert tracker._flow_id == flow_id
        assert tracker._flow_type == flow_type
        assert tracker._internal_event_client == mock_internal_event_client

        # Tool Node UI logging
        assert "ui_history" in tool_call_kwargs
        assert isinstance(tool_call_kwargs["ui_history"], UIHistory)
        assert tool_call_kwargs["ui_history"].events == ui_log_events

        # Verify FinalResponseNode creation
        mock_final_response_node_cls.assert_called_once()
        final_call_kwargs = mock_final_response_node_cls.call_args[1]
        assert final_call_kwargs["name"] == f"{component_name}#final_response"
        assert isinstance(final_call_kwargs["conversation_history_key"], RuntimeIOKey)
        assert isinstance(final_call_kwargs["output_key"], RuntimeIOKey)

        # FinalResponse Node UI logging
        assert "ui_history" in final_call_kwargs
        assert isinstance(final_call_kwargs["ui_history"], UIHistory)
        assert final_call_kwargs["ui_history"].events == ui_log_events


@pytest.mark.usefixtures(
    "mock_agent_node_cls", "mock_tool_node_cls", "mock_final_response_node_cls"
)
class TestAgentComponentAttachEdges:
    """Test suite for AgentComponent routing behavior through graph execution."""

    def test_routing_with_custom_schema_tool_call_goes_to_final_response(
        self,
        mock_state_graph,
        mock_router,
        base_flow_state,
        component_name,
        mock_custom_schema_tool_call,
        agent_component_with_custom_schema,
    ):
        """Test that custom schema tool call routes to final response node."""
        mock_message = Mock(spec=AIMessage)
        mock_message.tool_calls = [mock_custom_schema_tool_call]

        state_with_final_tool = base_flow_state.copy()
        state_with_final_tool[FlowStateKeys.CONVERSATION_HISTORY] = {
            component_name: [mock_message]
        }

        agent_component_with_custom_schema.attach(mock_state_graph, mock_router)

        router_calls = mock_state_graph.add_conditional_edges.call_args_list
        agent_router_call = next(
            call for call in router_calls if call[0][0] == f"{component_name}#agent"
        )
        router_function = agent_router_call[0][1]

        result = router_function(state_with_final_tool)
        assert result == f"{component_name}#final_response"

    @pytest.mark.parametrize(
        "component_fixture",
        ["agent_component", "agent_component_with_custom_schema"],
        ids=["default_schema", "custom_schema"],
    )
    def test_routing_with_other_tool_calls_goes_to_tools(
        self,
        request,
        mock_state_graph,
        mock_router,
        base_flow_state,
        component_name,
        mock_other_tool_call,
        component_fixture,
    ):
        """Test that non-final tool calls route to tools node."""
        agent_component = request.getfixturevalue(component_fixture)

        mock_message = Mock(spec=AIMessage)
        mock_message.tool_calls = [mock_other_tool_call]

        state_with_other_tool = base_flow_state.copy()
        state_with_other_tool[FlowStateKeys.CONVERSATION_HISTORY] = {
            component_name: [mock_message]
        }

        agent_component.attach(mock_state_graph, mock_router)

        router_calls = mock_state_graph.add_conditional_edges.call_args_list
        agent_router_call = next(
            call for call in router_calls if call[0][0] == f"{component_name}#agent"
        )
        router_function = agent_router_call[0][1]

        result = router_function(state_with_other_tool)
        assert result == f"{component_name}#tools"

    def test_routing_with_mixed_tool_calls_prioritizes_final_response(
        self,
        mock_state_graph,
        mock_router,
        base_flow_state,
        component_name,
        mock_other_tool_call,
        mock_custom_schema_tool_call,
        agent_component_with_custom_schema,
    ):
        """Test that mixed tool calls prioritize final response routing (custom schema)."""
        mock_message = Mock(spec=AIMessage)
        mock_message.tool_calls = [mock_other_tool_call, mock_custom_schema_tool_call]

        state_with_mixed_tools = base_flow_state.copy()
        state_with_mixed_tools[FlowStateKeys.CONVERSATION_HISTORY] = {
            component_name: [mock_message]
        }

        agent_component_with_custom_schema.attach(mock_state_graph, mock_router)

        router_calls = mock_state_graph.add_conditional_edges.call_args_list
        agent_router_call = next(
            call for call in router_calls if call[0][0] == f"{component_name}#agent"
        )
        router_function = agent_router_call[0][1]

        result = router_function(state_with_mixed_tools)
        assert result == f"{component_name}#final_response"

    def test_routing_with_without_conversation_history(
        self,
        agent_component,
        mock_state_graph,
        mock_router,
        base_flow_state,
        component_name,
        mock_final_tool_call,
        mock_other_tool_call,
    ):
        """Test that mixed tool calls prioritize final response routing."""
        # Create state with mixed tool calls
        mock_message = Mock(spec=AIMessage)
        mock_message.tool_calls = [mock_other_tool_call, mock_final_tool_call]

        state_with_mixed_tools = base_flow_state.copy()
        state_with_mixed_tools[FlowStateKeys.CONVERSATION_HISTORY] = {}

        agent_component.attach(mock_state_graph, mock_router)

        # Get the router function that was passed to add_conditional_edges
        router_calls = mock_state_graph.add_conditional_edges.call_args_list
        agent_router_call = next(
            call for call in router_calls if call[0][0] == f"{component_name}#agent"
        )
        router_function = agent_router_call[0][1]

        # Test the routing behavior - should raise NotifiableAgentException
        # The error message now includes the key path since we use the factory
        with pytest.raises(NotifiableAgentException) as exc_info:
            router_function(base_flow_state)
        assert (
            "Conversation history not found for key" in exc_info.value.internal_detail
        )

    def test_routing_with_non_ai_message_raises_error(
        self,
        agent_component,
        mock_state_graph,
        mock_router,
        base_flow_state,
        component_name,
    ):
        """Test that non-AIMessage raises RoutingError."""
        # Create state with non-AIMessage
        mock_message = Mock()  # Not an AIMessage

        state_with_non_ai_message = base_flow_state.copy()
        state_with_non_ai_message[FlowStateKeys.CONVERSATION_HISTORY] = {
            component_name: [mock_message]
        }

        agent_component.attach(mock_state_graph, mock_router)

        # Get the router function that was passed to add_conditional_edges
        router_calls = mock_state_graph.add_conditional_edges.call_args_list
        agent_router_call = next(
            call for call in router_calls if call[0][0] == f"{component_name}#agent"
        )
        router_function = agent_router_call[0][1]

        # Test the routing behavior - should raise NotifiableAgentException
        with pytest.raises(NotifiableAgentException) as exc_info:
            router_function(state_with_non_ai_message)
        assert (
            f"Last message is not AIMessage for component {component_name}"
            in exc_info.value.internal_detail
        )

    def test_routing_with_schema_mode_loops_text_only_back_to_agent(
        self,
        agent_component_with_custom_schema,
        mock_state_graph,
        mock_router,
        base_flow_state,
        component_name,
    ):
        """With tool_choice "auto" a text-only turn is deliberation, not an error: it loops back to the agent."""
        mock_message = Mock(spec=AIMessage)
        mock_message.tool_calls = []

        state_with_no_tools = base_flow_state.copy()
        state_with_no_tools[FlowStateKeys.CONVERSATION_HISTORY] = {
            component_name: [mock_message]
        }

        agent_component_with_custom_schema.attach(mock_state_graph, mock_router)

        router_calls = mock_state_graph.add_conditional_edges.call_args_list
        agent_router_call = next(
            call for call in router_calls if call[0][0] == f"{component_name}#agent"
        )
        router_function = agent_router_call[0][1]

        assert router_function(state_with_no_tools) == f"{component_name}#agent"

    def test_schema_mode_binds_auto_tool_choice(
        self,
        agent_component_with_custom_schema,
        mock_agent_node_cls,
        mock_state_graph,
        mock_router,
        mock_prompt_registry,
    ):
        """A response schema is bound with "auto" so the agent can still deliberate in text."""
        agent_component_with_custom_schema.attach(mock_state_graph, mock_router)

        _, kwargs = mock_prompt_registry.get_on_behalf.call_args
        assert kwargs["tool_choice"] == "auto"
        agent_call_kwargs = mock_agent_node_cls.call_args[1]
        assert agent_call_kwargs.get("response_schema_tool_choice") == "auto"

    def test_routing_with_no_tool_calls_goes_to_final_response(
        self,
        agent_component,
        mock_state_graph,
        mock_router,
        base_flow_state,
        component_name,
    ):
        """Test that messages with no tool calls route to final_response."""
        # Create state with AIMessage but no tool calls
        mock_message = Mock(spec=AIMessage)
        mock_message.tool_calls = []

        state_with_no_tools = base_flow_state.copy()
        state_with_no_tools[FlowStateKeys.CONVERSATION_HISTORY] = {
            component_name: [mock_message]
        }

        agent_component.attach(mock_state_graph, mock_router)

        router_calls = mock_state_graph.add_conditional_edges.call_args_list
        agent_router_call = next(
            call for call in router_calls if call[0][0] == f"{component_name}#agent"
        )
        router_function = agent_router_call[0][1]

        result = router_function(state_with_no_tools)
        assert result == f"{component_name}#final_response"


class TestAgentComponentResponseSchema:
    """Test suite for custom response schema functionality."""

    @pytest.mark.parametrize(
        ("component_fixture", "use_custom_schema"),
        [
            ("agent_component", False),
            ("agent_component_with_custom_schema", True),
        ],
        ids=["default_schema", "custom_schema"],
    )
    def test_attach_passes_correct_schema_to_nodes(
        self,
        request,
        mock_agent_node_cls,
        mock_final_response_node_cls,
        mock_state_graph,
        mock_router,
        mock_schema_registry,
        component_fixture,
        use_custom_schema,
    ):
        """Test that nodes receive the correct response schema (default or custom)."""
        component = request.getfixturevalue(component_fixture)
        component.attach(mock_state_graph, mock_router)

        # Determine expected schema
        if use_custom_schema:
            expected_schema = mock_schema_registry.get.return_value
        else:
            expected_schema = None

        # Verify AgentNode received correct schema
        agent_call_kwargs = mock_agent_node_cls.call_args[1]
        assert agent_call_kwargs["response_schema"] == expected_schema

        # Verify FinalResponseNode received correct schema
        final_call_kwargs = mock_final_response_node_cls.call_args[1]
        assert final_call_kwargs["response_schema"] == expected_schema


class TestAgentComponentOutputs:
    """Test suite for Agent Component Outputs."""

    def test_outputs_with_agent_final_output(
        self,
        component_name,
        flow_id,
        flow_type,
        user,
        prompt_id,
        mock_toolset,
        mock_prompt_registry,
        mock_internal_event_client,
    ):
        """Test that outputs property returns base outputs only for default schema."""
        component = AgentComponent(
            name=component_name,
            flow_id=flow_id,
            flow_type=flow_type,
            user=user,
            prompt_id=prompt_id,
            toolset=mock_toolset,
            prompt_registry=mock_prompt_registry,
            internal_event_client=mock_internal_event_client,
            # No response_schema_id/version - no custom response schema
        )

        outputs = component.outputs

        # Should return only the 3 base outputs (no custom field outputs)
        assert len(outputs) == 3
        assert all(isinstance(output, IOKey) for output in outputs)

        # Verify the base outputs exist
        output_targets = [(out.target, out.subkeys) for out in outputs]
        assert ("conversation_history", [component_name]) in output_targets
        assert ("status", None) in output_targets
        assert ("context", [component_name, "final_answer"]) in output_targets

    def test_outputs_with_custom_schema_includes_field_outputs(
        self,
        component_name,
        flow_id,
        flow_type,
        user,
        prompt_id,
        mock_toolset,
        mock_prompt_registry,
        mock_internal_event_client,
        mock_schema_registry,
    ):
        """Test that custom schema outputs include base outputs + field-level outputs."""
        # Exclude response schema tool from toolset
        mock_schema = mock_schema_registry.get.return_value
        mock_toolset.__contains__ = lambda self, name: name != mock_schema.tool_title

        component = AgentComponent(
            name=component_name,
            flow_id=flow_id,
            flow_type=flow_type,
            user=user,
            prompt_id=prompt_id,
            toolset=mock_toolset,
            prompt_registry=mock_prompt_registry,
            internal_event_client=mock_internal_event_client,
            response_schema_id="test/custom_schema",
            response_schema_version="1.0.0",
            schema_registry=mock_schema_registry,
        )

        outputs = component.outputs

        # Should have 3 base outputs + 2 custom fields (summary, score)
        assert len(outputs) == 5
        assert all(isinstance(output, IOKey) for output in outputs)

        # Verify base outputs exist
        output_keys = [(out.target, out.subkeys) for out in outputs]
        assert ("conversation_history", [component_name]) in output_keys
        assert ("status", None) in output_keys
        assert ("context", [component_name, "final_answer"]) in output_keys

        # Verify custom field outputs exist
        assert ("context", [component_name, "final_answer", "summary"]) in output_keys
        assert ("context", [component_name, "final_answer", "score"]) in output_keys


class TestAgentComponentBindToSupervisor:
    """Test suite for AgentComponent.bind_to_supervisor functionality."""

    def test_bind_to_supervisor_sets_factories(
        self,
        component_name,
        flow_id,
        flow_type,
        user,
        prompt_id,
        mock_toolset,
        mock_prompt_registry,
        mock_internal_event_client,
    ):
        """Test that bind_to_supervisor sets the key factories."""
        component = AgentComponent(
            name=component_name,
            flow_id=flow_id,
            flow_type=flow_type,
            user=user,
            prompt_id=prompt_id,
            toolset=mock_toolset,
            prompt_registry=mock_prompt_registry,
            internal_event_client=mock_internal_event_client,
            description="Test agent for supervisor",
        )

        # Initially keys should have default values
        assert isinstance(component._conversation_history_key, RuntimeIOKey)
        assert isinstance(component._output_key, RuntimeIOKey)
        assert not component._is_bound_to_supervisor

        # Create mock RuntimeIOKey instances
        mock_history_key = RuntimeIOKey(alias="conversation_history", factory=Mock())
        mock_output_key = RuntimeIOKey(alias="final_answer", factory=Mock())
        mock_goal_key = RuntimeIOKey(alias="goal", factory=Mock())
        mock_approval_key = RuntimeIOKey(alias="tool_approval_decision", factory=Mock())
        mock_cycle_count_key = RuntimeIOKey(alias="cycle_count", factory=Mock())

        # Bind to supervisor
        component.bind_to_supervisor(
            conversation_history_key=mock_history_key,
            output_key=mock_output_key,
            goal_key=mock_goal_key,
            tool_approval_decision_key=mock_approval_key,
            cycle_count_key=mock_cycle_count_key,
        )

        # Keys should now be set to the provided values
        assert component._conversation_history_key is mock_history_key
        assert component._output_key is mock_output_key
        assert component._is_bound_to_supervisor
        # goal_key should be appended to inputs so AgentNode receives it transparently
        assert mock_goal_key in component.inputs

    def test_bind_to_supervisor_removes_existing_goal_input_and_appends_new_one(
        self,
        component_name,
        flow_id,
        flow_type,
        user,
        prompt_id,
        mock_toolset,
        mock_prompt_registry,
        mock_internal_event_client,
    ):
        """Test that bind_to_supervisor removes any pre-existing goal input before appending the new one."""
        existing_goal_key = IOKey(target="context", subkeys=["goal"])
        component = AgentComponent(
            name=component_name,
            flow_id=flow_id,
            flow_type=flow_type,
            user=user,
            prompt_id=prompt_id,
            toolset=mock_toolset,
            prompt_registry=mock_prompt_registry,
            internal_event_client=mock_internal_event_client,
            description="Test agent for supervisor",
        )
        component.inputs = [existing_goal_key]

        mock_history_key = RuntimeIOKey(alias="conversation_history", factory=Mock())
        mock_output_key = RuntimeIOKey(alias="final_answer", factory=Mock())
        new_goal_key = RuntimeIOKey(alias="goal", factory=Mock())
        mock_approval_key = RuntimeIOKey(alias="tool_approval_decision", factory=Mock())
        mock_cycle_count_key = RuntimeIOKey(alias="cycle_count", factory=Mock())

        component.bind_to_supervisor(
            conversation_history_key=mock_history_key,
            output_key=mock_output_key,
            goal_key=new_goal_key,
            tool_approval_decision_key=mock_approval_key,
            cycle_count_key=mock_cycle_count_key,
        )

        # The old goal key should have been removed and replaced by the new one
        assert existing_goal_key not in component.inputs
        assert new_goal_key in component.inputs

    def test_bind_to_supervisor_requires_description(
        self,
        component_name,
        flow_id,
        flow_type,
        user,
        prompt_id,
        mock_toolset,
        mock_prompt_registry,
        mock_internal_event_client,
    ):
        """Test that bind_to_supervisor raises ValueError if description is not set."""
        component = AgentComponent(
            name=component_name,
            flow_id=flow_id,
            flow_type=flow_type,
            user=user,
            prompt_id=prompt_id,
            toolset=mock_toolset,
            prompt_registry=mock_prompt_registry,
            internal_event_client=mock_internal_event_client,
            # No description
        )

        mock_history_key = RuntimeIOKey(alias="conversation_history", factory=Mock())
        mock_output_key = RuntimeIOKey(alias="final_answer", factory=Mock())
        mock_goal_key = RuntimeIOKey(alias="goal", factory=Mock())
        mock_approval_key = RuntimeIOKey(alias="tool_approval_decision", factory=Mock())
        mock_cycle_count_key = RuntimeIOKey(alias="cycle_count", factory=Mock())

        with pytest.raises(ValueError, match="must have a description"):
            component.bind_to_supervisor(
                conversation_history_key=mock_history_key,
                output_key=mock_output_key,
                goal_key=mock_goal_key,
                tool_approval_decision_key=mock_approval_key,
                cycle_count_key=mock_cycle_count_key,
            )

    def test_outputs_returns_empty_when_bound(
        self,
        component_name,
        flow_id,
        flow_type,
        user,
        prompt_id,
        mock_toolset,
        mock_prompt_registry,
        mock_internal_event_client,
    ):
        """Test that outputs returns empty tuple when bound to supervisor."""
        component = AgentComponent(
            name=component_name,
            flow_id=flow_id,
            flow_type=flow_type,
            user=user,
            prompt_id=prompt_id,
            toolset=mock_toolset,
            prompt_registry=mock_prompt_registry,
            internal_event_client=mock_internal_event_client,
            description="Test agent for supervisor",
        )

        # Before binding, outputs should be populated
        assert len(component.outputs) > 0

        # Bind to supervisor
        mock_history_key = RuntimeIOKey(alias="conversation_history", factory=Mock())
        mock_output_key = RuntimeIOKey(alias="final_answer", factory=Mock())
        mock_goal_key = RuntimeIOKey(alias="goal", factory=Mock())
        mock_approval_key = RuntimeIOKey(alias="tool_approval_decision", factory=Mock())
        mock_cycle_count_key = RuntimeIOKey(alias="cycle_count", factory=Mock())
        component.bind_to_supervisor(
            conversation_history_key=mock_history_key,
            output_key=mock_output_key,
            goal_key=mock_goal_key,
            tool_approval_decision_key=mock_approval_key,
            cycle_count_key=mock_cycle_count_key,
        )

        # After binding, outputs should be empty
        assert component.outputs == ()


@pytest.mark.usefixtures(
    "mock_agent_node_cls", "mock_tool_node_cls", "mock_final_response_node_cls"
)
class TestAgentComponentToolApprovalRouter:
    """Test suite for tool approval fetch router."""

    @pytest.fixture(name="agent_component_with_tool_approval")
    def agent_component_with_tool_approval_fixture(
        self,
        component_name,
        flow_id,
        flow_type,
        user,
        prompt_id,
        prompt_version,
        mock_toolset,
        mock_prompt_registry,
        mock_internal_event_client,
    ):
        """Fixture for AgentComponent with tool approval enabled."""
        return AgentComponent(
            name=component_name,
            flow_id=flow_id,
            flow_type=flow_type,
            user=user,
            inputs=["context:user_input"],
            prompt_id=prompt_id,
            prompt_version=prompt_version,
            toolset=mock_toolset,
            prompt_registry=mock_prompt_registry,
            internal_event_client=mock_internal_event_client,
            require_tool_approval=True,
            pre_approved_tools=[],
        )

    @pytest.mark.usefixtures(
        "mock_agent_node_cls", "mock_tool_node_cls", "mock_final_response_node_cls"
    )
    def test_attach_passes_tracker_and_shared_key_to_approval_nodes(
        self,
        mock_tool_approval_request_node_cls,
        mock_tool_approval_fetch_node_cls,
        agent_component_with_tool_approval,
        mock_state_graph,
        mock_router,
        flow_id,
        flow_type,
        mock_internal_event_client,
    ):
        """Both approval nodes share one tracker (bound to the internal event client), one toolset, and the keys for the
        requested calls and their skip sources."""
        agent_component_with_tool_approval.attach(mock_state_graph, mock_router)

        request_kwargs = mock_tool_approval_request_node_cls.call_args[1]
        fetch_kwargs = mock_tool_approval_fetch_node_cls.call_args[1]

        for node_kwargs in (request_kwargs, fetch_kwargs):
            tracker = node_kwargs["tracker"]
            assert tracker._flow_id == flow_id
            assert tracker._flow_type == flow_type
            assert tracker._internal_event_client == mock_internal_event_client
        assert request_kwargs["tracker"] is fetch_kwargs["tracker"]

        assert isinstance(request_kwargs["approval_requests_key"], RuntimeIOKey)
        assert (
            request_kwargs["approval_requests_key"]
            is fetch_kwargs["approval_requests_key"]
        )
        # The fetch node replays the skip sources the request node persists and
        # confirms them against the same toolset.
        assert isinstance(request_kwargs["approval_skip_sources_key"], RuntimeIOKey)
        assert (
            request_kwargs["approval_skip_sources_key"]
            is fetch_kwargs["approval_skip_sources_key"]
        )
        assert fetch_kwargs["toolset"] is request_kwargs["toolset"]
        assert (
            fetch_kwargs["pre_approved_tools"] == request_kwargs["pre_approved_tools"]
        )

    @pytest.mark.usefixtures(
        "mock_agent_node_cls",
        "mock_final_response_node_cls",
        "mock_tool_approval_fetch_node_cls",
    )
    @pytest.mark.parametrize(
        ("environment", "halts"),
        [("chat", False), ("chat-partial", False), ("ambient", True), (None, True)],
    )
    def test_attach_halts_on_a_denied_tool_only_without_a_user(
        self,
        environment,
        halts,
        make_agent_component,
        mock_tool_node_cls,
        mock_tool_approval_request_node_cls,
        mock_state_graph,
        mock_router,
    ):
        make_agent_component(
            environment=environment, require_tool_approval=True, pre_approved_tools=[]
        ).attach(mock_state_graph, mock_router)

        assert mock_tool_node_cls.call_args[1]["halt_on_denied_tool"] is halts
        assert (
            mock_tool_approval_request_node_cls.call_args[1]["halt_on_denied_tool"]
            is halts
        )

    def test_tool_approval_fetch_router_with_tool_message_routes_to_agent(
        self,
        agent_component_with_tool_approval,
        mock_state_graph,
        mock_router,
        base_flow_state,
        component_name,
    ):
        """Test that ToolMessage after approval fetch routes to agent (REJECT case)."""
        # Create state with ToolMessage (rejection)
        mock_tool_message = Mock(spec=ToolMessage)
        mock_tool_message.tool_call_id = "test_call_123"
        mock_tool_message.content = "Tool execution was rejected by user."

        state_with_tool_message = base_flow_state.copy()
        state_with_tool_message[FlowStateKeys.CONVERSATION_HISTORY] = {
            component_name: [mock_tool_message]
        }
        # Add approval decision to context (nested under component name)
        state_with_tool_message[FlowStateKeys.CONTEXT][component_name] = {
            "tool_approval_decision": "reject"
        }

        agent_component_with_tool_approval.attach(mock_state_graph, mock_router)

        # Get the tool approval fetch router function
        router_calls = mock_state_graph.add_conditional_edges.call_args_list
        approval_fetch_router_call = next(
            call
            for call in router_calls
            if call[0][0] == f"{component_name}#tool_approval_fetch"
        )
        router_function = approval_fetch_router_call[0][1]

        # Test the routing behavior - should route to agent
        result = router_function(state_with_tool_message)
        assert result == f"{component_name}#agent"

    def test_tool_approval_fetch_router_with_human_message_routes_to_agent(
        self,
        agent_component_with_tool_approval,
        mock_state_graph,
        mock_router,
        base_flow_state,
        component_name,
    ):
        """Test that HumanMessage after approval fetch routes to agent (MODIFY case)."""
        # Create state with HumanMessage (rejection with feedback)
        mock_human_message = Mock(spec=HumanMessage)
        mock_human_message.content = "Please use a different approach"

        state_with_human_message = base_flow_state.copy()
        state_with_human_message[FlowStateKeys.CONVERSATION_HISTORY] = {
            component_name: [mock_human_message]
        }
        # Add approval decision to context (MODIFY case, nested under component name)
        state_with_human_message[FlowStateKeys.CONTEXT][component_name] = {
            "tool_approval_decision": "modify"
        }

        agent_component_with_tool_approval.attach(mock_state_graph, mock_router)

        # Get the tool approval fetch router function
        router_calls = mock_state_graph.add_conditional_edges.call_args_list
        approval_fetch_router_call = next(
            call
            for call in router_calls
            if call[0][0] == f"{component_name}#tool_approval_fetch"
        )
        router_function = approval_fetch_router_call[0][1]

        # Test the routing behavior - should route to agent
        result = router_function(state_with_human_message)
        assert result == f"{component_name}#agent"

    def test_tool_approval_fetch_router_with_ai_message_routes_to_tools(
        self,
        agent_component_with_tool_approval,
        mock_state_graph,
        mock_router,
        base_flow_state,
        component_name,
        mock_other_tool_call,
    ):
        """Test that AIMessage with tool_calls after approval routes to tools (APPROVE case)."""
        # Create state with AIMessage with tool calls (approval)
        mock_ai_message = Mock(spec=AIMessage)
        mock_ai_message.tool_calls = [mock_other_tool_call]

        state_with_ai_message = base_flow_state.copy()
        state_with_ai_message[FlowStateKeys.CONVERSATION_HISTORY] = {
            component_name: [mock_ai_message]
        }
        # Add approval decision to context (APPROVE case, nested under component name)
        state_with_ai_message[FlowStateKeys.CONTEXT][component_name] = {
            "tool_approval_decision": "approve"
        }

        agent_component_with_tool_approval.attach(mock_state_graph, mock_router)

        # Get the tool approval fetch router function
        router_calls = mock_state_graph.add_conditional_edges.call_args_list
        approval_fetch_router_call = next(
            call
            for call in router_calls
            if call[0][0] == f"{component_name}#tool_approval_fetch"
        )
        router_function = approval_fetch_router_call[0][1]

        # Test the routing behavior - should route to tools
        result = router_function(state_with_ai_message)
        assert result == f"{component_name}#tools"

    def test_tool_approval_fetch_router_with_empty_history_raises_error(
        self,
        agent_component_with_tool_approval,
        mock_state_graph,
        mock_router,
        base_flow_state,
        component_name,
    ):
        """Test that empty conversation history raises RoutingError."""
        state_with_empty_history = base_flow_state.copy()
        state_with_empty_history[FlowStateKeys.CONVERSATION_HISTORY] = {
            component_name: []
        }

        agent_component_with_tool_approval.attach(mock_state_graph, mock_router)

        # Get the tool approval fetch router function
        router_calls = mock_state_graph.add_conditional_edges.call_args_list
        approval_fetch_router_call = next(
            call
            for call in router_calls
            if call[0][0] == f"{component_name}#tool_approval_fetch"
        )
        router_function = approval_fetch_router_call[0][1]

        # Test the routing behavior - should raise RoutingError for missing approval decision
        with pytest.raises(
            RoutingError,
            match="No approval decision found in state",
        ):
            router_function(state_with_empty_history)

    def test_agent_node_router_with_pending_tool_calls_routes_to_approval_request(
        self,
        agent_component_with_tool_approval,
        flow_state_with_tool_calls,
        component_name,
    ):
        """With approval required, pending tool calls route to the approval request node."""
        result = agent_component_with_tool_approval._agent_node_router(
            flow_state_with_tool_calls
        )
        assert result == f"{component_name}#tool_approval_request"

    @pytest.mark.parametrize(
        ("status", "expected_role"),
        [
            (WorkflowStatusEnum.TOOL_CALL_APPROVAL_REQUIRED, "tool_approval_fetch"),
            (WorkflowStatusEnum.EXECUTION, "tools"),
        ],
    )
    def test_tool_approval_request_router_routes_by_status(
        self,
        agent_component_with_tool_approval,
        base_flow_state,
        component_name,
        status,
        expected_role,
    ):
        """The request router routes to fetch when approval is pending, else to tools."""
        state = {**base_flow_state, "status": status}
        result = agent_component_with_tool_approval._tool_approval_request_router(state)
        assert result == f"{component_name}#{expected_role}"

    def test_attach_wires_approval_request_node_for_attribution(
        self,
        agent_component_with_tool_approval,
        mock_state_graph,
        mock_router,
        component_name,
        bind_as_subagent,
    ):
        """This package inlines its own copy of the wiring, predating the v1 base method."""
        component = agent_component_with_tool_approval
        session_id_key = bind_as_subagent(component)

        with patch(
            "duo_workflow_service.agent_platform.experimental.components."
            "agent.component.ToolApprovalRequestNode"
        ) as mock_cls:
            mock_cls.return_value.name = f"{component_name}#tool_approval_request"
            component.attach(mock_state_graph, mock_router)

        call_kwargs = mock_cls.call_args[1]
        assert call_kwargs["session_id_key"] is session_id_key
        assert call_kwargs["ui_history"].events == [
            UILogEventsAgent.ON_TOOL_APPROVAL_REQUEST
        ]
        # pylint: disable=protected-access
        assert call_kwargs["ui_history"].log._ui_roles_as == MessageTypeEnum.REQUEST
        # pylint: enable=protected-access

    def test_attach_wires_approval_fetch_node_for_attribution(
        self,
        agent_component_with_tool_approval,
        mock_state_graph,
        mock_router,
        component_name,
        bind_as_subagent,
    ):
        """The user's feedback entry stays attributed on this package's inlined wiring too."""
        component = agent_component_with_tool_approval
        session_id_key = bind_as_subagent(component)

        with patch(
            "duo_workflow_service.agent_platform.experimental.components."
            "agent.component.ToolApprovalFetchNode"
        ) as mock_cls:
            mock_cls.return_value.name = f"{component_name}#tool_approval_fetch"
            component.attach(mock_state_graph, mock_router)

        call_kwargs = mock_cls.call_args[1]
        assert call_kwargs["session_id_key"] is session_id_key
        assert call_kwargs["ui_history"].events == [
            UILogEventsAgent.ON_TOOL_APPROVAL_FEEDBACK
        ]
        # pylint: disable=protected-access
        assert call_kwargs["ui_history"].log._ui_roles_as == MessageTypeEnum.USER
        assert call_kwargs["ui_history"].log._success_status is None

        rejection_ui_history = call_kwargs["rejection_ui_history"]
        assert rejection_ui_history.events == [
            UILogEventsAgent.ON_TOOL_EXECUTION_FAILED
        ]
        assert rejection_ui_history.log._component_name == component_name
        assert rejection_ui_history.log._ui_roles_as == MessageTypeEnum.TOOL
        # pylint: enable=protected-access


# ---------------------------------------------------------------------------
# Tests for _agent_node_invoke_config TAG_NOSTREAM logic
# ---------------------------------------------------------------------------


class TestAgentNodeInvokeConfig:
    """Tests that _agent_node_invoke_config returns the correct config based on ui_log_events."""

    @pytest.mark.parametrize(
        ("ui_log_events", "expected_config"),
        [
            (
                [
                    UILogEventsAgent.ON_AGENT_FINAL_ANSWER,
                    UILogEventsAgent.ON_AGENT_REASONING,
                ],
                AgentComponentBase.STREAMING_ENABLED_CONFIG,
            ),
            ([], AgentComponentBase.STREAMING_DISABLED_CONFIG),
            (
                [UILogEventsAgent.ON_AGENT_FINAL_ANSWER],
                AgentComponentBase.STREAMING_DISABLED_CONFIG,
            ),
            (
                [UILogEventsAgent.ON_AGENT_REASONING],
                AgentComponentBase.STREAMING_DISABLED_CONFIG,
            ),
            (
                [UILogEventsAgent.ON_TOOL_EXECUTION_SUCCESS],
                AgentComponentBase.STREAMING_DISABLED_CONFIG,
            ),
        ],
        ids=[
            "both_events_enabled",
            "no_events",
            "only_final_answer",
            "only_reasoning",
            "tool_event_only",
        ],
    )
    def test_invoke_config_based_on_ui_log_events(
        self,
        component_name,
        flow_id,
        flow_type,
        user,
        prompt_id,
        mock_toolset,
        mock_prompt_registry,
        mock_internal_event_client,
        ui_log_events,
        expected_config,
    ):
        """_agent_node_invoke_config returns STREAMING_ENABLED_CONFIG only when both events declared."""
        component = AgentComponent(
            name=component_name,
            flow_id=flow_id,
            flow_type=flow_type,
            user=user,
            inputs=[],
            prompt_id=prompt_id,
            toolset=mock_toolset,
            prompt_registry=mock_prompt_registry,
            internal_event_client=mock_internal_event_client,
            ui_log_events=ui_log_events,
        )
        assert component._agent_node_invoke_config() == expected_config


class TestAgentComponentMaxCycles:
    """Test suite for AgentComponentBase max_cycles field and validator."""

    def test_max_cycles_default_is_fixed(self, make_agent_component):
        """max_cycles defaults to a fixed value, independent of RECURSION_LIMIT."""
        component = make_agent_component()
        assert component.max_cycles == AgentComponentBase._DEFAULT_MAX_CYCLES

    @pytest.mark.parametrize("max_cycles", [1, 5, 100])
    def test_max_cycles_valid_values(self, make_agent_component, max_cycles):
        """max_cycles accepts any positive integer."""
        component = make_agent_component(max_cycles=max_cycles)
        assert component.max_cycles == max_cycles

    @pytest.mark.parametrize("max_cycles", [0, -1, -100])
    def test_max_cycles_rejects_non_positive(self, make_agent_component, max_cycles):
        """max_cycles must be at least 1; zero or negative raises ValidationError."""
        with pytest.raises(ValidationError, match="max_cycles must be at least 1"):
            make_agent_component(max_cycles=max_cycles)

    def test_cycle_count_key_initialized(self, make_agent_component, component_name):
        """_cycle_count_key is initialized as a component-scoped RuntimeIOKey."""
        component = make_agent_component()
        key = component._cycle_count_key
        assert isinstance(key, RuntimeIOKey)
        # Resolve the factory (state unused for standalone default) and inspect the concrete IOKey
        resolved = key.to_iokey({})
        assert resolved.target == "context"
        subkeys = list(resolved.subkeys or [])
        assert component_name in subkeys
        assert "cycle_count" in subkeys


class TestAgentComponentMaxWrapUpRetries:
    """Test suite for AgentComponentBase max_wrap_up_retries field and validator."""

    def test_max_wrap_up_retries_default_is_three(self, make_agent_component):
        """max_wrap_up_retries defaults to 3."""
        component = make_agent_component()
        assert component.max_wrap_up_retries == 3

    @pytest.mark.parametrize("max_wrap_up_retries", [1, 3, 10])
    def test_max_wrap_up_retries_valid_values(
        self, make_agent_component, max_wrap_up_retries
    ):
        """max_wrap_up_retries accepts any positive integer."""
        component = make_agent_component(max_wrap_up_retries=max_wrap_up_retries)
        assert component.max_wrap_up_retries == max_wrap_up_retries

    @pytest.mark.parametrize("max_wrap_up_retries", [0, -1, -5])
    def test_max_wrap_up_retries_rejects_non_positive(
        self, make_agent_component, max_wrap_up_retries
    ):
        """max_wrap_up_retries must be at least 1; zero or negative raises ValidationError."""
        with pytest.raises(
            ValidationError, match="max_wrap_up_retries must be at least 1"
        ):
            make_agent_component(max_wrap_up_retries=max_wrap_up_retries)

    @pytest.mark.usefixtures("mock_tool_node_cls", "mock_final_response_node_cls")
    def test_attach_passes_max_wrap_up_retries_to_agent_node(
        self,
        make_agent_component,
        mock_agent_node_cls,
        mock_state_graph,
        mock_router,
    ):
        """Attach() forwards max_wrap_up_retries to AgentNode."""
        component = make_agent_component(max_wrap_up_retries=5)
        component.attach(mock_state_graph, mock_router)

        call_kwargs = mock_agent_node_cls.call_args[1]
        assert call_kwargs["cycle_budget"].max_wrap_up_retries == 5

    @pytest.mark.usefixtures("mock_tool_node_cls", "mock_final_response_node_cls")
    @pytest.mark.parametrize(
        "max_cycles, expected_offset",
        [
            (280, 10),  # default budget: warned ten cycles out, as in v1
            (22, 10),  # first threshold where the 10-cycle cap wins
            (11, 5),  # half the budget while that is below the default
            (2, 1),  # floored: a tight budget is still warned
            (1, None),  # no cycle left to warn on
        ],
    )
    def test_attach_passes_iteration_warning_offset_to_agent_node(
        self,
        make_agent_component,
        mock_agent_node_cls,
        mock_state_graph,
        mock_router,
        max_cycles,
        expected_offset,
    ):
        """Attach() schedules the approaching-limit warning with v1's default offset."""
        component = make_agent_component(max_cycles=max_cycles)
        component.attach(mock_state_graph, mock_router)

        cycle_budget = mock_agent_node_cls.call_args[1]["cycle_budget"]
        assert cycle_budget.max_cycles == max_cycles
        assert cycle_budget.iteration_warning_offset == expected_offset


class TestAgentComponentCompaction:
    """Test suite for AgentComponent compaction configuration."""

    def test_compaction_default_is_true(self, make_agent_component):
        """Test that compaction defaults to True."""
        component = make_agent_component()
        assert component.compaction is True

    def test_compaction_accepts_explicit_false(self, make_agent_component):
        """Test that compaction can be explicitly disabled."""
        component = make_agent_component(compaction=False)
        assert component.compaction is False


class TestWebSearchBinding:
    """`_build_prompt` offers the provider-native web search for `enable_web_search` only when the opt-in, the
    dependency_bump_web_search flag and the client's `web_search` capability are all present.

    The prompt template learns from the binding whether the model can search.
    """

    _MODULE = (
        "duo_workflow_service.agent_platform.experimental.components.agent.component"
    )

    @pytest.mark.parametrize(
        ("enabled", "flags_on", "client_capable", "expect_bound"),
        [
            (True, {FeatureFlag.DEPENDENCY_BUMP_WEB_SEARCH}, True, True),
            (False, {FeatureFlag.DEPENDENCY_BUMP_WEB_SEARCH}, True, False),
            (True, set(), True, False),
            (True, {FeatureFlag.DEPENDENCY_BUMP_WEB_SEARCH}, False, False),
        ],
        ids=["all_gates", "flow_opt_in_off", "kill_switch_off", "client_not_capable"],
    )
    def test_web_search_binding_is_gated(
        self,
        make_agent_component,
        mock_prompt_registry,
        enabled,
        flags_on,
        client_capable,
        expect_bound,
    ):
        component = make_agent_component(enable_web_search=enabled)

        with (
            patch(
                f"{self._MODULE}.is_feature_enabled",
                side_effect=lambda flag: flag in flags_on,
            ),
            patch(
                f"{self._MODULE}.is_client_capable",
                side_effect=lambda capability: (
                    client_capable and capability == "web_search"
                ),
            ),
        ):
            component._build_prompt(tools=[], tool_choice="auto")

        call_kwargs = mock_prompt_registry.get_on_behalf.call_args.kwargs
        if expect_bound:
            assert call_kwargs["bind_tools_params"] == {"web_search_options": {}}
        else:
            assert "bind_tools_params" not in call_kwargs

    def test_web_search_binding_carries_the_denylist(
        self, make_agent_component, mock_prompt_registry
    ):
        component = make_agent_component(
            enable_web_search=True, web_search_blocked_domains=["evil.com"]
        )

        with (
            patch(f"{self._MODULE}.is_feature_enabled", return_value=True),
            patch(f"{self._MODULE}.is_client_capable", return_value=True),
        ):
            component._build_prompt(tools=[], tool_choice="auto")

        call_kwargs = mock_prompt_registry.get_on_behalf.call_args.kwargs
        assert call_kwargs["bind_tools_params"] == {
            "web_search_options": {"blocked_domains": ["evil.com"]}
        }

    @pytest.mark.parametrize("binds_web_search", [True, False])
    def test_tools_enabled_web_search_follows_the_binding(
        self, make_agent_component, binds_web_search
    ):
        """A model with no route gets nothing bound, so the template must not describe search."""
        component = make_agent_component()

        tools_enabled = component._tools_enabled(
            Mock(binds_web_search=binds_web_search)
        )

        assert tools_enabled["web_search"] is binds_web_search

    @pytest.mark.parametrize("in_toolset", [True, False])
    def test_tools_enabled_run_command_follows_toolset_membership(
        self, make_agent_component, mock_toolset, in_toolset
    ):
        """`run_command` reaches the toolset only when Rails grants the `run_commands` privilege, so membership is the
        whole answer -- it is what decides whether the prompt describes the tool or its fallback."""
        # keyed rather than blanket-True: checking membership of the wrong tool name
        # would answer False here and fail the assertion
        mock_toolset.__contains__ = Mock(
            side_effect=lambda name: in_toolset and name == "run_command"
        )
        component = make_agent_component()

        tools_enabled = component._tools_enabled(Mock(binds_web_search=False))

        assert tools_enabled["run_command"] is in_toolset
