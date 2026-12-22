# pylint: disable=too-many-lines,file-naming-for-tests
"""Test suite for AgentComponent class."""

from typing import Any, ClassVar, Literal, Mapping, Optional
from unittest.mock import AsyncMock, Mock, patch

import pytest
from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage, ToolMessage
from langchain_core.tools import BaseTool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, StateGraph
from langgraph.types import Command
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from ai_gateway.response_schemas import (
    BaseResponseSchemaRegistry,
    InlineResponseSchemaRegistry,
)
from ai_gateway.response_schemas.base import BaseAgentOutput
from ai_gateway.response_schemas.registry import ResponseSchemaRegistry
from duo_workflow_service.agent_platform.constants import RECURSION_LIMIT
from duo_workflow_service.agent_platform.core.inbox import Address, Claimant
from duo_workflow_service.agent_platform.utils.exceptions import (
    ModelRefusalError,
    NotifiableAgentException,
    ToolApprovalUnavailableError,
)
from duo_workflow_service.agent_platform.v1.components.agent.component import (
    AgentComponent,
    AgentComponentBase,
    MaxCyclesConfig,
    RoutingError,
    _toolset_completion_guard,
)
from duo_workflow_service.agent_platform.v1.components.agent.nodes._recovery import (
    InterruptedCallSettler,
)
from duo_workflow_service.agent_platform.v1.components.agent.nodes.agent_node import (
    AgentStuckError,
)
from duo_workflow_service.agent_platform.v1.components.agent.ui_log import (
    UILogEventsAgent,
)
from duo_workflow_service.agent_platform.v1.state import (
    FlowEvent,
    FlowEventType,
    FlowState,
    FlowStateKeys,
    RuntimeIOKey,
)
from duo_workflow_service.agent_platform.v1.state.base import IOKey, NoneIOKey
from duo_workflow_service.agent_platform.v1.ui_log import UIHistory
from duo_workflow_service.checkpointer.notifier import UserInterface
from duo_workflow_service.conversation.history_optimizer.schema import (
    CompactionConfig,
)
from duo_workflow_service.entities import MessageTypeEnum
from duo_workflow_service.entities.state import ToolStatus, WorkflowStatusEnum
from duo_workflow_service.tools.toolset import OnApprovalNeeded, Toolset
from lib.context import client_capabilities
from lib.feature_flags import FeatureFlag
from tests.duo_workflow_service.ui_chat_log_contract import (
    assert_client_valid_tool_info,
)


@pytest.fixture(autouse=True)
def prepare_container(  # pylint: disable=unused-argument  # fixture-on-fixture ordering dep
    mock_duo_workflow_service_container,
):
    """Native web calls are tracked through the wired internal events client."""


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
    prompt_id,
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
            "prompt_id": prompt_id,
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
        "duo_workflow_service.agent_platform.v1.components.agent.component.AgentNode"
    ) as mock_cls:
        mock_agent_node = Mock()
        mock_agent_node.name = f"{component_name}#agent"
        mock_cls.return_value = mock_agent_node

        yield mock_cls


@pytest.fixture(name="mock_tool_node_cls")
def mock_tool_node_cls_fixture(component_name):
    """Fixture for mocked ToolNode class."""
    with patch(
        "duo_workflow_service.agent_platform.v1.components.agent.component.ToolNode"
    ) as mock_cls:
        mock_tool_node = Mock()
        mock_tool_node.name = f"{component_name}#tools"
        mock_cls.return_value = mock_tool_node

        yield mock_cls


@pytest.fixture(name="mock_final_response_node_cls")
def mock_final_response_node_cls_fixture(component_name):
    """Fixture for mocked FinalResponseNode class."""
    with patch(
        "duo_workflow_service.agent_platform.v1.components.agent.component.FinalResponseNode"
    ) as mock_cls:
        mock_final_response_node = Mock()
        mock_final_response_node.name = f"{component_name}#final_response"
        mock_cls.return_value = mock_final_response_node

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

    def test_inline_schema_with_explicit_title(
        self,
        component_name,
        flow_id,
        flow_type,
        user,
        mock_toolset,
        mock_prompt_registry,
        mock_internal_event_client,
    ):
        """Inline schema with an explicit title uses that title as tool_title."""
        schema_with_title = {
            "title": "my_custom_tool",
            "type": "object",
            "properties": {"value": {"type": "string"}},
            "required": ["value"],
        }
        registry = InlineResponseSchemaRegistry(ResponseSchemaRegistry())
        registry.register_schema("my_schema_id", schema_with_title)

        mock_toolset.__contains__ = lambda self, name: name != "my_custom_tool"

        class ConcreteBase(AgentComponentBase):
            pass

        component = ConcreteBase(
            name=component_name,
            flow_id=flow_id,
            flow_type=flow_type,
            user=user,
            inputs=["context:user_input"],
            prompt_id="test_prompt",
            toolset=mock_toolset,
            prompt_registry=mock_prompt_registry,
            internal_event_client=mock_internal_event_client,
            schema_registry=registry,
            response_schema_id="my_schema_id",
        )
        assert component._response_schema.tool_title == "my_custom_tool"

    def test_inline_schema_tool_collision_raises(
        self,
        component_name,
        flow_id,
        flow_type,
        user,
        mock_prompt_registry,
        mock_internal_event_client,
        inline_schema_registry,
    ):
        """Inline schema tool_title colliding with an existing tool raises ValueError."""
        inline_schema_id = self.INLINE_SCHEMA_ID
        colliding_toolset = Mock(spec=Toolset)
        colliding_toolset.__contains__ = lambda _self, name: name == inline_schema_id

        class ConcreteBase(AgentComponentBase):
            pass

        with pytest.raises(ValueError, match="collides with existing tool"):
            ConcreteBase(
                name=component_name,
                flow_id=flow_id,
                flow_type=flow_type,
                user=user,
                inputs=["context:user_input"],
                prompt_id="test_prompt",
                toolset=colliding_toolset,
                prompt_registry=mock_prompt_registry,
                internal_event_client=mock_internal_event_client,
                schema_registry=inline_schema_registry,
                response_schema_id=self.INLINE_SCHEMA_ID,
            )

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

    async def _run_graph_with_replies(  # pylint: disable=too-many-arguments,too-many-positional-arguments
        self,
        replies,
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
        """Run a schema agent (default max_cycles) in a real graph; return the prompt mock."""
        mock_toolset.__contains__ = lambda _self, name: name != self.INLINE_SCHEMA_ID
        prompt = mock_prompt_registry.get_on_behalf.return_value
        prompt.ainvoke = AsyncMock(side_effect=replies)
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
        await graph.compile().ainvoke(
            base_flow_state, config={"recursion_limit": RECURSION_LIMIT}
        )
        return prompt

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "content", ["thinking...", [], ""], ids=["text", "empty_list", "empty_string"]
    )
    async def test_text_only_replies_stop_the_agent_before_max_cycles(
        self, content, request, base_flow_state
    ):
        """A model that only replies in text, or empty, is stopped after 4 calls, not max_cycles + 2 (282)."""
        replies = [AIMessage(content=content) for _ in range(300)]
        with pytest.raises(
            AgentStuckError, match="replied in text without calling a tool 4 times"
        ):
            await self._run_graph_with_replies(
                replies,
                **self._graph_fixtures(request),
                base_flow_state=base_flow_state,
            )
        prompt = request.getfixturevalue(
            "mock_prompt_registry"
        ).get_on_behalf.return_value
        assert prompt.ainvoke.await_count == 4
        request_lengths = [
            len(call.kwargs["input"]["history"])
            for call in prompt.ainvoke.await_args_list
        ]
        # The persisted nudge makes each request differ, even when an empty reply is dropped.
        assert request_lengths == sorted(set(request_lengths))

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "text_turns", [2, 3], ids=["below_the_cap", "after_the_wrap_up"]
    )
    async def test_text_only_replies_then_final_answer_succeed(
        self, text_turns, request, base_flow_state
    ):
        """Deliberation turns, then the schema call, complete normally, including in reply to the wrap-up."""
        final = AIMessage(
            content="",
            tool_calls=[
                {
                    "id": "final",
                    "name": self.INLINE_SCHEMA_ID,
                    "args": {"summary": "done", "score": 5},
                }
            ],
        )
        replies = [AIMessage(content="thinking...") for _ in range(text_turns)]
        prompt = await self._run_graph_with_replies(
            [*replies, final],
            **self._graph_fixtures(request),
            base_flow_state=base_flow_state,
        )
        assert prompt.ainvoke.await_count == text_turns + 1
        last_request = prompt.ainvoke.await_args_list[-1].kwargs["input"]["history"]
        assert ("maximum number of iterations" in last_request[-1].content) is (
            text_turns == 3
        )

    @pytest.mark.asyncio
    async def test_refusal_stops_a_schema_agent(self, request, base_flow_state):
        """In schema mode a turn without tool calls loops back to the agent, so the refusal must stop it there."""
        refused = AIMessage(
            content=[{"type": "thinking", "thinking": "", "signature": "sig"}],
            response_metadata={"stop_reason": "refusal"},
        )
        with pytest.raises(ModelRefusalError):
            await self._run_graph_with_replies(
                [refused for _ in range(10)],
                **self._graph_fixtures(request),
                base_flow_state=base_flow_state,
            )
        prompt = request.getfixturevalue(
            "mock_prompt_registry"
        ).get_on_behalf.return_value
        assert prompt.ainvoke.await_count == 1

    @pytest.mark.asyncio
    async def test_content_filter_on_every_turn_stops_with_refusal(
        self, request, base_flow_state
    ):
        """Blocked turns are retried up to the wrap-up turn, then stop the agent as a refusal, not as stuck."""
        filtered = [
            AIMessage(content="", response_metadata={"finish_reason": "content_filter"})
            for _ in range(10)
        ]
        with pytest.raises(ModelRefusalError):
            await self._run_graph_with_replies(
                filtered,
                **self._graph_fixtures(request),
                base_flow_state=base_flow_state,
            )
        prompt = request.getfixturevalue(
            "mock_prompt_registry"
        ).get_on_behalf.return_value
        assert prompt.ainvoke.await_count == 4

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "filtered_turns", [1, 3], ids=["first_retry", "wrap_up_turn"]
    )
    async def test_content_filter_then_final_answer_succeed(
        self, filtered_turns, request, base_flow_state
    ):
        """The content filter sometimes lets a retry through, so a later final answer still completes."""
        final = AIMessage(
            content="",
            tool_calls=[
                {
                    "id": "final",
                    "name": self.INLINE_SCHEMA_ID,
                    "args": {"summary": "done", "score": 5},
                }
            ],
        )
        filtered = [
            AIMessage(content="", response_metadata={"finish_reason": "content_filter"})
            for _ in range(filtered_turns)
        ]
        prompt = await self._run_graph_with_replies(
            [*filtered, final],
            **self._graph_fixtures(request),
            base_flow_state=base_flow_state,
        )
        assert prompt.ainvoke.await_count == filtered_turns + 1

    @staticmethod
    def _graph_fixtures(request):
        return {
            name: request.getfixturevalue(name)
            for name in (
                "component_name",
                "flow_id",
                "flow_type",
                "user",
                "mock_toolset",
                "mock_prompt_registry",
                "mock_internal_event_client",
                "inline_schema_registry",
            )
        }


class TestAgentComponentModelRefusal:
    """A refused turn through a real compiled graph: the component, AgentNode and FinalResponseNode are real.

    Only the model call is faked, with the shape of a real refusal from session 10869437 (gitlab-lsp#3537): an empty
    thinking block and ``stop_reason: "refusal"``.
    """

    @staticmethod
    def _empty_turn(response_metadata: dict) -> AIMessage:
        return AIMessage(
            content=[{"type": "thinking", "thinking": "", "signature": "sig"}],
            response_metadata=response_metadata,
        )

    @staticmethod
    async def _run(make_agent_component, mock_prompt_registry, base_flow_state, reply):
        prompt = mock_prompt_registry.get_on_behalf.return_value
        prompt.ainvoke = AsyncMock(return_value=reply)
        component = make_agent_component(inputs=["context:user_input"])
        router = Mock()
        router.route.return_value = END
        graph = StateGraph(FlowState)
        component.attach(graph, router)
        graph.set_entry_point(component.__entry_hook__())
        compiled = graph.compile()
        return (
            prompt,
            router,
            compiled.ainvoke(
                base_flow_state, config={"recursion_limit": RECURSION_LIMIT}
            ),
        )

    @pytest.mark.asyncio
    async def test_refusal_stops_the_flow(
        self, make_agent_component, mock_prompt_registry, base_flow_state
    ):
        """The refusal raises ModelRefusalError: no retry, no final answer, the router is never reached."""
        prompt, router, run = await self._run(
            make_agent_component,
            mock_prompt_registry,
            base_flow_state,
            self._empty_turn(
                {
                    "stop_reason": "refusal",
                    "stop_details": {"type": "refusal", "category": "cyber"},
                }
            ),
        )

        with pytest.raises(ModelRefusalError) as exc_info:
            await run

        assert "refusal category: cyber" in exc_info.value.internal_detail
        prompt.ainvoke.assert_awaited_once()
        router.route.assert_not_called()

    @pytest.mark.asyncio
    async def test_same_empty_turn_without_refusal_still_ends_the_turn(
        self,
        make_agent_component,
        mock_prompt_registry,
        base_flow_state,
        component_name,
    ):
        """Control: only the refusal changes behavior; the same empty turn with end_turn still completes."""
        _, router, run = await self._run(
            make_agent_component,
            mock_prompt_registry,
            base_flow_state,
            self._empty_turn({"stop_reason": "end_turn"}),
        )

        result = await run

        assert result["context"][component_name]["final_answer"] == ""
        router.route.assert_called_once()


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
            model_metadata=None,
            tools=mock_toolset.bindable,
            tool_choice="auto",
            is_graph_node=True,
            track_event=True,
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
        assert "conversation_history_key" in agent_call_kwargs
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
        # Wiring guard: attach passes the resolved per-agent limit through.
        assert "max_context_tokens" in agent_call_kwargs
        # In all parametrized cases here the component is not streaming-eligible
        # (requires both ON_AGENT_FINAL_ANSWER and ON_AGENT_REASONING), so
        # invoke_config carries STREAMING_DISABLED_CONFIG.
        assert (
            agent_call_kwargs["invoke_config"]
            == AgentComponentBase.STREAMING_DISABLED_CONFIG
        )

        # Verify ToolNode creation
        mock_tool_node_cls.assert_called_once()
        tool_call_kwargs = mock_tool_node_cls.call_args[1]
        tracker = tool_call_kwargs["tracker"]
        assert tool_call_kwargs["name"] == f"{component_name}#tools"
        assert "conversation_history_key" in tool_call_kwargs
        assert tool_call_kwargs["toolset"] == mock_toolset
        assert tracker._flow_id == flow_id
        assert tracker._flow_type == flow_type
        assert tracker._internal_event_client == mock_internal_event_client
        # Tool Node UI logging
        assert "ui_history" in tool_call_kwargs
        assert isinstance(tool_call_kwargs["ui_history"], UIHistory)
        assert tool_call_kwargs["ui_history"].events == ui_log_events
        # Both settle the cards of the calls a stopped turn left open, so they share the one the component built.
        settler = agent_call_kwargs["interrupted_call_settler"]
        assert isinstance(settler, InterruptedCallSettler)
        assert tool_call_kwargs["interrupted_call_settler"] is settler

        # Verify FinalResponseNode creation
        mock_final_response_node_cls.assert_called_once()
        final_call_kwargs = mock_final_response_node_cls.call_args[1]
        assert final_call_kwargs["name"] == f"{component_name}#final_response"
        assert final_call_kwargs["component_name"] == component_name
        assert "conversation_history_key" in final_call_kwargs
        assert "output_key" in final_call_kwargs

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
        with pytest.raises(NotifiableAgentException) as exc_info:
            router_function(base_flow_state)

        assert (
            "Conversation history not found for key" in exc_info.value.internal_detail
        )
        assert (
            "Conversation history not found for key" in exc_info.value.internal_detail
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
        mock_state_graph,
        mock_router,
        mock_prompt_registry,
    ):
        """A response schema is bound with "auto" so the agent can still deliberate in text."""
        agent_component_with_custom_schema.attach(mock_state_graph, mock_router)

        _, kwargs = mock_prompt_registry.get_on_behalf.call_args_list[0]
        assert kwargs["tool_choice"] == "auto"

    @pytest.mark.usefixtures("mock_tool_node_cls", "mock_final_response_node_cls")
    def test_schema_mode_binds_only_the_schema_tool_for_wrap_up(
        self,
        agent_component_with_custom_schema,
        mock_agent_node_cls,
        mock_state_graph,
        mock_router,
        mock_prompt_registry,
        mock_schema_registry,
    ):
        """Past max_cycles the agent gets a prompt bound to the schema tool alone, so it cannot keep exploring."""
        main_prompt, wrap_up_prompt = Mock(), Mock()
        mock_prompt_registry.get_on_behalf.side_effect = [main_prompt, wrap_up_prompt]

        agent_component_with_custom_schema.attach(mock_state_graph, mock_router)

        main_kwargs, wrap_up_kwargs = (
            call.kwargs for call in mock_prompt_registry.get_on_behalf.call_args_list
        )
        assert wrap_up_kwargs["tools"] == [mock_schema_registry.get.return_value]
        assert wrap_up_kwargs["tool_choice"] == "auto"
        # Only the main prompt records the request event.
        assert main_kwargs["track_event"] is True
        assert wrap_up_kwargs["track_event"] is False
        agent_call_kwargs = mock_agent_node_cls.call_args[1]
        assert agent_call_kwargs["prompt"] is main_prompt
        assert agent_call_kwargs["wrap_up_prompt"].prompt is wrap_up_prompt

    @pytest.mark.usefixtures("mock_tool_node_cls", "mock_final_response_node_cls")
    def test_text_mode_has_no_wrap_up_prompt(
        self,
        agent_component,
        mock_agent_node_cls,
        mock_state_graph,
        mock_router,
        mock_prompt_registry,
    ):
        """Without a schema there is no tool left to bind, so wrap-up turns keep the main prompt."""
        agent_component.attach(mock_state_graph, mock_router)

        mock_prompt_registry.get_on_behalf.assert_called_once()
        assert mock_agent_node_cls.call_args[1]["wrap_up_prompt"] is None

    def test_routing_with_non_ai_message_raises_error(
        self,
        agent_component,
        mock_state_graph,
        mock_router,
        base_flow_state,
        component_name,
    ):
        """Test that non-AIMessage raises NotifiableAgentException."""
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

        # Get the router function that was passed to add_conditional_edges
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
        mock_internal_event_client,
        schema_id,
        schema_version,
        should_raise,
        mock_schema_registry,
    ):
        """response_schema_id alone = inline mode; both = registry mode; version alone = invalid."""
        mock_schema = mock_schema_registry.get.return_value
        mock_toolset.__contains__ = lambda self, name: name != mock_schema.tool_title

        if should_raise:
            with pytest.raises(ValueError, match="requires response_schema_id"):
                AgentComponent(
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
                    schema_registry=mock_schema_registry,
                )
        else:
            component = AgentComponent(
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
                schema_registry=mock_schema_registry,
            )
            assert component.response_schema_id == schema_id
            assert component.response_schema_version == schema_version

    @pytest.mark.usefixtures("mock_state_graph", "mock_router")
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
        """Test that response schema colliding with tool name raises error."""
        # Create a mock tool with name "colliding_response_tool"
        mock_tool = Mock()
        mock_tool.name = "colliding_response_tool"
        mock_toolset.__contains__ = Mock(return_value=True)  # Simulate collision

        # Mock schema with same tool_title
        mock_schema = Mock()
        mock_schema.tool_title = "colliding_response_tool"
        mock_schema.model_fields = {}  # Add model_fields for outputs property
        mock_schema_registry.get.return_value = mock_schema

        # Override toolset to report this specific tool exists (creating actual collision)
        mock_toolset.__contains__ = lambda self, name: name == "colliding_response_tool"

        # Collision is now detected during __init__, not attach()
        with pytest.raises(ValueError, match="collides with existing tool"):
            AgentComponent(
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


class TestPromptVariableValidation:
    """Tests for validate_prompt_variable_coverage on AgentComponent."""

    def _build(
        self,
        inputs,
        required_vars,
        mock_prompt_registry,
        mock_internal_event_client,
        flow_type,
        user,
        mock_toolset,
        strict_validation=False,
    ):
        mock_prompt_registry.get_required_variables.return_value = required_vars
        return AgentComponent(
            name="comp",
            flow_id="test",
            flow_type=flow_type,
            user=user,
            inputs=inputs,
            prompt_id="p",
            toolset=mock_toolset,
            prompt_registry=mock_prompt_registry,
            internal_event_client=mock_internal_event_client,
            strict_validation=strict_validation,
        )

    def test_happy_path(
        self,
        mock_prompt_registry,
        mock_internal_event_client,
        flow_type,
        user,
        mock_toolset,
    ):
        comp = self._build(
            ["context:goal"],
            {"goal"},
            mock_prompt_registry,
            mock_internal_event_client,
            flow_type,
            user,
            mock_toolset,
        )
        assert comp is not None

    def test_missing_input_raises(
        self,
        mock_prompt_registry,
        mock_internal_event_client,
        flow_type,
        user,
        mock_toolset,
    ):
        with pytest.raises(ValidationError, match="missing input variables"):
            self._build(
                [],
                {"goal"},
                mock_prompt_registry,
                mock_internal_event_client,
                flow_type,
                user,
                mock_toolset,
            )

    def test_extra_input_without_strict_validation(
        self,
        mock_prompt_registry,
        mock_internal_event_client,
        flow_type,
        user,
        mock_toolset,
    ):
        """Extra inputs do NOT raise when strict_validation is False (default)."""
        comp = self._build(
            ["context:goal", "context:extra"],
            {"goal"},
            mock_prompt_registry,
            mock_internal_event_client,
            flow_type,
            user,
            mock_toolset,
        )
        assert comp is not None

    def test_extra_input_with_strict_validation(
        self,
        mock_prompt_registry,
        mock_internal_event_client,
        flow_type,
        user,
        mock_toolset,
    ):
        """Extra inputs raise when strict_validation is True."""
        with pytest.raises(ValidationError, match="extra input variables"):
            self._build(
                ["context:goal", "context:extra"],
                {"goal"},
                mock_prompt_registry,
                mock_internal_event_client,
                flow_type,
                user,
                mock_toolset,
                strict_validation=True,
            )

    def test_optional_inputs_excluded_from_both_required_and_extra_checks(
        self,
        mock_prompt_registry,
        mock_internal_event_client,
        flow_type,
        user,
        mock_toolset,
    ):
        # `project` IS referenced by the template (e.g. `{% if project %}`);
        # `namespace` is NOT referenced by the template.
        mock_prompt_registry.get_required_variables.return_value = {"goal", "project"}

        comp = AgentComponent(
            name="comp",
            flow_id="test",
            flow_type=flow_type,
            user=user,
            inputs=[
                "context:goal",
                {"from": "context:project", "as": "project", "optional": True},
                {"from": "context:namespace", "as": "namespace", "optional": True},
            ],
            prompt_id="p",
            toolset=mock_toolset,
            prompt_registry=mock_prompt_registry,
            internal_event_client=mock_internal_event_client,
            strict_validation=True,
        )
        assert comp is not None

    def test_optional_input_excluded_from_extra_check_in_strict_mode(
        self,
        mock_prompt_registry,
        mock_internal_event_client,
        flow_type,
        user,
        mock_toolset,
    ):
        mock_prompt_registry.get_required_variables.return_value = {"goal"}
        comp = AgentComponent(
            name="comp",
            flow_id="test",
            flow_type=flow_type,
            user=user,
            inputs=[
                "context:goal",
                {"from": "context:project", "as": "project", "optional": True},
            ],
            prompt_id="p",
            toolset=mock_toolset,
            prompt_registry=mock_prompt_registry,
            internal_event_client=mock_internal_event_client,
            strict_validation=True,
        )
        assert comp is not None

    def test_missing_required_input_still_raises_when_optional_present(
        self,
        mock_prompt_registry,
        mock_internal_event_client,
        flow_type,
        user,
        mock_toolset,
    ):
        mock_prompt_registry.get_required_variables.return_value = {
            "goal",
            "required_var",
        }
        with pytest.raises(ValidationError, match="missing input variables"):
            AgentComponent(
                name="comp",
                flow_id="test",
                flow_type=flow_type,
                user=user,
                inputs=[
                    "context:goal",
                    {"from": "context:project", "as": "project", "optional": True},
                ],
                prompt_id="p",
                toolset=mock_toolset,
                prompt_registry=mock_prompt_registry,
                internal_event_client=mock_internal_event_client,
            )


class TestAgentComponentCompaction:
    """Test suite for AgentComponent compaction configuration."""

    def test_compaction_default_is_true(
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
        """Test that compaction defaults to True."""
        component = AgentComponent(
            name=component_name,
            flow_id=flow_id,
            flow_type=flow_type,
            user=user,
            prompt_id=prompt_id,
            toolset=mock_toolset,
            prompt_registry=mock_prompt_registry,
            internal_event_client=mock_internal_event_client,
        )
        assert component.compaction is True

    def test_compaction_accepts_bool_true(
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
        """Test that compaction accepts boolean True."""
        component = AgentComponent(
            name=component_name,
            flow_id=flow_id,
            flow_type=flow_type,
            user=user,
            prompt_id=prompt_id,
            toolset=mock_toolset,
            prompt_registry=mock_prompt_registry,
            internal_event_client=mock_internal_event_client,
            compaction=True,
        )
        assert component.compaction is True

    def test_compaction_accepts_config_object(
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
        """Test that compaction accepts CompactionConfig object."""
        config = CompactionConfig(
            max_recent_messages=20,
            trim_threshold=0.8,
        )
        component = AgentComponent(
            name=component_name,
            flow_id=flow_id,
            flow_type=flow_type,
            user=user,
            prompt_id=prompt_id,
            toolset=mock_toolset,
            prompt_registry=mock_prompt_registry,
            internal_event_client=mock_internal_event_client,
            compaction=config,
        )
        assert component.compaction == config
        assert component.compaction.max_recent_messages == 20
        assert component.compaction.trim_threshold == 0.8

    @pytest.mark.parametrize(
        "compaction_value",
        [False, True, CompactionConfig()],
        ids=["disabled", "enabled_bool", "enabled_config"],
    )
    @pytest.mark.usefixtures("mock_tool_node_cls", "mock_final_response_node_cls")
    def test_attach_builds_optimizer_pipeline_from_config(
        self,
        component_name,
        flow_id,
        flow_type,
        user,
        prompt_id,
        mock_toolset,
        mock_prompt_registry,
        mock_internal_event_client,
        mock_state_graph,
        mock_router,
        compaction_value,
    ):
        """Test that attach builds the optimizer pipeline from the compaction field."""
        component = AgentComponent(
            name=component_name,
            flow_id=flow_id,
            flow_type=flow_type,
            user=user,
            prompt_id=prompt_id,
            toolset=mock_toolset,
            prompt_registry=mock_prompt_registry,
            internal_event_client=mock_internal_event_client,
            compaction=compaction_value,
        )

        with (
            patch(
                "duo_workflow_service.agent_platform.v1.components.agent.component.AgentNode"
            ) as mock_agent_node_cls,
            patch(
                "duo_workflow_service.agent_platform.v1.components.agent.component.build_history_optimizer_pipeline"
            ) as mock_build_pipeline,
        ):
            mock_agent_node = Mock()
            mock_agent_node.name = f"{component_name}#agent"
            mock_agent_node_cls.return_value = mock_agent_node

            component.attach(mock_state_graph, mock_router)

            mock_build_pipeline.assert_called_once()
            assert (
                mock_build_pipeline.call_args.kwargs["compaction"] == compaction_value
            )
            agent_call_kwargs = mock_agent_node_cls.call_args[1]
            assert (
                agent_call_kwargs["optimizer_pipeline"]
                is mock_build_pipeline.return_value
            )


class TestAgentComponentClaimant:
    """A component tells its agent which inbox messages are the agent's to take."""

    @pytest.fixture(name="claimant_of")
    def claimant_of_fixture(
        self,
        mock_agent_node_cls,
        mock_tool_node_cls,  # pylint: disable=unused-argument  # activates the node mock
        mock_final_response_node_cls,  # pylint: disable=unused-argument  # activates the node mock
        mock_router,
        base_flow_state,
    ):
        def _claimant_of(component) -> Claimant:
            component.attach(StateGraph(FlowState), mock_router)
            return mock_agent_node_cls.return_value.claimant(base_flow_state)

        return _claimant_of

    def test_a_top_level_component_takes_unaddressed_messages_and_its_own_address(
        self, make_agent_component, claimant_of, component_name
    ):
        assert claimant_of(make_agent_component()) == Claimant(
            recipient=Address.of(component_name), accepts_unaddressed=True
        )

    def test_a_subagent_bound_to_a_supervisor_takes_no_unaddressed_messages(
        self, make_agent_component, claimant_of, component_name
    ):
        component = make_agent_component(description="A test subagent.")
        component.bind_to_supervisor(
            conversation_history_key=RuntimeIOKey(
                alias="conversation_history", factory=Mock()
            ),
            output_key=RuntimeIOKey(alias="final_answer", factory=Mock()),
            goal_key=RuntimeIOKey(alias="goal", factory=Mock()),
            tool_approval_decision_key=RuntimeIOKey(
                alias="tool_approval_decision", factory=Mock()
            ),
            cycle_count_key=RuntimeIOKey(alias="cycle_count", factory=Mock()),
        )

        assert claimant_of(component) == Claimant(
            recipient=Address.of(component_name), accepts_unaddressed=False
        )

    @pytest.mark.parametrize("bound", [False, True], ids=["top_level", "bound"])
    def test_the_component_tells_its_nodes_whether_they_run_for_a_supervisor(
        self,
        make_agent_component,
        mock_agent_node_cls,
        mock_tool_node_cls,  # pylint: disable=unused-argument  # activates the node mock
        mock_final_response_node_cls,
        mock_router,
        bound,
    ):
        component = make_agent_component(description="A test subagent.")
        if bound:
            component.bind_to_supervisor(
                conversation_history_key=RuntimeIOKey(
                    alias="conversation_history", factory=Mock()
                ),
                output_key=RuntimeIOKey(alias="final_answer", factory=Mock()),
                goal_key=RuntimeIOKey(alias="goal", factory=Mock()),
                tool_approval_decision_key=RuntimeIOKey(
                    alias="tool_approval_decision", factory=Mock()
                ),
                cycle_count_key=RuntimeIOKey(alias="cycle_count", factory=Mock()),
            )

        component.attach(StateGraph(FlowState), mock_router)

        # Both nodes decide whether to yield from this one fact, and not from what the claimant would take.
        assert mock_agent_node_cls.return_value.is_subagent is bound
        assert mock_final_response_node_cls.return_value.is_subagent is bound

    @pytest.mark.parametrize(
        "renders_messages", [True, False], ids=["message_block", "no_message_block"]
    )
    def test_only_a_subagent_that_renders_messages_keeps_an_outcome(
        self,
        make_agent_component,
        mock_agent_node_cls,
        mock_tool_node_cls,  # pylint: disable=unused-argument  # activates the node mock
        mock_final_response_node_cls,
        mock_router,
        renders_messages,
    ):
        """A prompt with no `message` block never starts a delegation from its outcome, so its nodes write none."""
        component = make_agent_component(description="A test subagent.")
        outcome_key = RuntimeIOKey(alias="outcome", factory=Mock())
        component.bind_to_supervisor(
            conversation_history_key=RuntimeIOKey(
                alias="conversation_history", factory=Mock()
            ),
            output_key=RuntimeIOKey(alias="final_answer", factory=Mock()),
            goal_key=RuntimeIOKey(alias="goal", factory=Mock()),
            tool_approval_decision_key=RuntimeIOKey(
                alias="tool_approval_decision", factory=Mock()
            ),
            cycle_count_key=RuntimeIOKey(alias="cycle_count", factory=Mock()),
            outcome_key=outcome_key,
        )
        prompt = Mock(message_tpl=Mock() if renders_messages else None)

        with patch.object(type(component), "_build_prompt", return_value=prompt):
            component.attach(StateGraph(FlowState), mock_router)

        expected = outcome_key if renders_messages else None
        assert mock_agent_node_cls.return_value.outcome_key is expected
        assert mock_final_response_node_cls.return_value.outcome_key is expected

    def test_an_undelivered_delegation_goes_to_the_final_response(
        self, make_agent_component, component_name
    ):
        """The agent wrote nothing to its history, so the usual route would find no message to read."""
        component = make_agent_component(description="A test subagent.")
        outcome = IOKey(target="context", subkeys=["outcome"], optional=True)
        component.bind_to_supervisor(
            conversation_history_key=RuntimeIOKey(
                alias="conversation_history", factory=Mock()
            ),
            output_key=RuntimeIOKey(alias="final_answer", factory=Mock()),
            goal_key=RuntimeIOKey(alias="goal", factory=Mock()),
            tool_approval_decision_key=RuntimeIOKey(
                alias="tool_approval_decision", factory=Mock()
            ),
            cycle_count_key=RuntimeIOKey(alias="cycle_count", factory=Mock()),
            outcome_key=RuntimeIOKey(alias="outcome", factory=lambda _: outcome),
        )

        route = component._agent_node_router(  # pylint: disable=protected-access
            {"context": {"outcome": "undelivered"}, "conversation_history": {}}
        )

        assert route == f"{component_name}#final_response"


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

    def test_bind_to_supervisor_sets_session_id_key(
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
        """Test that bind_to_supervisor stores the provided session_id_key."""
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

        # Before binding, session_id_key should be NoneIOKey (standalone mode)
        assert isinstance(component._session_id_key, NoneIOKey)

        mock_history_key = RuntimeIOKey(alias="conversation_history", factory=Mock())
        mock_output_key = RuntimeIOKey(alias="final_answer", factory=Mock())
        mock_goal_key = RuntimeIOKey(alias="goal", factory=Mock())
        mock_session_id_key = IOKey(
            target="context", subkeys=["supervisor", "active_subsession"], optional=True
        )
        mock_approval_key = RuntimeIOKey(alias="tool_approval_decision", factory=Mock())
        mock_cycle_count_key = RuntimeIOKey(alias="cycle_count", factory=Mock())

        component.bind_to_supervisor(
            conversation_history_key=mock_history_key,
            output_key=mock_output_key,
            goal_key=mock_goal_key,
            session_id_key=mock_session_id_key,
            tool_approval_decision_key=mock_approval_key,
            cycle_count_key=mock_cycle_count_key,
        )

        # session_id_key should now be set to the provided value
        assert component._session_id_key is mock_session_id_key

    def test_bind_to_supervisor_session_id_key_defaults_to_none(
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
        """Test that session_id_key defaults to NoneIOKey when not provided to bind_to_supervisor."""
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

        mock_history_key = RuntimeIOKey(alias="conversation_history", factory=Mock())
        mock_output_key = RuntimeIOKey(alias="final_answer", factory=Mock())
        mock_goal_key = RuntimeIOKey(alias="goal", factory=Mock())
        mock_approval_key = RuntimeIOKey(alias="tool_approval_decision", factory=Mock())
        mock_cycle_count_key = RuntimeIOKey(alias="cycle_count", factory=Mock())

        # Bind without session_id_key
        component.bind_to_supervisor(
            conversation_history_key=mock_history_key,
            output_key=mock_output_key,
            goal_key=mock_goal_key,
            tool_approval_decision_key=mock_approval_key,
            cycle_count_key=mock_cycle_count_key,
        )

        # session_id_key should be NoneIOKey (always resolves to None)
        assert isinstance(component._session_id_key, NoneIOKey)

    def test_standalone_tool_approval_decision_key_is_component_scoped(
        self,
        component_name,
        flow_id,
        flow_type,
        user,
        prompt_id,
        mock_toolset,
        mock_prompt_registry,
        mock_internal_event_client,
        base_flow_state,
    ):
        """Test that standalone component uses a component-scoped tool approval decision key."""
        component = AgentComponent(
            name=component_name,
            flow_id=flow_id,
            flow_type=flow_type,
            user=user,
            prompt_id=prompt_id,
            toolset=mock_toolset,
            prompt_registry=mock_prompt_registry,
            internal_event_client=mock_internal_event_client,
        )

        # Standalone: key should be component-scoped (no subsession namespace)
        assert isinstance(component._tool_approval_decision_key, RuntimeIOKey)
        resolved = component._tool_approval_decision_key.to_iokey(base_flow_state)
        assert resolved.target == "context"
        assert resolved.subkeys == [component_name, "tool_approval_decision"]

    def test_bind_to_supervisor_sets_tool_approval_decision_key(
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
        """Test that bind_to_supervisor stores the provided tool_approval_decision_key."""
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

        # tool_approval_decision_key should now be set to the provided value
        assert component._tool_approval_decision_key is mock_approval_key


_AGENT_COMPONENT_MODULE = (
    "duo_workflow_service.agent_platform.v1.components.agent.component"
)


class TestAgentComponentToolApprovalExecutionFlow:
    """Tests for AgentComponent tool-approval routing via a real compiled graph.

    Follows the same pattern as ``TestSupervisorExecutionFlow``: the component
    is attached to a real ``StateGraph``, the graph is compiled, and assertions
    are made on which nodes are actually invoked — rather than extracting and
    calling private router functions directly.
    """

    @pytest.fixture(name="mock_agent_node_cls")
    def mock_agent_node_cls_fixture(self, component_name):
        """Patch AgentNode in the agent component module."""
        with patch(f"{_AGENT_COMPONENT_MODULE}.AgentNode") as mock_cls:
            mock_cls.return_value.name = f"{component_name}#agent"
            yield mock_cls

    @pytest.fixture(name="mock_tool_node_cls")
    def mock_tool_node_cls_fixture(self, component_name):
        """Patch ToolNode in the agent component module."""
        with patch(f"{_AGENT_COMPONENT_MODULE}.ToolNode") as mock_cls:
            mock_cls.return_value.name = f"{component_name}#tools"
            yield mock_cls

    @pytest.fixture(name="mock_final_response_node_cls")
    def mock_final_response_node_cls_fixture(self, component_name):
        """Patch FinalResponseNode in the agent component module."""
        with patch(f"{_AGENT_COMPONENT_MODULE}.FinalResponseNode") as mock_cls:
            mock_cls.return_value.name = f"{component_name}#final_response"
            yield mock_cls

    @pytest.fixture(name="mock_tool_approval_request_node_cls")
    def mock_tool_approval_request_node_cls_fixture(self, component_name):
        """Patch ToolApprovalRequestNode in the agent component module."""
        with patch(f"{_AGENT_COMPONENT_MODULE}.ToolApprovalRequestNode") as mock_cls:
            mock_cls.return_value.name = f"{component_name}#tool_approval_request"
            yield mock_cls

    @pytest.fixture(name="mock_tool_approval_fetch_node_cls")
    def mock_tool_approval_fetch_node_cls_fixture(self, component_name):
        """Patch ToolApprovalFetchNode in the agent component module."""
        with patch(f"{_AGENT_COMPONENT_MODULE}.ToolApprovalFetchNode") as mock_cls:
            mock_cls.return_value.name = f"{component_name}#tool_approval_fetch"
            yield mock_cls

    @pytest.fixture(name="all_node_mocks")
    def all_node_mocks_fixture(
        self,
        mock_agent_node_cls,
        mock_tool_node_cls,
        mock_final_response_node_cls,
        mock_tool_approval_request_node_cls,
        mock_tool_approval_fetch_node_cls,
    ):
        """Activate all node mocks and return them keyed by short name."""
        return {
            "agent": mock_agent_node_cls.return_value,
            "tools": mock_tool_node_cls.return_value,
            "final_response": mock_final_response_node_cls.return_value,
            "tool_approval_request": mock_tool_approval_request_node_cls.return_value,
            "tool_approval_fetch": mock_tool_approval_fetch_node_cls.return_value,
        }

    @pytest.fixture(name="agent_component_with_tool_approval")
    def agent_component_with_tool_approval_fixture(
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
        """AgentComponent with tool approval enabled."""
        return AgentComponent(
            name=component_name,
            flow_id=flow_id,
            flow_type=flow_type,
            user=user,
            inputs=["context:user_input"],
            prompt_id=prompt_id,
            toolset=mock_toolset,
            prompt_registry=mock_prompt_registry,
            internal_event_client=mock_internal_event_client,
            require_tool_approval=True,
            pre_approved_tools=[],
        )

    def _compile(self, component, mock_router):
        """Attach component to a real StateGraph with entry at tool_approval_fetch."""
        graph = StateGraph(FlowState)
        component.attach(graph, mock_router)
        # Start execution directly at the fetch node so we exercise its router
        graph.set_entry_point(f"{component.name}#tool_approval_fetch")
        return graph.compile()

    @pytest.mark.parametrize(
        "environment,expect_halt",
        [
            ("chat", False),
            ("chat-partial", False),
            ("ambient", True),
        ],
    )
    @pytest.mark.usefixtures("all_node_mocks")
    def test_approval_node_halts_denied_tool_only_when_non_interactive(
        self,
        make_agent_component,
        mock_router,
        mock_tool_approval_request_node_cls,
        environment,
        expect_halt,
    ):
        """Denied-tool halt tracks the environment: a non-interactive session has no
        human to see a "blocked, continuing" result, so it halts instead."""
        component = make_agent_component(
            require_tool_approval=True, environment=environment
        )
        component.attach(StateGraph(FlowState), mock_router)

        kwargs = mock_tool_approval_request_node_cls.call_args.kwargs
        assert kwargs["halt_on_denied_tool"] is expect_halt

    @pytest.mark.parametrize(
        "environment,allow_agent_to_request_user,expect_halt",
        [
            # The approval halt follows the "can prompt" flag, not the environment:
            # a chat that cannot ask the user still halts, and an ambient session
            # that can ask does not.
            ("chat", True, False),
            ("chat", False, True),
            ("ambient", True, False),
            ("ambient", False, True),
        ],
    )
    @pytest.mark.usefixtures("all_node_mocks")
    def test_approval_node_halts_unanswerable_by_can_prompt_flag(
        self,
        make_agent_component,
        mock_router,
        mock_tool_approval_request_node_cls,
        environment,
        allow_agent_to_request_user,
        expect_halt,
    ):
        """Unanswerable-approval halt is driven by allow_agent_to_request_user, so a session that cannot prompt halts
        rather than parking, whatever its environment."""
        component = make_agent_component(
            require_tool_approval=True,
            environment=environment,
            allow_agent_to_request_user=allow_agent_to_request_user,
        )
        component.attach(StateGraph(FlowState), mock_router)

        kwargs = mock_tool_approval_request_node_cls.call_args.kwargs
        assert kwargs["halt_on_unanswerable_approval"] is expect_halt

    @pytest.mark.usefixtures("all_node_mocks")
    def test_approval_gate_of_a_top_level_component_asks_under_its_name(
        self,
        make_agent_component,
        mock_router,
        mock_tool_approval_fetch_node_cls,
        base_flow_state,
        component_name,
    ):
        """A top-level component runs once per flow, so its name is its inbox address."""
        component = make_agent_component(require_tool_approval=True)
        component.attach(StateGraph(FlowState), mock_router)

        address = mock_tool_approval_fetch_node_cls.call_args.kwargs["address"]
        assert address(base_flow_state) == Address.of(component_name)

    @pytest.mark.asyncio
    async def test_integration_unanswerable_approval_halts_through_compiled_graph(
        self,
        make_agent_component,
        mock_router,
        mock_toolset,
        base_flow_state,
        component_name,
    ):
        """Integration: the REAL node, wired by the REAL component into a compiled graph.

        A session that cannot prompt (allow_agent_to_request_user=False) halts with
        ToolApprovalUnavailableError when a tool needs approval, rather than parking in
        TOOL_CALL_APPROVAL_REQUIRED. Nothing is mocked but the model-free inputs (toolset,
        router) -- the component wiring, the node decision, and the graph routing are real."""
        # None = "human approval required" (no privilege/session pre-approval), so the
        # call genuinely reaches the needs-approval branch.
        mock_toolset.resolve_approval_source.return_value = None
        component = make_agent_component(
            require_tool_approval=True,
            environment="chat",
            allow_agent_to_request_user=False,
            toolset=mock_toolset,
            pre_approved_tools=[],
        )
        graph = StateGraph(FlowState)
        component.attach(graph, mock_router)
        graph.set_entry_point(f"{component_name}#tool_approval_request")
        compiled = graph.compile()

        ai_message = Mock(spec=AIMessage)
        ai_message.tool_calls = [
            {"id": "call_1", "name": "test_tool", "args": {"path": "x"}}
        ]
        state = {
            **base_flow_state,
            FlowStateKeys.CONVERSATION_HISTORY: {component_name: [ai_message]},
        }

        with pytest.raises(ToolApprovalUnavailableError) as exc_info:
            await compiled.ainvoke(state)

        assert exc_info.value.tool_names == ["test_tool"]

    @pytest.mark.asyncio
    async def test_integration_on_approval_needed_is_denied_and_returns_to_the_agent(
        self,
        make_agent_component,
        mock_router,
        mock_toolset,
        base_flow_state,
        component_name,
    ):
        """Integration: a toolset that denies unanswered approvals sends the batch back to the agent, not to tools."""
        mock_toolset.resolve_approval_source.return_value = None
        mock_toolset.on_approval_needed = OnApprovalNeeded.DENY
        component = make_agent_component(
            require_tool_approval=True,
            environment="chat",
            allow_agent_to_request_user=False,
            toolset=mock_toolset,
            pre_approved_tools=[],
        )
        graph = StateGraph(FlowState)
        component.attach(graph, mock_router)
        graph.set_entry_point(f"{component_name}#tool_approval_request")
        compiled = graph.compile()

        ai_message = AIMessage(
            content="",
            tool_calls=[{"id": "call_1", "name": "test_tool", "args": {"path": "x"}}],
        )
        state = {
            **base_flow_state,
            FlowStateKeys.CONVERSATION_HISTORY: {component_name: [ai_message]},
        }

        started = []
        async for event in compiled.astream(state, stream_mode="tasks"):
            if "result" in event:
                continue
            started.append(event["name"])
            if len(started) == 2:
                break

        assert started == [
            f"{component_name}#tool_approval_request",
            f"{component_name}#agent",
        ]

    def _state_with_decision(self, base_flow_state, component_name, decision):
        """Return a copy of base_flow_state with the approval decision set in context."""
        return {
            **base_flow_state,
            FlowStateKeys.CONTEXT: {
                **base_flow_state.get(FlowStateKeys.CONTEXT, {}),
                component_name: {"tool_approval_decision": decision},
            },
        }

    def test_approve_decision_routes_to_tools(
        self,
        all_node_mocks,
        mock_router,
        base_flow_state,
        component_name,
        agent_component_with_tool_approval,
    ):
        """APPROVE decision: fetch node routes execution to the tools node."""
        nodes = all_node_mocks
        state = self._state_with_decision(
            base_flow_state, component_name, FlowEventType.APPROVE
        )

        # fetch node returns state unchanged; tools node terminates via agent → final_response → router
        nodes["tool_approval_fetch"].run.return_value = state
        nodes["tools"].run.return_value = {**base_flow_state}
        nodes["agent"].run.return_value = {
            **base_flow_state,
            FlowStateKeys.CONVERSATION_HISTORY: {
                component_name: [AIMessage(content="Done.")]
            },
        }
        nodes["final_response"].run.return_value = {**base_flow_state}
        mock_router.route.return_value = END

        compiled = self._compile(agent_component_with_tool_approval, mock_router)
        compiled.invoke(state)

        nodes["tool_approval_fetch"].run.assert_called_once()
        nodes["tools"].run.assert_called_once()

    def test_reject_decision_routes_to_agent(
        self,
        all_node_mocks,
        mock_router,
        base_flow_state,
        component_name,
        agent_component_with_tool_approval,
    ):
        """REJECT decision: fetch node routes execution back to the agent node."""
        nodes = all_node_mocks
        state = self._state_with_decision(
            base_flow_state, component_name, FlowEventType.REJECT
        )

        # fetch node returns state with REJECT decision; agent then produces a final response
        nodes["tool_approval_fetch"].run.return_value = state
        nodes["agent"].run.return_value = {
            **base_flow_state,
            FlowStateKeys.CONVERSATION_HISTORY: {
                component_name: [AIMessage(content="Rejected, stopping.")]
            },
        }
        nodes["final_response"].run.return_value = {**base_flow_state}
        mock_router.route.return_value = END

        compiled = self._compile(agent_component_with_tool_approval, mock_router)
        compiled.invoke(state)

        nodes["tool_approval_fetch"].run.assert_called_once()
        nodes["agent"].run.assert_called_once()
        nodes["tools"].run.assert_not_called()

    def test_modify_decision_routes_to_agent(
        self,
        all_node_mocks,
        mock_router,
        base_flow_state,
        component_name,
        agent_component_with_tool_approval,
    ):
        """MODIFY decision: fetch node routes execution back to the agent node."""
        nodes = all_node_mocks
        state = self._state_with_decision(
            base_flow_state, component_name, FlowEventType.MODIFY
        )

        nodes["tool_approval_fetch"].run.return_value = state
        nodes["agent"].run.return_value = {
            **base_flow_state,
            FlowStateKeys.CONVERSATION_HISTORY: {
                component_name: [AIMessage(content="Modified, stopping.")]
            },
        }
        nodes["final_response"].run.return_value = {**base_flow_state}
        mock_router.route.return_value = END

        compiled = self._compile(agent_component_with_tool_approval, mock_router)
        compiled.invoke(state)

        nodes["tool_approval_fetch"].run.assert_called_once()
        nodes["agent"].run.assert_called_once()
        nodes["tools"].run.assert_not_called()

    @pytest.mark.asyncio
    @pytest.mark.usefixtures("mock_tool_approval_request_node_cls")
    async def test_a_message_at_a_pending_approval_reaches_the_agent_as_feedback(
        self,
        mock_agent_node_cls,
        mock_tool_node_cls,
        mock_final_response_node_cls,
        mock_router,
        mock_internal_event_client,
        base_flow_state,
        component_name,
        agent_component_with_tool_approval,
    ):
        """A message sent instead of a decision resumes the real fetch node, which sends it back to the agent."""
        pending_call = AIMessage(
            content="",
            tool_calls=[{"id": "call_1", "name": "read_file", "args": {}}],
        )
        state = {
            **base_flow_state,
            FlowStateKeys.CONVERSATION_HISTORY: {component_name: [pending_call]},
            FlowStateKeys.CONTEXT: {
                **base_flow_state[FlowStateKeys.CONTEXT],
                component_name: {
                    "tool_approval_requests": [{"id": "call_1", "name": "read_file"}]
                },
            },
        }
        agent_run = mock_agent_node_cls.return_value.run
        agent_run.return_value = {
            FlowStateKeys.CONVERSATION_HISTORY: {
                component_name: [AIMessage(content="Reading the other file.")]
            },
        }
        mock_final_response_node_cls.return_value.run.return_value = {}
        mock_router.route.return_value = END

        graph = StateGraph(FlowState)
        agent_component_with_tool_approval.attach(graph, mock_router)
        graph.set_entry_point(f"{component_name}#tool_approval_fetch")
        compiled = graph.compile(checkpointer=InMemorySaver())
        config = {"configurable": {"thread_id": "message-at-approval"}}

        await compiled.ainvoke(state, config)
        assert (await compiled.aget_state(config)).next == (
            f"{component_name}#tool_approval_fetch",
        )

        await compiled.ainvoke(
            Command(
                resume=FlowEvent(
                    event_type=FlowEventType.RESPONSE, message="use a different file"
                )
            ),
            config,
        )

        history = agent_run.call_args.args[0][FlowStateKeys.CONVERSATION_HISTORY][
            component_name
        ]
        assert [type(message) for message in history] == [
            AIMessage,
            ToolMessage,
            HumanMessage,
        ]
        assert history[1].tool_call_id == "call_1"
        assert history[2].content == "use a different file"
        mock_tool_node_cls.return_value.run.assert_not_called()
        (resolution,) = mock_internal_event_client.track_event.call_args_list
        assert resolution.kwargs["additional_properties"].property == "message"

    def test_missing_decision_raises_routing_error(
        self,
        all_node_mocks,
        mock_router,
        base_flow_state,
        agent_component_with_tool_approval,
    ):
        """Missing approval decision: the fetch router raises RoutingError."""
        nodes = all_node_mocks
        # No approval decision in context
        state = {
            **base_flow_state,
            FlowStateKeys.CONTEXT: {},
        }

        nodes["tool_approval_fetch"].run.return_value = state

        compiled = self._compile(agent_component_with_tool_approval, mock_router)

        with pytest.raises(RoutingError, match="No approval decision found in state"):
            compiled.invoke(state)

    def test_unexpected_decision_raises_routing_error(
        self,
        all_node_mocks,
        mock_router,
        base_flow_state,
        component_name,
        agent_component_with_tool_approval,
    ):
        """Unrecognised approval decision value: the fetch router raises RoutingError."""
        nodes = all_node_mocks
        state = self._state_with_decision(
            base_flow_state, component_name, "unknown_decision"
        )

        nodes["tool_approval_fetch"].run.return_value = state

        compiled = self._compile(agent_component_with_tool_approval, mock_router)

        with pytest.raises(RoutingError, match="Unexpected approval decision"):
            compiled.invoke(state)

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

    def test_attach_forwards_bound_session_key_to_the_agent_node(
        self,
        all_node_mocks,  # pylint: disable=unused-argument
        mock_agent_node_cls,
        mock_router,
        agent_component_with_tool_approval,
        bind_as_subagent,
    ):
        """The agent node attributes what it writes to its subagent's subsession, like the component's other nodes."""
        session_id_key = bind_as_subagent(agent_component_with_tool_approval)

        agent_component_with_tool_approval.attach(StateGraph(FlowState), mock_router)

        call_kwargs = mock_agent_node_cls.call_args[1]
        assert call_kwargs["session_id_key"] is session_id_key

    @pytest.mark.parametrize(
        ("last_message", "expected_role"),
        [
            (
                AIMessage(
                    content="",
                    tool_calls=[{"id": "call_1", "name": "read_file", "args": {}}],
                ),
                "tools",
            ),
            (
                ToolMessage(
                    content="Auto mode denied this tool call.", tool_call_id="call_1"
                ),
                "agent",
            ),
        ],
    )
    def test_tool_approval_request_router_returns_an_answered_batch_to_the_agent(
        self,
        agent_component_with_tool_approval,
        base_flow_state,
        component_name,
        last_message,
        expected_role,
    ):
        """A batch the request node answered itself (invalid, or denied by auto mode) goes back to the agent."""
        history_key = RuntimeIOKey(
            alias="conversation_history",
            factory=lambda _: IOKey(
                target="conversation_history", subkeys=[component_name]
            ),
        )
        state = {
            **base_flow_state,
            "status": WorkflowStatusEnum.EXECUTION,
            "conversation_history": {component_name: [last_message]},
        }

        result = agent_component_with_tool_approval._tool_approval_request_router(
            state, history_key
        )

        assert result == f"{component_name}#{expected_role}"

    def test_attach_forwards_bound_session_key_to_approval_node(
        self,
        all_node_mocks,  # pylint: disable=unused-argument
        mock_tool_approval_request_node_cls,
        mock_router,
        agent_component_with_tool_approval,
        bind_as_subagent,
    ):
        """A subagent attributes its prompt to its own subsession, unlike a supervisor.

        Bound rather than standalone, so dropping the key and falling back to the standalone sentinel fails here.
        """
        session_id_key = bind_as_subagent(agent_component_with_tool_approval)

        agent_component_with_tool_approval.attach(StateGraph(FlowState), mock_router)

        call_kwargs = mock_tool_approval_request_node_cls.call_args[1]
        assert call_kwargs["session_id_key"] is session_id_key

    def test_attach_wires_approval_fetch_node_for_attribution(
        self,
        all_node_mocks,  # pylint: disable=unused-argument
        mock_tool_approval_fetch_node_cls,
        mock_router,
        agent_component_with_tool_approval,
        component_name,
        bind_as_subagent,
    ):
        """The feedback entry's attribution and its fixed event list are invisible from graph topology.

        The event list is fixed rather than read from ``ui_log_events`` for the
        same reason the request node's is: the pair is enabled by
        ``require_tool_approval``, so a config omitting it would silently drop
        the user's own message from the session view.
        """
        session_id_key = bind_as_subagent(agent_component_with_tool_approval)

        agent_component_with_tool_approval.attach(StateGraph(FlowState), mock_router)

        call_kwargs = mock_tool_approval_fetch_node_cls.call_args[1]
        assert call_kwargs["session_id_key"] is session_id_key

        ui_history = call_kwargs["ui_history"]
        assert ui_history.events == [UILogEventsAgent.ON_TOOL_APPROVAL_FEEDBACK]
        # pylint: disable=protected-access
        assert ui_history.log._component_name == component_name
        assert ui_history.log._ui_roles_as == MessageTypeEnum.USER
        # The user's own message reports no outcome, as on the HumanInput path.
        assert ui_history.log._success_status is None

        # A rejected call's outcome is fixed too: a client settles the call with a tool entry, whatever
        # ``ui_log_events`` asks for.
        rejection_ui_history = call_kwargs["rejection_ui_history"]
        assert rejection_ui_history.events == [
            UILogEventsAgent.ON_TOOL_EXECUTION_FAILED
        ]
        assert rejection_ui_history.log._component_name == component_name
        assert rejection_ui_history.log._ui_roles_as == MessageTypeEnum.TOOL
        # pylint: enable=protected-access

    @pytest.mark.usefixtures("all_node_mocks")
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


# ---------------------------------------------------------------------------
# Tests for _agent_node_invoke_config TAG_NOSTREAM logic
# ---------------------------------------------------------------------------


@pytest.mark.usefixtures("mock_duo_workflow_service_container")
class TestAgentNodeInvokeConfig:
    """Tests that attach() passes the correct invoke_config to AgentNode based on ui_log_events."""

    def _attach_and_get_invoke_config(
        self,
        ui_log_events,
        component_name,
        flow_id,
        flow_type,
        user,
        prompt_id,
        mock_toolset,
        mock_prompt_registry,
        mock_internal_event_client,
        mock_state_graph,
        mock_router,
    ):
        component = AgentComponent(
            name=component_name,
            flow_id=flow_id,
            flow_type=flow_type,
            user=user,
            inputs=["context:goal"],
            prompt_id=prompt_id,
            toolset=mock_toolset,
            prompt_registry=mock_prompt_registry,
            internal_event_client=mock_internal_event_client,
            ui_log_events=ui_log_events,
        )
        with (
            patch(
                "duo_workflow_service.agent_platform.v1.components.agent.component.AgentNode"
            ) as mock_agent_node_cls,
            patch(
                "duo_workflow_service.agent_platform.v1.components.agent.component.ToolNode"
            ),
            patch(
                "duo_workflow_service.agent_platform.v1.components.agent.component.FinalResponseNode"
            ),
        ):
            mock_agent_node_cls.return_value = Mock()
            mock_agent_node_cls.return_value.name = f"{component_name}#agent"
            component.attach(mock_state_graph, mock_router)
            return mock_agent_node_cls.call_args[1]["invoke_config"]

    @pytest.mark.parametrize(
        ("ui_log_events", "case"),
        [
            (
                [
                    UILogEventsAgent.ON_AGENT_FINAL_ANSWER,
                    UILogEventsAgent.ON_AGENT_REASONING,
                ],
                "both streaming events",
            ),
            # The chat-partial environment fills this floor into a component that
            # declares no events, so the floor has to satisfy this component's
            # streaming rule.
            (
                list(AgentComponent.CHAT_PARTIAL_UI_LOG_EVENTS),
                "chat-partial floor",
            ),
        ],
    )
    def test_both_events_declared_passes_streaming_enabled_config(
        self,
        ui_log_events,
        case,  # pylint: disable=unused-argument
        component_name,
        flow_id,
        flow_type,
        user,
        prompt_id,
        mock_toolset,
        mock_prompt_registry,
        mock_internal_event_client,
        mock_state_graph,
        mock_router,
    ):
        """Attach() passes STREAMING_ENABLED_CONFIG when both streaming events are declared."""
        invoke_config = self._attach_and_get_invoke_config(
            ui_log_events=ui_log_events,
            component_name=component_name,
            flow_id=flow_id,
            flow_type=flow_type,
            user=user,
            prompt_id=prompt_id,
            mock_toolset=mock_toolset,
            mock_prompt_registry=mock_prompt_registry,
            mock_internal_event_client=mock_internal_event_client,
            mock_state_graph=mock_state_graph,
            mock_router=mock_router,
        )
        assert invoke_config == AgentComponentBase.STREAMING_ENABLED_CONFIG

    @pytest.mark.parametrize(
        ("ui_log_events", "case"),
        [
            ([], "no events"),
            ([UILogEventsAgent.ON_AGENT_FINAL_ANSWER], "only ON_AGENT_FINAL_ANSWER"),
            ([UILogEventsAgent.ON_AGENT_REASONING], "only ON_AGENT_REASONING"),
            (
                [
                    UILogEventsAgent.ON_TOOL_EXECUTION_SUCCESS,
                    UILogEventsAgent.ON_TOOL_EXECUTION_FAILED,
                ],
                "tool events only",
            ),
        ],
    )
    def test_incomplete_events_pass_streaming_disabled_config(
        self,
        ui_log_events,
        case,  # pylint: disable=unused-argument
        component_name,
        flow_id,
        flow_type,
        user,
        prompt_id,
        mock_toolset,
        mock_prompt_registry,
        mock_internal_event_client,
        mock_state_graph,
        mock_router,
    ):
        """Attach() passes STREAMING_DISABLED_CONFIG when both streaming events are not declared."""
        invoke_config = self._attach_and_get_invoke_config(
            ui_log_events=ui_log_events,
            component_name=component_name,
            flow_id=flow_id,
            flow_type=flow_type,
            user=user,
            prompt_id=prompt_id,
            mock_toolset=mock_toolset,
            mock_prompt_registry=mock_prompt_registry,
            mock_internal_event_client=mock_internal_event_client,
            mock_state_graph=mock_state_graph,
            mock_router=mock_router,
        )
        assert invoke_config == AgentComponentBase.STREAMING_DISABLED_CONFIG


class TestAgentComponentChatPartialDefaults:
    """Under ``chat-partial`` the component fills the defaults the chat surface guarantees."""

    def test_fills_the_ui_log_events_floor(self, make_agent_component):
        component = make_agent_component(environment="chat-partial")

        assert component.ui_log_events == list(
            AgentComponent.CHAT_PARTIAL_UI_LOG_EVENTS
        )

    def test_requires_tool_approval(self, make_agent_component):
        component = make_agent_component(environment="chat-partial")

        assert component.require_tool_approval is True

    def test_clears_pre_approved_tools(self, make_agent_component):
        component = make_agent_component(
            environment="chat-partial", pre_approved_tools=["read_file"]
        )

        assert component.pre_approved_tools == []

    def test_the_floor_streams(self, make_agent_component):
        component = make_agent_component(environment="chat-partial")

        assert (
            component._agent_node_invoke_config()
            == AgentComponentBase.STREAMING_ENABLED_CONFIG
        )

    @pytest.mark.parametrize("declared", [[], [UILogEventsAgent.ON_AGENT_FINAL_ANSWER]])
    def test_declared_ui_log_events_win(self, make_agent_component, declared):
        component = make_agent_component(
            environment="chat-partial", ui_log_events=declared
        )

        assert component.ui_log_events == declared

    def test_declared_require_tool_approval_wins(self, make_agent_component):
        component = make_agent_component(
            environment="chat-partial", require_tool_approval=False
        )

        assert component.require_tool_approval is False

    @pytest.mark.parametrize("environment", [None, "ambient", "chat"])
    def test_other_environments_keep_the_component_defaults(
        self, make_agent_component, environment
    ):
        component = make_agent_component(
            environment=environment, pre_approved_tools=["read_file"]
        )

        assert component.ui_log_events == []
        assert component.require_tool_approval is False
        assert component.pre_approved_tools == ["read_file"]


class TestAgentComponentMaxCycles:
    """Test suite for AgentComponentBase max_cycles field and validator."""

    def test_max_cycles_default_is_fixed(self, make_agent_component):
        """max_cycles defaults to a fixed value, independent of RECURSION_LIMIT."""
        component = make_agent_component()
        assert component.max_cycles == AgentComponentBase._DEFAULT_MAX_CYCLES

    @pytest.mark.parametrize("max_cycles", [1, 5, 280])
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
        """_cycle_count_key is initialized as a component-scoped IOKey."""
        component = make_agent_component()
        key = component._cycle_count_key
        assert isinstance(key, RuntimeIOKey)
        # Resolve the factory (state unused for standalone default) and inspect the concrete IOKey
        resolved = key.to_iokey({})
        assert resolved.target == "context"
        subkeys = list(resolved.subkeys or [])
        assert component_name in subkeys
        assert "cycle_count" in subkeys


class TestAgentComponentMaxIterations:
    """The agent loop bound that the flow's recursion limit is derived from."""

    @pytest.mark.parametrize(
        "max_cycles,expected",
        [(7, 7), (MaxCyclesConfig(threshold=9), 9)],
        ids=["plain_int", "nested_form"],
    )
    def test_max_iterations_is_the_cycle_budget(
        self, make_agent_component, max_cycles, expected
    ):
        assert make_agent_component(max_cycles=max_cycles).max_iterations() == expected


class TestAgentComponentMaxCyclesWarningOffset:
    """Test suite for the `iteration_warning_offset` sub-field of `max_cycles` (nested MaxCyclesConfig form)."""

    def test_plain_int_form_defaults_to_offset_ten(self, make_agent_component):
        """The legacy plain-int max_cycles form resolves _iteration_warning_offset to the shared default (10)."""
        component = make_agent_component(max_cycles=50)
        assert component._max_cycles_threshold == 50
        assert component._iteration_warning_offset == 10

    @pytest.mark.parametrize(
        "max_cycles, expected_offset",
        [
            (4, 2),  # fix_pipeline's checkout step: warns on cycle 2, not 1
            (3, 1),
            (2, 1),  # floored: a tight budget is warned rather than left silent
            (1, None),  # no cycle left to warn on
            (11, 5),  # half the budget while that is below the default
            (19, 9),  # boundary: last threshold where half the budget still wins
            (22, 10),  # boundary: first threshold where the 10-cycle cap wins
        ],
    )
    def test_plain_int_form_halves_offset_for_small_thresholds(
        self, make_agent_component, max_cycles, expected_offset
    ):
        """Plain-int max_cycles defaults the offset to min(10, threshold // 2), floored at one cycle."""
        component = make_agent_component(max_cycles=max_cycles)
        assert component._max_cycles_threshold == max_cycles
        assert component._iteration_warning_offset == expected_offset

    def test_nested_form_default_offset(self, make_agent_component):
        """MaxCyclesConfig without iteration_warning_offset also defaults to 10."""
        component = make_agent_component(max_cycles=MaxCyclesConfig(threshold=50))
        assert component._max_cycles_threshold == 50
        assert component._iteration_warning_offset == 10

    def test_nested_form_halves_omitted_offset_for_small_threshold(
        self, make_agent_component
    ):
        """MaxCyclesConfig with the offset omitted also halves it for small thresholds, like the plain-int form."""
        component = make_agent_component(max_cycles=MaxCyclesConfig(threshold=4))
        assert component._max_cycles_threshold == 4
        assert component._iteration_warning_offset == 2

    def test_nested_form_floors_omitted_offset_for_a_tight_budget(
        self, make_agent_component
    ):
        """A 2-cycle budget still warns: the constraint is what the agent most needs to know."""
        component = make_agent_component(max_cycles=MaxCyclesConfig(threshold=2))
        assert component._iteration_warning_offset == 1

    def test_nested_form_disables_omitted_offset_for_a_single_cycle_budget(
        self, make_agent_component
    ):
        """One cycle leaves nothing to warn on, so the limit message stands alone."""
        component = make_agent_component(max_cycles=MaxCyclesConfig(threshold=1))
        assert component._iteration_warning_offset is None

    @pytest.mark.parametrize("iteration_warning_offset", [4, 5, 10])
    def test_nested_form_rejects_explicit_offset_at_or_above_threshold(
        self, iteration_warning_offset
    ):
        """MaxCyclesConfig raises when iteration_warning_offset is explicitly set >= threshold.

        Unlike an omitted offset (halved to fit), an explicitly chosen value that doesn't fit is treated as a deliberate
        misconfiguration.
        """
        with pytest.raises(ValidationError, match="must be less than threshold"):
            MaxCyclesConfig(
                threshold=4, iteration_warning_offset=iteration_warning_offset
            )

    def test_nested_form_explicit_null_disables_regardless_of_threshold(self):
        """Explicitly setting iteration_warning_offset to null disables the warning, even for a small threshold."""
        config = MaxCyclesConfig(threshold=4, iteration_warning_offset=None)
        assert config.iteration_warning_offset is None

    def test_nested_form_overrides_offset(self, make_agent_component):
        """MaxCyclesConfig can override the warning offset."""
        component = make_agent_component(
            max_cycles=MaxCyclesConfig(threshold=50, iteration_warning_offset=5)
        )
        assert component._max_cycles_threshold == 50
        assert component._iteration_warning_offset == 5

    def test_nested_form_can_disable_warning(self, make_agent_component):
        """Setting iteration_warning_offset to None disables the warning entirely."""
        component = make_agent_component(
            max_cycles=MaxCyclesConfig(threshold=50, iteration_warning_offset=None)
        )
        assert component._iteration_warning_offset is None

    @pytest.mark.parametrize("iteration_warning_offset", [-1, -10])
    def test_negative_offset_rejected(
        self, make_agent_component, iteration_warning_offset
    ):
        """iteration_warning_offset must be >= 0."""
        with pytest.raises(
            ValidationError, match="iteration_warning_offset must be >= 0"
        ):
            make_agent_component(
                max_cycles=MaxCyclesConfig(
                    threshold=50, iteration_warning_offset=iteration_warning_offset
                )
            )

    @pytest.mark.usefixtures("mock_final_response_node_cls", "mock_tool_node_cls")
    def test_attach_forwards_resolved_threshold_and_offset_to_agent_node(
        self,
        mock_agent_node_cls,
        mock_state_graph,
        mock_router,
        make_agent_component,
    ):
        """Attach() passes the resolved threshold/offset (not the raw max_cycles field) to AgentNode."""
        component = make_agent_component(
            max_cycles=MaxCyclesConfig(threshold=50, iteration_warning_offset=5)
        )
        component.attach(mock_state_graph, mock_router)

        agent_call_kwargs = mock_agent_node_cls.call_args[1]
        assert agent_call_kwargs["cycle_budget"].max_cycles == 50
        assert agent_call_kwargs["cycle_budget"].iteration_warning_offset == 5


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


class TestAgentComponentIdenticalToolCallLimit:
    """Test suite for AgentComponentBase identical_tool_call_limit field and validator."""

    def test_identical_tool_call_limit_default_is_zero(self, make_agent_component):
        """identical_tool_call_limit defaults to 0, which disables the loop guard."""
        component = make_agent_component()
        assert component.identical_tool_call_limit == 0

    @pytest.mark.parametrize("identical_tool_call_limit", [0, 3, 10])
    def test_identical_tool_call_limit_valid_values(
        self, make_agent_component, identical_tool_call_limit
    ):
        """identical_tool_call_limit accepts 0 (disabled) or any integer >= 3."""
        component = make_agent_component(
            identical_tool_call_limit=identical_tool_call_limit
        )
        assert component.identical_tool_call_limit == identical_tool_call_limit

    @pytest.mark.parametrize("identical_tool_call_limit", [-1, 1, 2])
    def test_identical_tool_call_limit_rejects_unreachable_values(
        self, make_agent_component, identical_tool_call_limit
    ):
        """Below 3 the guard would trip before two results exist to compare, so those limits are rejected."""
        with pytest.raises(
            ValidationError,
            match=r"identical_tool_call_limit must be 0 \(disabled\) or >= 3",
        ):
            make_agent_component(identical_tool_call_limit=identical_tool_call_limit)

    @pytest.mark.usefixtures("mock_agent_node_cls", "mock_final_response_node_cls")
    @pytest.mark.parametrize("identical_tool_call_limit", [0, 3])
    def test_attach_passes_identical_tool_call_limit_to_tool_node(
        self,
        make_agent_component,
        mock_tool_node_cls,
        mock_state_graph,
        mock_router,
        identical_tool_call_limit,
    ):
        """Attach() forwards identical_tool_call_limit to ToolNode as identical_call_limit."""
        component = make_agent_component(
            identical_tool_call_limit=identical_tool_call_limit
        )
        component.attach(mock_state_graph, mock_router)

        call_kwargs = mock_tool_node_cls.call_args[1]
        assert call_kwargs["identical_call_limit"] == identical_tool_call_limit

    @pytest.mark.usefixtures("mock_agent_node_cls", "mock_final_response_node_cls")
    @pytest.mark.parametrize(
        "kwargs,expected",
        [({"max_wrap_up_retries": 5}, 5), ({}, 3)],
    )
    def test_attach_passes_max_wrap_up_retries_to_tool_node(
        self,
        make_agent_component,
        mock_tool_node_cls,
        mock_state_graph,
        mock_router,
        kwargs,
        expected,
    ):
        """Attach() forwards max_wrap_up_retries to ToolNode so the loop guard shares AgentNode's stuck contract."""
        component = make_agent_component(identical_tool_call_limit=3, **kwargs)
        component.attach(mock_state_graph, mock_router)

        call_kwargs = mock_tool_node_cls.call_args[1]
        assert call_kwargs["identical_call_max_wrap_up_retries"] == expected


class TestWebSearchBinding:
    """`_build_prompt` offers the provider-native web search for the `enable_web_search` alias only when the opt-in, the
    dependency_bump_web_search flag and the client's `web_search` capability are all present.

    The prompt template learns from the binding whether the model can search.
    """

    _MODULE = "duo_workflow_service.agent_platform.v1.components.agent.component"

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

    def test_web_search_is_not_bound_when_excluded(
        self, make_agent_component, mock_prompt_registry
    ):
        """The wrap-up prompt opts out, so the schema tool stays the only one bound."""
        component = make_agent_component(enable_web_search=True)

        with (
            patch(f"{self._MODULE}.is_feature_enabled", return_value=True),
            patch(f"{self._MODULE}.is_client_capable", return_value=True),
        ):
            component._build_prompt(tools=[], tool_choice="auto", web_search=False)

        call_kwargs = mock_prompt_registry.get_on_behalf.call_args.kwargs
        assert "bind_tools_params" not in call_kwargs

    def test_web_search_is_off_by_default(
        self, make_agent_component, mock_prompt_registry
    ):
        """Flows that never opt in must not pay the capability/flag lookups or bind the tool."""
        component = make_agent_component()

        with (
            patch(f"{self._MODULE}.is_feature_enabled") as mock_is_feature_enabled,
            patch(f"{self._MODULE}.is_client_capable") as mock_is_client_capable,
        ):
            component._build_prompt(tools=[], tool_choice="auto")

        assert component.enable_web_search is False
        assert (
            "bind_tools_params"
            not in mock_prompt_registry.get_on_behalf.call_args.kwargs
        )
        mock_is_feature_enabled.assert_not_called()
        mock_is_client_capable.assert_not_called()

    @pytest.mark.parametrize("binds_web_search", [True, False])
    def test_tools_enabled_web_search_follows_the_binding(
        self, make_agent_component, binds_web_search
    ):
        """Listing `web_search` isn't enough: a model with no route (no native search, no gateway) gets nothing bound,
        so the template must not describe search."""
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

    @pytest.mark.usefixtures("mock_tool_node_cls", "mock_final_response_node_cls")
    def test_attach_forwards_tools_enabled_to_agent_node(
        self,
        make_agent_component,
        mock_agent_node_cls,
        mock_state_graph,
        mock_router,
        mock_prompt_registry,
    ):
        """The prompt template reads `tools_enabled`, which is injected at execution time rather than declared as a
        component input, so it has to reach AgentNode via prompt_template_inputs."""
        mock_prompt_registry.get_on_behalf.return_value = Mock(binds_web_search=True)
        component = make_agent_component()

        component.attach(mock_state_graph, mock_router)

        call_kwargs = mock_agent_node_cls.call_args[1]
        assert call_kwargs["prompt_template_inputs"] == {
            "tools_enabled": {"web_search": True, "run_command": True}
        }
        assert call_kwargs["wrap_up_prompt"] is None

    @pytest.mark.usefixtures("mock_tool_node_cls", "mock_final_response_node_cls")
    def test_wrap_up_prompt_is_told_it_cannot_search(
        self,
        agent_component_with_custom_schema,
        mock_agent_node_cls,
        mock_state_graph,
        mock_router,
        mock_prompt_registry,
    ):
        """Past max_cycles only the schema tool is bound, so the wrap-up template must not describe search."""
        mock_prompt_registry.get_on_behalf.side_effect = [
            Mock(binds_web_search=True),
            Mock(binds_web_search=False),
        ]

        agent_component_with_custom_schema.attach(mock_state_graph, mock_router)

        call_kwargs = mock_agent_node_cls.call_args[1]
        assert call_kwargs["prompt_template_inputs"]["tools_enabled"]["web_search"]
        assert (
            call_kwargs["wrap_up_prompt"].template_inputs["tools_enabled"]["web_search"]
            is False
        )


_SEARCH_RESULT_URL = "https://pypi.org/project/urllib3/"
_SEARCH_RESULT_TITLE = "urllib3 · PyPI"


def _anthropic_search_answer(msg_id: str = "msg_search") -> AIMessage:
    """A final answer in the shape native Anthropic web search returns it."""
    return AIMessage(
        content=[
            {"type": "text", "text": "Let me check PyPI."},
            {
                "type": "server_tool_use",
                "id": "srvtoolu_1",
                "name": "web_search",
                "input": {"query": "urllib3 latest version"},
            },
            {
                "type": "web_search_tool_result",
                "tool_use_id": "srvtoolu_1",
                "content": [
                    {
                        "type": "web_search_result",
                        "url": _SEARCH_RESULT_URL,
                        "title": _SEARCH_RESULT_TITLE,
                        "encrypted_content": "opaque",
                        "page_age": None,
                    }
                ],
            },
            {"type": "text", "text": "The latest release is 2.8.0."},
        ],
        id=msg_id,
        response_metadata={"model_name": "claude-sonnet-4-5"},
    )


def _openai_search_answer(msg_id: str = "resp_search") -> AIMessage:
    """A final answer in the shape the OpenAI Responses API returns it."""
    return AIMessage(
        content=[
            {"type": "text", "text": "Let me check PyPI."},
            {
                "type": "web_search_call",
                "id": "ws_1",
                "status": "completed",
                "action": {"type": "search", "query": "urllib3 latest version"},
            },
            {
                "type": "text",
                "text": "The latest release is 2.8.0.",
                "annotations": [
                    {
                        "type": "url_citation",
                        "url": _SEARCH_RESULT_URL,
                        "title": _SEARCH_RESULT_TITLE,
                        "start_index": 0,
                        "end_index": 1,
                    }
                ],
            },
        ],
        id=msg_id,
        response_metadata={"model_name": "gpt-5"},
    )


class TestServerToolCardsInUiChatLog:
    """Server-tool cards from a turn land in graph state, so the next checkpoint and a resume still show them.

    The streaming notifier draws these cards live, but it keeps only PENDING entries the state does not know about once
    the next values event arrives. A card that state never received vanishes at that point.
    """

    _CHAT_UI_LOG_EVENTS: ClassVar[list[UILogEventsAgent]] = [
        UILogEventsAgent.ON_AGENT_FINAL_ANSWER,
        UILogEventsAgent.ON_AGENT_REASONING,
        UILogEventsAgent.ON_TOOL_EXECUTION_SUCCESS,
        UILogEventsAgent.ON_TOOL_EXECUTION_FAILED,
    ]

    @staticmethod
    async def _run_turn(component, completion, base_flow_state, thread_id="turn"):
        """Run one turn of ``component`` in a real graph with a checkpointer; return the reloaded state values.

        A list of completions scripts the model's replies in order, for a turn that retries.
        """
        replies = completion if isinstance(completion, list) else [completion]
        component.prompt_registry.get_on_behalf.return_value.ainvoke = AsyncMock(
            side_effect=replies
        )
        router = Mock()
        router.route.return_value = END
        graph = StateGraph(FlowState)
        component.attach(graph, router)
        graph.set_entry_point(component.__entry_hook__())
        compiled = graph.compile(checkpointer=InMemorySaver())
        config = {
            "configurable": {"thread_id": thread_id},
            "recursion_limit": RECURSION_LIMIT,
        }
        await compiled.ainvoke(base_flow_state, config)
        return (await compiled.aget_state(config)).values

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("completion", "card_id"),
        [
            (_anthropic_search_answer(), "srvtoolu_1"),
            (_openai_search_answer(), "ws_1"),
        ],
        ids=["anthropic", "openai"],
    )
    async def test_final_answer_keeps_cards_between_text_segments(
        self, make_agent_component, base_flow_state, completion, card_id
    ):
        component = make_agent_component(
            inputs=["context:user_input"], ui_log_events=self._CHAT_UI_LOG_EVENTS
        )

        values = await self._run_turn(component, completion, base_flow_state)

        log = values[FlowStateKeys.UI_CHAT_LOG]
        assert [(e["message_type"], e["message_id"]) for e in log] == [
            (MessageTypeEnum.AGENT, completion.id),
            (MessageTypeEnum.TOOL, card_id),
            (MessageTypeEnum.AGENT, f"{completion.id}:seg1"),
        ]
        before, card, after = log
        assert before["content"] == "Let me check PyPI."
        assert after["content"] == "The latest release is 2.8.0."
        assert card["status"] == ToolStatus.SUCCESS
        assert card["message_sub_type"] == "web_search"
        assert card["component_name"] == component.name
        assert card["tool_info"]["name"] == "web_search"
        assert card["tool_info"]["args"] == {"query": "urllib3 latest version"}
        assert card["tool_info"]["sources"] == [
            {"title": _SEARCH_RESULT_TITLE, "url": _SEARCH_RESULT_URL}
        ]
        assert_client_valid_tool_info(card["tool_info"])
        # The component's output is still the whole answer text.
        assert (
            values["context"][component.name]["final_answer"]
            == "Let me check PyPI.The latest release is 2.8.0."
        )

    @pytest.mark.asyncio
    async def test_search_beside_a_client_tool_gets_a_cancelled_card(
        self, make_agent_component, base_flow_state
    ):
        """Anthropic does not run such a search, so no result follows: the card says it did not run."""
        component = make_agent_component(
            inputs=["context:user_input"], ui_log_events=self._CHAT_UI_LOG_EVENTS
        )
        _, search, _, _ = _anthropic_search_answer().content
        completion = AIMessage(
            id="msg_tools",
            content=[
                {"type": "text", "text": "Let me check."},
                search,
                {"type": "tool_use", "id": "call-1", "name": "t", "input": {}},
            ],
            tool_calls=[{"id": "call-1", "name": "t", "args": {}}],
        )

        values = await self._run_turn(
            component,
            [completion, AIMessage(id="msg_answer", content="It is 2.8.0.")],
            base_flow_state,
        )

        log = values[FlowStateKeys.UI_CHAT_LOG]
        assert (log[0]["message_id"], log[0]["content"]) == (
            "msg_tools",
            "Let me check.",
        )
        (card,) = [entry for entry in log if entry["message_id"] == "srvtoolu_1"]
        assert card["status"] == ToolStatus.CANCELLED

    @staticmethod
    def _assert_search_card(card):
        assert (card["message_type"], card["message_id"]) == (
            MessageTypeEnum.TOOL,
            "srvtoolu_1",
        )
        assert card["status"] == ToolStatus.SUCCESS
        assert card["tool_info"]["sources"] == [
            {"title": _SEARCH_RESULT_TITLE, "url": _SEARCH_RESULT_URL}
        ]

    @pytest.mark.asyncio
    async def test_search_run_by_a_truncated_response_keeps_its_card(
        self, make_agent_component, base_flow_state
    ):
        """The truncated response holds the call and its result, which the retried one does not repeat."""
        component = make_agent_component(
            inputs=["context:user_input"], ui_log_events=self._CHAT_UI_LOG_EVENTS
        )
        _, search, result, _ = _anthropic_search_answer().content
        truncated = AIMessage(
            id="msg_truncated",
            content=[search, result, {"type": "text", "text": "The latest rel"}],
            response_metadata={"stop_reason": "max_tokens"},
        )
        retried = AIMessage(id="msg_answer", content="The latest release is 2.8.0.")

        values = await self._run_turn(component, [truncated, retried], base_flow_state)

        card, answer = values[FlowStateKeys.UI_CHAT_LOG]
        self._assert_search_card(card)
        assert answer["message_type"] == MessageTypeEnum.AGENT
        assert answer["content"] == "The latest release is 2.8.0."

    @pytest.mark.asyncio
    async def test_streamed_entries_are_replaced_not_duplicated(
        self, make_agent_component, base_flow_state
    ):
        """The state entries reuse the ids the notifier streamed under, so the values event replaces them in place."""
        completion = _anthropic_search_answer()
        component = make_agent_component(
            inputs=["context:user_input"], ui_log_events=self._CHAT_UI_LOG_EVENTS
        )
        values = await self._run_turn(component, completion, base_flow_state)

        client_capabilities.set({"incremental_streaming", "tool_call_streaming"})
        notifier = UserInterface(outbox=Mock(), goal="goal")
        streamed = AIMessageChunk(
            id=completion.id,
            content=[
                {**block, "index": index}
                for index, block in enumerate(completion.content)
            ],
        )
        await notifier.send_event(
            "messages",
            (streamed, {"langgraph_node": component.__entry_hook__()}),
            stream=True,
        )
        streamed_ids = [e["message_id"] for e in notifier.ui_chat_log]

        await notifier.send_event("values", values, stream=True)

        ids = [e["message_id"] for e in notifier.ui_chat_log]
        assert ids == streamed_ids
        assert len(ids) == len(set(ids))
        card = next(
            e for e in notifier.ui_chat_log if e["message_type"] == MessageTypeEnum.TOOL
        )
        assert card["status"] == ToolStatus.SUCCESS


class TestAComponentRecoversAStoppedTurn:
    """A turn stopped after the agent answered, then continued with the status ``recovery``, through a real graph.

    The component and its nodes are real and only the model is scripted. The turn stops the way a stopped turn does: it
    is checkpointed after the agent node, which is where it first reaches the final response or the approval request. It
    is then continued from that checkpoint with the status the chat engine writes. A top-level agent reads the message
    that recovers the turn. A subagent leaves it to its supervisor, so its agent node steps aside too and the turn goes
    on to the outgoing router.
    """

    _GOAL = "the goal the supervisor delegated"
    _ANSWER = AIMessage(content="the model answered")
    _TOOL_CALL = AIMessage(
        content="", tool_calls=[{"id": "call-1", "name": "test_tool", "args": {}}]
    )

    @staticmethod
    def _component(
        make_agent_component, mock_prompt_registry, is_subagent, component_name, replies
    ):
        prompt = mock_prompt_registry.get_on_behalf.return_value
        prompt.ainvoke = AsyncMock(side_effect=replies)
        component = make_agent_component(
            inputs=["context:user_input"],
            require_tool_approval=True,
            pre_approved_tools=[],
        )
        if is_subagent:
            component.description = "subagent under test"
            # Real keys: a real node reads and writes through them, unlike the shared fixture's placeholders.
            component.bind_to_supervisor(
                conversation_history_key=RuntimeIOKey(
                    alias="conversation_history",
                    factory=lambda _: IOKey(
                        target="conversation_history", subkeys=[component_name]
                    ),
                ),
                output_key=RuntimeIOKey(
                    alias="final_answer",
                    factory=lambda _: IOKey(
                        target="context", subkeys=[component_name, "final_answer"]
                    ),
                ),
                goal_key=RuntimeIOKey(
                    alias="goal",
                    factory=lambda _: IOKey(target="context", subkeys=["goal"]),
                ),
                session_id_key=IOKey(
                    target="context", subkeys=["supervisor", "active"], optional=True
                ),
                tool_approval_decision_key=RuntimeIOKey(
                    alias="tool_approval_decision",
                    factory=lambda _: IOKey(
                        target="context", subkeys=[component_name, "decision"]
                    ),
                ),
                cycle_count_key=RuntimeIOKey(
                    alias="cycle_count",
                    factory=lambda _: IOKey(
                        target="context",
                        subkeys=[component_name, "cycle_count"],
                        optional=True,
                    ),
                ),
            )
        return component

    @classmethod
    def _start(cls, base_flow_state, component_name, is_subagent):
        if not is_subagent:
            return base_flow_state
        # What a supervisor's delegation gives its subagent: the goal, and a history that starts with it.
        return {
            **base_flow_state,
            "context": {**base_flow_state["context"], "goal": cls._GOAL},
            "conversation_history": {component_name: [HumanMessage(content=cls._GOAL)]},
        }

    @staticmethod
    def _compile(component, router, saver, stop_after_the_agent):
        graph = StateGraph(FlowState)
        component.attach(graph, router)
        graph.set_entry_point(component.__entry_hook__())
        return graph.compile(
            checkpointer=saver,
            interrupt_after=[component.__entry_hook__()]
            if stop_after_the_agent
            else [],
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "is_subagent,expected_model_calls,expected_status",
        [
            # The agent reads the message that recovers the turn, so the recovery is over.
            (False, 2, WorkflowStatusEnum.EXECUTION),
            # The message is its supervisor's: the model was asked once, before the stop, and the turn stays
            # recovering for the supervisor's agent to end.
            (True, 1, WorkflowStatusEnum.RECOVERY),
        ],
        ids=["top_level", "subagent"],
    )
    @pytest.mark.parametrize(
        "first_reply",
        [_ANSWER, _TOOL_CALL],
        ids=[
            "stopped_before_the_final_response",
            "stopped_before_the_approval_request",
        ],
    )
    async def test_the_turn_continues_from_where_it_stopped(
        self,
        make_agent_component,
        mock_prompt_registry,
        base_flow_state,
        component_name,
        is_subagent,
        expected_model_calls,
        expected_status,
        first_reply,
    ):
        component = self._component(
            make_agent_component,
            mock_prompt_registry,
            is_subagent,
            component_name,
            [first_reply, self._ANSWER, self._ANSWER],
        )
        prompt = mock_prompt_registry.get_on_behalf.return_value
        router = Mock()
        router.route.return_value = END
        saver = InMemorySaver()
        config = {
            "configurable": {"thread_id": "turn"},
            "recursion_limit": RECURSION_LIMIT,
        }
        await self._compile(component, router, saver, True).ainvoke(
            self._start(base_flow_state, component_name, is_subagent), config
        )
        router.route.assert_not_called()

        result = await self._compile(component, router, saver, False).ainvoke(
            Command(update={"status": WorkflowStatusEnum.RECOVERY}), config
        )

        # The outgoing router is reached once, and from the end of a run.
        router.route.assert_called_once()
        assert prompt.ainvoke.await_count == expected_model_calls
        assert result["status"] == expected_status

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "is_subagent", [False, True], ids=["top_level", "subagent"]
    )
    async def test_a_call_stopped_before_its_approval_was_asked_for_is_settled_once(
        self,
        make_agent_component,
        mock_prompt_registry,
        base_flow_state,
        component_name,
        mock_toolset,
        mock_tool,
        is_subagent,
    ):
        """The turn stops after the agent asked for a tool, so no node of the turn ever touched the call's card.

        The router sends the recovering turn straight to the agent, which skips the tool node. The card the stopped run
        streamed as pending would spin, so the agent settles it, and a node that settled it first isn't asked to again.
        """
        component = self._component(
            make_agent_component,
            mock_prompt_registry,
            is_subagent,
            component_name,
            [self._TOOL_CALL, self._ANSWER, self._ANSWER],
        )
        mock_toolset.get.return_value = mock_tool
        # What the chat surface shows: without the events, nothing reaches the transcript.
        component.ui_log_events = list(AgentComponent.CHAT_PARTIAL_UI_LOG_EVENTS)
        router = Mock()
        router.route.return_value = END
        saver = InMemorySaver()
        config = {
            "configurable": {"thread_id": "turn"},
            "recursion_limit": RECURSION_LIMIT,
        }
        await self._compile(component, router, saver, True).ainvoke(
            self._start(base_flow_state, component_name, is_subagent), config
        )

        result = await self._compile(component, router, saver, False).ainvoke(
            Command(update={"status": WorkflowStatusEnum.RECOVERY}), config
        )

        cards = [
            entry
            for entry in result["ui_chat_log"]
            if entry["message_type"] == MessageTypeEnum.TOOL
        ]
        assert [(card["message_id"], card["status"]) for card in cards] == [
            ("call-1", ToolStatus.FAILURE)
        ]

    @pytest.mark.asyncio
    async def test_a_turn_that_is_not_recovering_finishes_without_calling_the_agent_again(
        self,
        make_agent_component,
        mock_prompt_registry,
        base_flow_state,
        component_name,
    ):
        """Control: continued from the same checkpoint under any other status, the turn only finishes."""
        component = self._component(
            make_agent_component,
            mock_prompt_registry,
            False,
            component_name,
            [self._ANSWER, self._ANSWER],
        )
        prompt = mock_prompt_registry.get_on_behalf.return_value
        router = Mock()
        router.route.return_value = END
        saver = InMemorySaver()
        config = {
            "configurable": {"thread_id": "turn"},
            "recursion_limit": RECURSION_LIMIT,
        }
        await self._compile(component, router, saver, True).ainvoke(
            base_flow_state, config
        )

        await self._compile(component, router, saver, False).ainvoke(
            Command(update={"status": WorkflowStatusEnum.EXECUTION}), config
        )

        assert prompt.ainvoke.await_count == 1
        router.route.assert_called_once()


class _PlainTool(BaseTool):
    name: str = "plain"
    description: str = "A tool with no say in when the agent finishes."

    def _run(self, *args: Any, **kwargs: Any) -> str:
        return ""


class _ObjectingTool(_PlainTool):
    name: str = "objecting"
    objection: Optional[str] = None

    def completion_objection(self, variables: Mapping[str, Any]) -> Optional[str]:
        return self.objection and f"{self.objection} ({variables['goal']})"


def _guard_toolset(*tools: Any) -> Toolset:
    toolset = Mock(spec=Toolset)
    toolset.bindable = list(tools)
    return toolset


def test_no_guard_when_no_tool_objects_to_completion():
    # A mocked tool or an MCP tool config answers to any attribute, so only a real method on a tool class counts.
    toolset = _guard_toolset(_PlainTool(), Mock(), {"llm_name": "mcp_tool"})

    assert _toolset_completion_guard(toolset) is None


def test_guard_returns_the_first_objection_with_the_prompt_variables():
    toolset = _guard_toolset(
        _PlainTool(),
        _ObjectingTool(),
        _ObjectingTool(objection="Not yet"),
        _ObjectingTool(objection="Never reached"),
    )

    guard = _toolset_completion_guard(toolset)

    assert guard is not None
    assert guard({"goal": "review"}) == "Not yet (review)"


def test_guard_accepts_when_every_tool_accepts():
    guard = _toolset_completion_guard(_guard_toolset(_ObjectingTool()))

    assert guard is not None
    assert guard({"goal": "review"}) is None
