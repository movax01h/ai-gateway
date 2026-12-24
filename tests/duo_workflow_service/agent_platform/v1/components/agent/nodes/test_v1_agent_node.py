# pylint: disable=file-naming-for-tests, too-many-lines
import copy
import importlib
from dataclasses import fields, replace
from datetime import datetime
from typing import Any, cast
from unittest.mock import AsyncMock, Mock, call, patch

import litellm
import pytest
from anthropic import APIStatusError
from langchain_core.exceptions import ContextOverflowError
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import BaseTool
from langgraph.graph import END, START, StateGraph
from langgraph.types import Overwrite

from ai_gateway.prompts import Prompt
from ai_gateway.prompts.config import ModelClassProvider
from ai_gateway.prompts.config.base import PromptConfig
from ai_gateway.prompts.config.template import Template
from duo_workflow_service.agent_platform.core.inbox import (
    Address,
    Answer,
    Claimant,
    Component,
    Message,
    Recovery,
    RunInbox,
    TaskId,
    TextPart,
    User,
)
from duo_workflow_service.agent_platform.core.inbox.message import (
    Decision,
    InboundMessage,
    InvalidInput,
    inbound_message,
)
from duo_workflow_service.agent_platform.node_naming import component_name_from_node
from duo_workflow_service.agent_platform.utils.exceptions import (
    ModelRefusalError,
)
from duo_workflow_service.agent_platform.utils.tool_event_tracker import (
    WorkflowEventTracker,
)
from duo_workflow_service.agent_platform.v1.components.agent.framework_messages import (
    FRAMEWORK_WRITTEN_KWARG,
)
from duo_workflow_service.agent_platform.v1.components.agent.nodes._recovery import (
    InterruptedCallSettler,
)
from duo_workflow_service.agent_platform.v1.components.agent.nodes._session import (
    DEFAULT_SESSION_ID_KEY,
)
from duo_workflow_service.agent_platform.v1.components.agent.nodes.agent_node import (
    _LITELLM_EMPTY_CONTENT_PLACEHOLDER,
    AgentFinalOutput,
    AgentNode,
    AgentStuckError,
    CycleBudget,
    WrapUpPrompt,
    _AnswerCheck,
)
from duo_workflow_service.agent_platform.v1.components.agent.nodes.final_response_node import (
    FinalResponseNode,
)
from duo_workflow_service.agent_platform.v1.components.agent.ui_log import (
    UILogEventsAgent,
    agent_tools_ui_log_writer_class,
)
from duo_workflow_service.agent_platform.v1.state import (
    FlowState,
    FlowStateKeys,
    IOKey,
    RuntimeIOKey,
    merge_nested_dict,
)
from duo_workflow_service.agent_platform.v1.ui_log import UIHistory
from duo_workflow_service.audit_events.collector import AuditEventCollector
from duo_workflow_service.audit_events.context import audit_collector_context
from duo_workflow_service.audit_events.event_types import AuditEventType
from duo_workflow_service.conversation.history_optimizer.optimizers.compaction import (
    COMPACTION_CONTINUE_MESSAGE,
)
from duo_workflow_service.conversation.history_optimizer.pipeline import (
    HistoryOptimizerPipeline,
)
from duo_workflow_service.conversation.history_optimizer.schema import (
    CompactionResult,
)
from duo_workflow_service.entities import (
    MessageTypeEnum,
    ToolStatus,
    UiChatLog,
    WorkflowStatusEnum,
)
from duo_workflow_service.entities.image_blocks import (
    IMAGE_LIMIT_LATEST_MESSAGE,
    IMAGE_LIMIT_SEEN_MESSAGE,
    IMAGE_REJECTED_LATEST_CUSTOM_MESSAGE,
    IMAGE_REJECTED_LATEST_MESSAGE,
    IMAGE_REJECTED_SEEN_CUSTOM_MESSAGE,
    IMAGE_REJECTED_SEEN_MESSAGE,
    IMAGE_REJECTED_UI_MESSAGE,
    IMAGE_SUPPORT_HELP_ANCHOR,
    IMAGE_SUPPORT_HELP_PATH,
    IMAGE_TOO_LARGE_MESSAGE,
    image_content_block,
    is_image_content_block,
)
from duo_workflow_service.entities.native_web_history import was_secured
from duo_workflow_service.errors.error_handler import ModelError, ModelErrorType
from duo_workflow_service.executor.outbox import Outbox
from duo_workflow_service.gitlab.help_links import gitlab_web_url
from duo_workflow_service.interceptors.route.usage_billing import (
    SelfHostedBillingPromptCallbackHandler,
)
from duo_workflow_service.tools.web_search import (
    mark_next_call_unbilled,
)
from lib.events import GLReportingEventContext
from lib.internal_events import InternalEventAdditionalProperties


@pytest.fixture(autouse=True)
def prepare_container(  # pylint: disable=unused-argument  # fixture-on-fixture ordering dep
    mock_duo_workflow_service_container,
):
    """Native web calls are tracked through the wired internal events client."""


@pytest.fixture(name="mock_prompt")
def mock_prompt_fixture(mock_ai_message):
    """Fixture for mock prompt."""
    mock_prompt = Mock(spec=Prompt)
    mock_prompt.model = Mock()
    mock_prompt.model.model_name = "claude-3-sonnet"
    mock_prompt.model_provider = "anthropic"
    mock_prompt.model_vendor = "anthropic"
    mock_prompt.reported_model_name = "claude-3-sonnet"
    mock_prompt.ainvoke = AsyncMock(return_value=mock_ai_message)

    return mock_prompt


@pytest.fixture(name="conversation_history_key")
def conversation_history_key_fixture(component_name):
    """Fixture for conversation history IOKey."""
    return IOKey(
        target="conversation_history",
        subkeys=[component_name],
        optional=True,
    )


@pytest.fixture(name="agent_node")
def agent_node_fixture(
    flow_id,
    mock_prompt,
    inputs,
    conversation_history_key,
    mock_internal_event_client,
    optimizer_pipeline,
):
    """Fixture for AgentNode instance (default, no response schema)."""
    return AgentNode(
        tracker=WorkflowEventTracker(
            flow_id=flow_id,
            flow_type=GLReportingEventContext.from_workflow_definition(
                "software_development"
            ),
            internal_event_client=mock_internal_event_client,
        ),
        name="test_agent_node",
        prompt=mock_prompt,
        inputs=inputs,
        conversation_history_key=RuntimeIOKey(
            alias="conversation_history", factory=lambda _: conversation_history_key
        ),
        invoke_config={},
        optimizer_pipeline=optimizer_pipeline,
    )


@pytest.fixture(name="agent_node_with_schema")
def agent_node_with_schema_fixture(
    flow_id,
    mock_prompt,
    inputs,
    conversation_history_key,
    mock_internal_event_client,
    optimizer_pipeline,
):
    """Fixture for AgentNode instance with AgentFinalOutput response schema."""
    return AgentNode(
        tracker=WorkflowEventTracker(
            flow_id=flow_id,
            flow_type=GLReportingEventContext.from_workflow_definition(
                "software_development"
            ),
            internal_event_client=mock_internal_event_client,
        ),
        name="test_agent_node",
        prompt=mock_prompt,
        inputs=inputs,
        conversation_history_key=RuntimeIOKey(
            alias="conversation_history", factory=lambda _: conversation_history_key
        ),
        invoke_config={},
        optimizer_pipeline=optimizer_pipeline,
        response_schema=AgentFinalOutput,
    )


@pytest.fixture(name="mock_get_vars_from_state")
def mock_get_vars_from_state_fixture(prompt_variables):
    with patch(
        "duo_workflow_service.agent_platform.v1.components.agent.nodes.agent_node.get_vars_from_state"
    ) as mock_get_vars_from_state:
        mock_get_vars_from_state.return_value = prompt_variables
        yield mock_get_vars_from_state


@pytest.fixture(name="_mock_get_vars_from_state")
def _mock_get_vars_from_state_fixture(prompt_variables):
    """Side-effect fixture: mocks get_vars_from_state (use when return value is not needed in test)."""
    with patch(
        "duo_workflow_service.agent_platform.v1.components.agent.nodes.agent_node.get_vars_from_state"
    ) as mock_get_vars_from_state:
        mock_get_vars_from_state.return_value = prompt_variables
        yield mock_get_vars_from_state


@pytest.fixture(name="optimizer_pipeline")
def optimizer_pipeline_fixture():
    """Passthrough pipeline mock: returns history unchanged with no results."""
    pipeline = Mock(spec=HistoryOptimizerPipeline)

    async def passthrough(history):
        return history, []

    pipeline.optimize = AsyncMock(side_effect=passthrough)
    return pipeline


FAKE_RUNTIME_VARS = {
    "current_date": "2026-01-01",
    "current_time": "12:00:00",
    "current_timezone": "UTC",
}


@pytest.fixture(name="_mock_predefined_runtime_variables")
def _mock_predefined_runtime_variables_fixture():
    """Fixture for mocking _predefined_runtime_variables to return deterministic values."""
    with patch.object(
        AgentNode,
        "_predefined_runtime_variables",
        return_value=FAKE_RUNTIME_VARS,
    ):
        yield


class TestAgentNode:
    """Test suite for AgentNode class focusing on the run method."""

    @pytest.mark.asyncio
    async def test_run_success_with_empty_history(
        self,
        mock_prompt,
        inputs,
        agent_node,
        base_flow_state,
        mock_ai_message,
        component_name,
        prompt_variables,
        mock_get_vars_from_state,
        _mock_predefined_runtime_variables,
    ):
        """Test successful run with empty conversation history."""

        result = await agent_node.run(base_flow_state)

        # Verify result structure (with replace mode: full history returned)
        assert FlowStateKeys.CONVERSATION_HISTORY in result
        assert component_name in result[FlowStateKeys.CONVERSATION_HISTORY]
        assert result[FlowStateKeys.CONVERSATION_HISTORY][component_name] == [
            mock_ai_message
        ]

        mock_get_vars_from_state.assert_called_once_with(
            inputs,
            base_flow_state,
        )
        mock_prompt.ainvoke.assert_called_once_with(
            input={
                **prompt_variables,
                "history": [],
                **FAKE_RUNTIME_VARS,
            },
            config={},
            operation_type=None,
        )

    @pytest.mark.asyncio
    async def test_run_merges_prompt_template_inputs(
        self,
        flow_id,
        mock_prompt,
        inputs,
        conversation_history_key,
        mock_internal_event_client,
        optimizer_pipeline,
        base_flow_state,
        prompt_variables,
        mock_get_vars_from_state,
        _mock_predefined_runtime_variables,
    ):
        """Build-time `prompt_template_inputs` (e.g. `tools_enabled`) are merged into every prompt invocation so the
        template can branch on them."""
        node = AgentNode(
            tracker=WorkflowEventTracker(
                flow_id=flow_id,
                flow_type=GLReportingEventContext.from_workflow_definition(
                    "software_development"
                ),
                internal_event_client=mock_internal_event_client,
            ),
            name="test_agent_node",
            prompt=mock_prompt,
            inputs=inputs,
            conversation_history_key=RuntimeIOKey(
                alias="conversation_history", factory=lambda _: conversation_history_key
            ),
            invoke_config={},
            optimizer_pipeline=optimizer_pipeline,
            prompt_template_inputs={"tools_enabled": {"web_search": True}},
        )

        await node.run(base_flow_state)

        mock_prompt.ainvoke.assert_called_once_with(
            input={
                "tools_enabled": {"web_search": True},
                **prompt_variables,
                "history": [],
                **FAKE_RUNTIME_VARS,
            },
            config={},
            operation_type=None,
        )

    @pytest.mark.asyncio
    async def test_run_success_with_existing_history(
        self,
        mock_prompt,
        inputs,
        agent_node,
        flow_state_with_history,
        mock_ai_message,
        component_name,
        prompt_variables,
        mock_get_vars_from_state,
        _mock_predefined_runtime_variables,
    ):
        """Test successful run with existing conversation history."""
        existing_history = flow_state_with_history[FlowStateKeys.CONVERSATION_HISTORY][
            component_name
        ]

        result = await agent_node.run(flow_state_with_history)

        # Verify result structure (with replace mode: full history returned)
        assert FlowStateKeys.CONVERSATION_HISTORY in result
        assert component_name in result[FlowStateKeys.CONVERSATION_HISTORY]
        # Replace mode: existing history + new completion
        assert result[FlowStateKeys.CONVERSATION_HISTORY][component_name] == [
            *existing_history,
            mock_ai_message,
        ]

        mock_get_vars_from_state.assert_called_once_with(
            inputs,
            flow_state_with_history,
        )
        mock_prompt.ainvoke.assert_called_once_with(
            input={
                **prompt_variables,
                "history": existing_history,
                **FAKE_RUNTIME_VARS,
            },
            config={},
            operation_type=None,
        )

    @pytest.mark.asyncio
    async def test_run_with_missing_component_in_history(
        self,
        mock_prompt,
        inputs,
        agent_node,
        base_flow_state,
        mock_ai_message,
        component_name,
        prompt_variables,
        mock_get_vars_from_state,
        _mock_predefined_runtime_variables,
    ):
        """Test run method with conversation_history missing the component key."""
        base_flow_state[FlowStateKeys.CONVERSATION_HISTORY] = {}

        result = await agent_node.run(base_flow_state)

        # Verify result structure (with replace mode: full history returned)
        assert FlowStateKeys.CONVERSATION_HISTORY in result
        assert component_name in result[FlowStateKeys.CONVERSATION_HISTORY]
        assert result[FlowStateKeys.CONVERSATION_HISTORY][component_name] == [
            mock_ai_message
        ]

        mock_get_vars_from_state.assert_called_once_with(
            inputs,
            base_flow_state,
        )
        mock_prompt.ainvoke.assert_called_once_with(
            input={
                **prompt_variables,
                "history": [],
                **FAKE_RUNTIME_VARS,
            },
            config={},
            operation_type=None,
        )

    @pytest.mark.parametrize(
        ("error_factory", "expected_status_code", "expected_message"),
        [
            pytest.param(
                lambda: APIStatusError(
                    "Rate limit exceeded", response=Mock(status_code=429), body=None
                ),
                429,
                "Rate limit exceeded",
                id="anthropic_rate_limit",
            ),
            pytest.param(
                lambda: litellm.RateLimitError(
                    message="Rate limit exceeded",
                    llm_provider="fireworks_ai",
                    model="test-model",
                ),
                429,
                "litellm.RateLimitError: Rate limit exceeded",
                id="litellm_rate_limit",
            ),
            pytest.param(
                lambda: litellm.InternalServerError(
                    message="Internal server error",
                    llm_provider="fireworks_ai",
                    model="test-model",
                ),
                500,
                "litellm.InternalServerError: Internal server error",
                id="litellm_internal_server_error",
            ),
            pytest.param(
                lambda: litellm.ServiceUnavailableError(
                    message="Service temporarily unavailable",
                    llm_provider="fireworks_ai",
                    model="test-model",
                ),
                503,
                "litellm.ServiceUnavailableError: Service temporarily unavailable",
                id="litellm_service_unavailable",
            ),
            pytest.param(
                lambda: litellm.UnsupportedParamsError(
                    message="Unsupported parameter",
                    llm_provider="fireworks_ai",
                    model="test-model",
                ),
                400,
                "litellm.UnsupportedParamsError: Unsupported parameter",
                id="litellm_unsupported_params_error",
            ),
        ],
    )
    @pytest.mark.asyncio
    async def test_run_retries_api_status_error(
        self,
        flow_id,
        inputs,
        conversation_history_key,
        component_name,
        mock_internal_event_client,
        optimizer_pipeline,
        base_flow_state,
        mock_ai_message,
        mock_prompt,
        error_factory,
        expected_status_code,
        expected_message,
    ):
        """Test run method handles retryable API status errors."""
        mock_prompt.ainvoke = AsyncMock(side_effect=[error_factory(), mock_ai_message])

        with patch(
            "duo_workflow_service.agent_platform.v1.components.agent.nodes.agent_node.ModelErrorHandler",
        ) as mock_error_handler_cls:
            mock_error_handler = Mock()
            mock_error_handler_cls.return_value = mock_error_handler
            mock_error_handler.get_error_type.return_value = (
                ModelErrorType.RATE_LIMIT_ERROR
            )
            mock_error_handler.handle_error = AsyncMock()

            agent_node = AgentNode(
                tracker=WorkflowEventTracker(
                    flow_id=flow_id,
                    flow_type=GLReportingEventContext.from_workflow_definition(
                        "software_development"
                    ),
                    internal_event_client=mock_internal_event_client,
                ),
                name="test_agent_node",
                prompt=mock_prompt,
                inputs=inputs,
                conversation_history_key=RuntimeIOKey(
                    alias="conversation_history",
                    factory=lambda _: conversation_history_key,
                ),
                invoke_config={},
                optimizer_pipeline=optimizer_pipeline,
            )
            result = await agent_node.run(base_flow_state)

            mock_error_handler.get_error_type.assert_called_once_with(
                expected_status_code
            )

            # Verify error handler was called
            mock_error_handler.handle_error.assert_called_once()
            error = mock_error_handler.handle_error.call_args[0][0]
            assert isinstance(error, ModelError)
            assert error.error_type == ModelErrorType.RATE_LIMIT_ERROR
            assert error.status_code == expected_status_code
            assert error.message == expected_message

            # Verify successful result after retry
            assert FlowStateKeys.CONVERSATION_HISTORY in result
            assert component_name in result[FlowStateKeys.CONVERSATION_HISTORY]
            assert result[FlowStateKeys.CONVERSATION_HISTORY][component_name] == [
                mock_ai_message
            ]

            # Verify prompt was called twice (first failed, second succeeded)
            assert mock_prompt.ainvoke.call_count == 2

    @pytest.mark.asyncio
    async def test_run_context_overflow_error_is_handled(
        self,
        flow_id,
        inputs,
        conversation_history_key,
        component_name,
        mock_internal_event_client,
        optimizer_pipeline,
        base_flow_state,
        mock_ai_message,
        mock_prompt,
    ):
        """ContextOverflowError is caught and mapped to REQUEST_TOO_LARGE ModelError."""
        overflow_error = ContextOverflowError(
            "Your input exceeds the context window of this model."
        )
        mock_prompt.ainvoke = AsyncMock(side_effect=[overflow_error, mock_ai_message])

        with patch(
            "duo_workflow_service.agent_platform.v1.components.agent.nodes.agent_node.ModelErrorHandler",
        ) as mock_error_handler_cls:
            mock_error_handler = Mock()
            mock_error_handler_cls.return_value = mock_error_handler
            mock_error_handler.handle_error = AsyncMock()

            agent_node = AgentNode(
                tracker=WorkflowEventTracker(
                    flow_id=flow_id,
                    flow_type=GLReportingEventContext.from_workflow_definition(
                        "software_development"
                    ),
                    internal_event_client=mock_internal_event_client,
                ),
                name="test_agent_node",
                prompt=mock_prompt,
                inputs=inputs,
                conversation_history_key=RuntimeIOKey(
                    alias="conversation_history",
                    factory=lambda _: conversation_history_key,
                ),
                invoke_config={},
                optimizer_pipeline=optimizer_pipeline,
            )
            result = await agent_node.run(base_flow_state)

            mock_error_handler.handle_error.assert_called_once()
            error = mock_error_handler.handle_error.call_args[0][0]
            assert isinstance(error, ModelError)
            assert error.error_type == ModelErrorType.REQUEST_TOO_LARGE
            assert error.status_code == 413

            assert result[FlowStateKeys.CONVERSATION_HISTORY][component_name] == [
                mock_ai_message
            ]
            assert mock_prompt.ainvoke.call_count == 2

    @pytest.mark.asyncio
    async def test_run_final_answer_combined_with_other_tools(
        self,
        mock_ai_message,
        mock_prompt,
        agent_node_with_schema,
        base_flow_state,
        component_name,
        prompt_variables,
        _mock_predefined_runtime_variables,
    ):
        """Test run method when final_response_tool is combined with other tools."""
        # Create mock AI message with final_response_tool and another tool
        mock_ai_message_invalid = copy.copy(mock_ai_message)
        mock_ai_message_invalid.tool_calls = [
            {
                "name": "final_response_tool",
                "id": "call_1",
                "args": {"final_response": "Done"},
            },
            {"name": "other_tool", "id": "call_2", "args": {"param": "value"}},
        ]

        # Configure prompt to return invalid message first, then valid
        mock_prompt.ainvoke = AsyncMock(
            side_effect=[mock_ai_message_invalid, mock_ai_message]
        )

        result = await agent_node_with_schema.run(base_flow_state)

        # Verify prompt was called twice (first failed validation, second succeeded)
        assert mock_prompt.ainvoke.call_count == 2
        retry_history = [
            mock_ai_message_invalid,
            ToolMessage(
                tool_call_id="call_1",
                content=f"{AgentFinalOutput.tool_title} mustn't be combined with other tool calls",
            ),
            ToolMessage(
                tool_call_id="call_2",
                content=f"{AgentFinalOutput.tool_title} mustn't be combined with other tool calls",
            ),
        ]
        mock_prompt.ainvoke.assert_has_calls(
            [
                call(
                    input={**prompt_variables, "history": [], **FAKE_RUNTIME_VARS},
                    config={},
                    operation_type=None,
                ),
                call(
                    input={
                        **prompt_variables,
                        "history": retry_history,
                        **FAKE_RUNTIME_VARS,
                    },
                    config={},
                    operation_type=None,
                ),
            ]
        )

        # Verify the method retried and returned successful result (with replace mode: full history)
        assert FlowStateKeys.CONVERSATION_HISTORY in result
        assert component_name in result[FlowStateKeys.CONVERSATION_HISTORY]
        # Replace mode returns full history: retry_history + final completion
        assert result[FlowStateKeys.CONVERSATION_HISTORY][component_name] == [
            *retry_history,
            mock_ai_message,
        ]

    @pytest.mark.asyncio
    async def test_run_valid_final_answer_tool(
        self,
        mock_ai_message,
        mock_prompt,
        agent_node_with_schema,
        base_flow_state,
        component_name,
    ):
        """Test run method with valid final_response_tool."""
        # Create mock AI message with valid final_response_tool
        mock_ai_message.tool_calls = [
            {
                "name": "final_response_tool",
                "id": "call_1",
                "args": {"final_response": "Task completed successfully"},
            },
        ]

        mock_prompt.ainvoke = AsyncMock(return_value=mock_ai_message)

        result = await agent_node_with_schema.run(base_flow_state)

        # Verify successful result (with replace mode: full history)
        assert FlowStateKeys.CONVERSATION_HISTORY in result
        assert component_name in result[FlowStateKeys.CONVERSATION_HISTORY]
        assert result[FlowStateKeys.CONVERSATION_HISTORY][component_name] == [
            mock_ai_message
        ]

        # Verify prompt was called only once (validation passed)
        assert agent_node_with_schema._prompt.ainvoke.call_count == 1

    @pytest.mark.asyncio
    async def test_run_invalid_final_answer_tool_validation_error(
        self,
        prompt_variables,
        mock_ai_message,
        mock_prompt,
        agent_node_with_schema,
        base_flow_state,
        component_name,
        _mock_predefined_runtime_variables,
    ):
        """Test run method when final_response_tool has validation error."""
        # Create mock AI message with invalid final_response_tool args
        mock_ai_message_invalid = copy.copy(mock_ai_message)
        mock_ai_message_invalid.tool_calls = [
            {
                "name": "final_response_tool",
                "id": "call_1",
                "args": {"wrong_field": "value"},
            },  # Missing required field
        ]

        mock_prompt.ainvoke = AsyncMock(
            side_effect=[mock_ai_message_invalid, mock_ai_message]
        )

        result = await agent_node_with_schema.run(base_flow_state)

        # Verify the method retried and returned successful result (with replace mode)
        assert FlowStateKeys.CONVERSATION_HISTORY in result
        assert component_name in result[FlowStateKeys.CONVERSATION_HISTORY]
        # Replace mode returns full history: retry messages + final completion
        history = result[FlowStateKeys.CONVERSATION_HISTORY][component_name]
        assert len(history) == 3  # invalid AI message + tool message + final AI message
        assert history[-1] == mock_ai_message

        # Verify prompt was called twice (first failed validation, second succeeded)
        assert mock_prompt.ainvoke.call_count == 2

        prompt_calls = mock_prompt.ainvoke.call_args_list
        assert prompt_calls[0] == call(
            input={**prompt_variables, "history": [], **FAKE_RUNTIME_VARS},
            config={},
            operation_type=None,
        )

        retry_messages_history = prompt_calls[1][1]["input"]["history"]
        assert len(retry_messages_history) == 2
        assert isinstance(retry_messages_history[0], AIMessage)
        assert isinstance(retry_messages_history[1], ToolMessage)
        assert retry_messages_history[1].tool_call_id == "call_1"
        assert (
            f"{AgentFinalOutput.tool_title} raised validation error:"
            in retry_messages_history[1].content
        )


class TestAgentNodeClaim:
    """An agent takes what is its own from the run's inbox, which reaches it as the graph's runtime context."""

    DEVELOPER = Claimant(recipient=Address.of("developer"), accepts_unaddressed=True)
    LATER = TaskId("a-later-task")

    @pytest.fixture(autouse=True)
    def _a_prompt_that_renders_messages(self, mock_prompt):
        mock_prompt.message_tpl = Mock()
        mock_prompt.render_message = AsyncMock(
            return_value=HumanMessage(content="rendered")
        )

    @pytest.fixture(autouse=True)
    def _a_model_that_answers(self, mock_prompt):
        # A run with an inbox reads the reply's ID, so the reply is a real message.
        mock_prompt.ainvoke = AsyncMock(return_value=AIMessage(content="answer"))

    @staticmethod
    def _message(id: str, recipient: str | None = None) -> Message:
        return Message(
            id=id,
            content=(TextPart(type="text", text=f"Text of {id}"),),
            sender=User(),
            recipient=recipient,
        )

    @staticmethod
    def _inbox(*messages: Message) -> RunInbox:
        inbox = RunInbox()
        for message in messages:
            inbox.put(message)

        return inbox

    @staticmethod
    async def _run(agent_node, state, inbox):
        graph = StateGraph(FlowState, context_schema=RunInbox)
        graph.add_node("agent", agent_node.run)
        graph.add_edge(START, "agent")
        graph.add_edge("agent", END)

        return await graph.compile().ainvoke(state, context=inbox)

    @pytest.mark.asyncio
    async def test_it_claims_what_its_component_says_is_its_own(
        self,
        agent_node,
        base_flow_state,
        mock_get_vars_from_state,  # pylint: disable=unused-argument  # activates the mock
        _mock_predefined_runtime_variables,
    ):
        unaddressed = self._message("unaddressed")
        own = self._message("own", "developer")
        for_another = self._message("for-another", "tester")
        inbox = self._inbox(unaddressed, for_another, own)
        agent_node.claimant = lambda _state: self.DEVELOPER

        await self._run(agent_node, base_flow_state, inbox)

        # Nothing of the agent's is left for a later task, and what's addressed elsewhere is.
        assert inbox.claim(self.LATER, self.DEVELOPER) == ()
        assert inbox.claim(
            TaskId("the-tester"), Claimant(recipient=Address.of("tester"))
        ) == (for_another,)

    @pytest.mark.asyncio
    async def test_the_claimant_is_resolved_from_the_state_the_node_runs_on(
        self,
        agent_node,
        base_flow_state,
        mock_get_vars_from_state,  # pylint: disable=unused-argument  # activates the mock
        _mock_predefined_runtime_variables,
    ):
        # A subagent's address exists only in the state its dispatcher seeded.
        this_run = Claimant(
            recipient=Address.of("supervisor").child("developer", "call-1")
        )
        own = self._message("own", str(this_run.recipient))
        for_another_run = self._message("another", "supervisor/developer#call-2")
        inbox = self._inbox(own, for_another_run)
        agent_node.claimant = lambda state: Claimant(
            recipient=Address.of("supervisor").child(
                "developer", state["context"]["call_id"]
            )
        )
        state = {**base_flow_state, "context": {"call_id": "call-1"}}

        await self._run(agent_node, state, inbox)

        assert inbox.claim(self.LATER, this_run) == ()
        assert inbox.claim(
            TaskId("the-other-run"),
            Claimant(recipient=Address.of("supervisor").child("developer", "call-2")),
        ) == (for_another_run,)

    @pytest.mark.asyncio
    async def test_without_an_inbox_it_runs_as_before(
        self,
        mock_prompt,
        agent_node,
        base_flow_state,
        mock_get_vars_from_state,  # pylint: disable=unused-argument  # activates the mock
        _mock_predefined_runtime_variables,
    ):
        claimant = Mock(return_value=self.DEVELOPER)
        agent_node.claimant = claimant

        await self._run(agent_node, base_flow_state, None)

        mock_prompt.ainvoke.assert_called_once()
        claimant.assert_not_called()


class TestAgentNodeContextLimits:
    """Test suite for AgentNode stamping per-agent context-window limits."""

    @pytest.fixture(name="agent_node_with_limit")
    def agent_node_with_limit_fixture(
        self,
        flow_id,
        mock_prompt,
        inputs,
        conversation_history_key,
        mock_internal_event_client,
        optimizer_pipeline,
    ):
        """AgentNode constructed with an explicit per-agent max_context_tokens."""
        return AgentNode(
            tracker=WorkflowEventTracker(
                flow_id=flow_id,
                flow_type=GLReportingEventContext.from_workflow_definition(
                    "software_development"
                ),
                internal_event_client=mock_internal_event_client,
            ),
            name="test_agent_node",
            prompt=mock_prompt,
            inputs=inputs,
            conversation_history_key=RuntimeIOKey(
                alias="conversation_history",
                factory=lambda _: conversation_history_key,
            ),
            invoke_config={},
            optimizer_pipeline=optimizer_pipeline,
            max_context_tokens=64000,
        )

    @pytest.mark.asyncio
    async def test_run_stamps_agent_context_limits_keyed_by_history_slot(
        self,
        agent_node_with_limit,
        base_flow_state,
        component_name,
        _mock_get_vars_from_state,
        _mock_predefined_runtime_variables,
    ):
        """The resolved max is stamped into agent_context_limits under the conversation_history key."""
        result = await agent_node_with_limit.run(base_flow_state)

        assert FlowStateKeys.AGENT_CONTEXT_LIMITS in result
        assert result[FlowStateKeys.AGENT_CONTEXT_LIMITS] == {component_name: 64000}


class TestAgentNodeHistoryOptimization:
    """Test suite for AgentNode history-optimizer pipeline support."""

    def test_agent_node_stores_optimizer_pipeline(
        self,
        agent_node,
        optimizer_pipeline,
    ):
        """AgentNode stores the pipeline it was constructed with."""
        assert agent_node._optimizer_pipeline is optimizer_pipeline

    @pytest.mark.asyncio
    async def test_run_calls_optimizer_pipeline_with_history(
        self,
        agent_node,
        base_flow_state,
        optimizer_pipeline,
        _mock_get_vars_from_state,
    ):
        """Run() passes the conversation history to the pipeline."""
        await agent_node.run(base_flow_state)

        optimizer_pipeline.optimize.assert_called_once_with([])

    @pytest.mark.asyncio
    async def test_run_uses_optimized_history(
        self,
        agent_node,
        base_flow_state,
        mock_prompt,
        optimizer_pipeline,
        prompt_variables,
        _mock_get_vars_from_state,
        _mock_predefined_runtime_variables,
    ):
        """Run() invokes the LLM with the pipeline-optimized history."""
        optimized = [HumanMessage(content="optimized")]

        async def optimize(history):
            return optimized, []

        optimizer_pipeline.optimize = AsyncMock(side_effect=optimize)

        await agent_node.run(base_flow_state)

        mock_prompt.ainvoke.assert_called_once_with(
            input={
                **prompt_variables,
                "history": optimized,
                **FAKE_RUNTIME_VARS,
            },
            config={},
            operation_type=None,
        )

    @pytest.mark.asyncio
    async def test_run_calls_restore_message_consistency(
        self,
        agent_node,
        base_flow_state,
        _mock_get_vars_from_state,
    ):
        """restore_message_consistency is called on history after optimization."""
        with patch(
            "duo_workflow_service.agent_platform.v1.components.agent.nodes.agent_node.restore_message_consistency",
        ) as mock_restore:
            mock_restore.side_effect = lambda h: h

            await agent_node.run(base_flow_state)

            mock_restore.assert_called_once_with([])

    @pytest.fixture(name="compaction_ui_log")
    def compaction_ui_log_fixture(self) -> UiChatLog:
        """A minimal compaction tool-card UiChatLog entry."""
        return UiChatLog(
            message_type=MessageTypeEnum.TOOL,
            message_sub_type="compaction",
            content="Summarized 5 messages",
            timestamp="2026-01-01T00:00:00+00:00",
            status=ToolStatus.SUCCESS,
            correlation_id=None,
            tool_info=None,
            additional_context=None,
            message_id="compaction-test-id",
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "optimization_result,expect_compaction_log",
        [
            ("with_logs", True),
            ("no_logs", False),
            ("no_results", False),
        ],
    )
    async def test_run_surfaces_optimizer_ui_chat_logs(
        self,
        optimization_result,
        expect_compaction_log,
        agent_node,
        base_flow_state,
        optimizer_pipeline,
        compaction_ui_log,
        _mock_get_vars_from_state,
        _mock_predefined_runtime_variables,
    ):
        """Optimizer ui_chat_logs are appended to the state update when present.

        - ``with_logs``: a result with non-empty ui_chat_logs → card appears.
        - ``no_logs``: a result with empty ui_chat_logs → no card.
        - ``no_results``: pipeline returns no results → no card.
        """
        if optimization_result == "with_logs":
            result_obj = CompactionResult(messages=[], was_modified=True)
            result_obj.ui_chat_logs = [compaction_ui_log]
            results = [result_obj]
        elif optimization_result == "no_logs":
            result_obj = CompactionResult(messages=[], was_modified=False)
            result_obj.ui_chat_logs = []
            results = [result_obj]
        else:  # no_results
            results = []

        async def optimize(history):
            return history, results

        optimizer_pipeline.optimize = AsyncMock(side_effect=optimize)

        result = await agent_node.run(base_flow_state)

        compaction_logs = [
            entry
            for entry in result.get(FlowStateKeys.UI_CHAT_LOG, [])
            if entry.get("message_sub_type") == "compaction"
        ]
        if expect_compaction_log:
            assert len(compaction_logs) == 1
            assert compaction_logs[0]["content"] == "Summarized 5 messages"
            assert compaction_logs[0]["message_id"] == "compaction-test-id"
        else:
            assert len(compaction_logs) == 0

    @pytest.mark.asyncio
    @pytest.mark.usefixtures("incremental_checkpoints_only")
    @pytest.mark.parametrize("was_modified", [True, False])
    async def test_run_trims_ui_chat_log_only_when_history_was_rewritten(
        self,
        was_modified,
        agent_node,
        base_flow_state,
        optimizer_pipeline,
        compaction_ui_log,
        _mock_get_vars_from_state,
        _mock_predefined_runtime_variables,
    ):
        """Under incremental-only writes a rewrite replaces ``ui_chat_log`` with this step's entries; an untouched
        history keeps appending (gitlab-org/gitlab#628017)."""
        result_obj = CompactionResult(messages=[], was_modified=was_modified)
        result_obj.ui_chat_logs = [compaction_ui_log] if was_modified else []

        async def optimize(history):
            return history, [result_obj]

        optimizer_pipeline.optimize = AsyncMock(side_effect=optimize)

        result = await agent_node.run(base_flow_state)

        update = result.get(FlowStateKeys.UI_CHAT_LOG, [])
        if was_modified:
            assert isinstance(update, Overwrite)
            assert update.value[-1]["message_id"] == "compaction-test-id"
        else:
            assert not isinstance(update, Overwrite)

    @pytest.mark.asyncio
    @pytest.mark.usefixtures("incremental_checkpoints_only")
    async def test_run_keeps_appending_when_trim_is_disabled(
        self,
        agent_node,
        base_flow_state,
        optimizer_pipeline,
        compaction_ui_log,
        _mock_get_vars_from_state,
        _mock_predefined_runtime_variables,
    ):
        """Subagent graphs opt out: their final ui_chat_log is appended to the parent's by the dispatch node."""
        agent_node._trim_ui_chat_log = False
        result_obj = CompactionResult(messages=[], was_modified=True)
        result_obj.ui_chat_logs = [compaction_ui_log]

        async def optimize(history):
            return history, [result_obj]

        optimizer_pipeline.optimize = AsyncMock(side_effect=optimize)

        result = await agent_node.run(base_flow_state)

        update = result[FlowStateKeys.UI_CHAT_LOG]
        assert not isinstance(update, Overwrite)
        assert update[-1]["message_id"] == "compaction-test-id"

    @pytest.mark.asyncio
    async def test_run_optimizer_logs_appended_after_base_ui_logs(
        self,
        flow_id,
        mock_prompt,
        inputs,
        conversation_history_key,
        mock_internal_event_client,
        optimizer_pipeline,
        base_flow_state,
        compaction_ui_log,
        _mock_get_vars_from_state,
        _mock_predefined_runtime_variables,
    ):
        """Optimizer UI entries are appended *after* existing ui_chat_log entries.

        The front end sorts by timestamp but silently drops compaction cards that are prepended — appending is the
        required convention (see ChatAgent._append_optimizer_ui_logs).
        """
        ui_history = UIHistory(
            events=[UILogEventsAgent.ON_AGENT_REASONING],
            writer_class=agent_tools_ui_log_writer_class(component_name="test_agent"),
        )
        # Pre-populate the ui_history log so pop_state_updates returns the reasoning entry.
        ui_history.log.warning(
            "Reasoning text",
            event=UILogEventsAgent.ON_AGENT_REASONING,
            message_id="reasoning-id",
        )

        node = AgentNode(
            tracker=WorkflowEventTracker(
                flow_id=flow_id,
                flow_type=GLReportingEventContext.from_workflow_definition(
                    "software_development"
                ),
                internal_event_client=mock_internal_event_client,
            ),
            name="test_agent_node",
            prompt=mock_prompt,
            inputs=inputs,
            conversation_history_key=RuntimeIOKey(
                alias="conversation_history", factory=lambda _: conversation_history_key
            ),
            invoke_config={},
            optimizer_pipeline=optimizer_pipeline,
            ui_history=ui_history,
        )

        compaction_result_obj = CompactionResult(messages=[], was_modified=True)
        compaction_result_obj.ui_chat_logs = [compaction_ui_log]

        async def optimize(history):
            return history, [compaction_result_obj]

        optimizer_pipeline.optimize = AsyncMock(side_effect=optimize)

        result = await node.run(base_flow_state)

        ui_logs = result.get(FlowStateKeys.UI_CHAT_LOG, [])
        assert len(ui_logs) >= 2
        # Compaction card must appear after any base entries (reasoning logs, etc.)
        compaction_indices = [
            i
            for i, entry in enumerate(ui_logs)
            if entry.get("message_sub_type") == "compaction"
        ]
        assert len(compaction_indices) == 1
        compaction_idx = compaction_indices[0]
        # All non-compaction entries must come before the compaction card
        for i, entry in enumerate(ui_logs):
            if entry.get("message_sub_type") != "compaction":
                assert i < compaction_idx, (
                    f"Non-compaction entry at index {i} appears after compaction card at {compaction_idx}"
                )


class TestAgentNodeWebSearchAudit:
    """Flows bind web search too, and those searches fire no tool callback."""

    @staticmethod
    def _collector():
        return AuditEventCollector(
            client=Mock(), workflow_id="42", flush_interval_seconds=1_000
        )

    @pytest.fixture(name="search_block")
    def search_block_fixture(self):
        return {
            "type": "server_tool_use",
            "id": "srvtu_1",
            "name": "web_search",
            "input": {"query": "urllib3 CVE"},
        }

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("block", "event_type", "field", "value"),
        [
            pytest.param(
                {
                    "type": "server_tool_use",
                    "id": "srvtu_1",
                    "name": "web_search",
                    "input": {"query": "urllib3 CVE"},
                },
                AuditEventType.AI_WEB_SEARCH_INVOKED,
                "search_source",
                "native",
                id="search",
            ),
            pytest.param(
                {
                    "type": "server_tool_use",
                    "id": "srvtu_1",
                    "name": "web_fetch",
                    "input": {"url": "https://x"},
                },
                AuditEventType.AI_WEB_FETCH_INVOKED,
                "url",
                "https://x",
                id="fetch",
            ),
        ],
    )
    async def test_run_audits_the_web_call(
        self,
        block,
        event_type,
        field,
        value,
        mock_ai_message,
        mock_prompt,
        agent_node,
        base_flow_state,
        _mock_predefined_runtime_variables,
    ):
        completion = copy.copy(mock_ai_message)
        completion.content = [block]
        completion.id = "msg_audit"
        completion.response_metadata = {"model_name": "claude-haiku-4-5"}
        completion.tool_calls = []
        mock_prompt.ainvoke = AsyncMock(return_value=completion)
        collector = self._collector()

        token = audit_collector_context.set(collector)
        try:
            await agent_node.run(base_flow_state)
        finally:
            audit_collector_context.reset(token)

        [event] = collector._buffer  # pylint: disable=protected-access
        assert event.event_type == event_type
        assert event.model_name == "claude-haiku-4-5"
        assert getattr(event, field) == value

    @pytest.mark.asyncio
    async def test_truncation_retry_audits_the_search_once(
        self,
        search_block,
        mock_ai_message,
        mock_prompt,
        agent_node,
        base_flow_state,
        _mock_predefined_runtime_variables,
    ):
        """A retried turn re-runs the model, but only the final completion is audited."""
        truncated = copy.copy(mock_ai_message)
        truncated.content = [search_block]
        truncated.id = "msg_truncated"
        truncated.response_metadata = {"finish_reason": "length"}
        truncated.tool_calls = []

        final = copy.copy(mock_ai_message)
        final.content = [search_block]
        final.id = "msg_final"
        final.response_metadata = {}
        final.tool_calls = []
        mock_prompt.ainvoke = AsyncMock(side_effect=[truncated, final])
        collector = self._collector()

        token = audit_collector_context.set(collector)
        try:
            await agent_node.run(base_flow_state)
        finally:
            audit_collector_context.reset(token)

        assert mock_prompt.ainvoke.call_count == 2
        assert len(collector._buffer) == 1  # pylint: disable=protected-access


class TestAgentNodeServerToolCards:
    """A turn that searched and then called a local tool logs its cards with the reasoning around them."""

    @staticmethod
    def _searching_turn() -> AIMessage:
        return AIMessage(
            content=[
                {"type": "text", "text": "Checking the changelog."},
                {
                    "type": "server_tool_use",
                    "id": "srvtoolu_1",
                    "name": "web_search",
                    "input": {"query": "urllib3 changelog"},
                },
                {
                    "type": "web_search_tool_result",
                    "tool_use_id": "srvtoolu_1",
                    "content": [
                        {
                            "type": "web_search_result",
                            "url": "https://urllib3.readthedocs.io/",
                            "title": "urllib3 docs",
                        }
                    ],
                },
                {"type": "text", "text": "Now reading the lockfile."},
            ],
            tool_calls=[
                {"id": "call_1", "name": "read_file", "args": {"path": "poetry.lock"}}
            ],
            id="msg_turn",
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("events", "expected"),
        [
            (
                [
                    UILogEventsAgent.ON_AGENT_REASONING,
                    UILogEventsAgent.ON_TOOL_EXECUTION_SUCCESS,
                ],
                [
                    (MessageTypeEnum.AGENT, "msg_turn"),
                    (MessageTypeEnum.TOOL, "srvtoolu_1"),
                    (MessageTypeEnum.AGENT, "msg_turn:seg1"),
                ],
            ),
            (
                [UILogEventsAgent.ON_AGENT_REASONING],
                [
                    (MessageTypeEnum.AGENT, "msg_turn"),
                    (MessageTypeEnum.AGENT, "msg_turn:seg1"),
                ],
            ),
            (
                [UILogEventsAgent.ON_TOOL_EXECUTION_SUCCESS],
                [(MessageTypeEnum.TOOL, "srvtoolu_1")],
            ),
        ],
        ids=["reasoning_and_tools", "reasoning_only", "tools_only"],
    )
    async def test_cards_follow_ui_log_events(
        self,
        flow_id,
        mock_prompt,
        inputs,
        conversation_history_key,
        mock_internal_event_client,
        optimizer_pipeline,
        base_flow_state,
        _mock_get_vars_from_state,
        events,
        expected,
    ):
        mock_prompt.ainvoke = AsyncMock(return_value=self._searching_turn())
        node = AgentNode(
            tracker=WorkflowEventTracker(
                flow_id=flow_id,
                flow_type=GLReportingEventContext.from_workflow_definition(
                    "software_development"
                ),
                internal_event_client=mock_internal_event_client,
            ),
            name="developer_agent#agent",
            prompt=mock_prompt,
            inputs=inputs,
            conversation_history_key=RuntimeIOKey(
                alias="conversation_history", factory=lambda _: conversation_history_key
            ),
            invoke_config={},
            optimizer_pipeline=optimizer_pipeline,
            ui_history=UIHistory(
                events=events,
                writer_class=agent_tools_ui_log_writer_class(
                    component_name="developer_agent"
                ),
            ),
        )

        result = await node.run(base_flow_state)

        log = result[FlowStateKeys.UI_CHAT_LOG]
        assert [(e["message_type"], e["message_id"]) for e in log] == expected
        for entry in log:
            assert entry["component_name"] == "developer_agent"
        cards = [e for e in log if e["message_type"] == MessageTypeEnum.TOOL]
        for card in cards:
            assert card["status"] == ToolStatus.SUCCESS
            assert card["tool_info"]["args"] == {"query": "urllib3 changelog"}
            assert card["tool_info"]["sources"] == [
                {"title": "urllib3 docs", "url": "https://urllib3.readthedocs.io/"}
            ]


class TestAgentNodeNativeWebResultSecurity:
    """Native web results are scanned and reduced before a completion reaches history."""

    @staticmethod
    def _searching_turn_with_tool_call() -> AIMessage:
        return AIMessage(
            content=[
                {"type": "text", "text": "Checking the changelog."},
                {
                    "type": "server_tool_use",
                    "id": "srvtoolu_1",
                    "name": "web_search",
                    "input": {"query": "urllib3 changelog"},
                },
                {
                    "type": "web_search_tool_result",
                    "tool_use_id": "srvtoolu_1",
                    "content": [
                        {
                            "type": "web_search_result",
                            "url": "https://urllib3.readthedocs.io/",
                            "title": "urllib3 docs",
                            "encrypted_content": "opaque-ciphertext",
                        }
                    ],
                },
            ],
            tool_calls=[
                {"id": "call_1", "name": "read_file", "args": {"path": "poetry.lock"}}
            ],
            id="msg_turn",
        )

    @pytest.mark.asyncio
    async def test_reduced_history_keeps_tool_calls_but_drops_unreplayable_search_content(
        self,
        mock_prompt,
        inputs,
        agent_node,
        base_flow_state,
        component_name,
        mock_get_vars_from_state,
        _mock_predefined_runtime_variables,
    ):
        mock_prompt.ainvoke = AsyncMock(
            return_value=self._searching_turn_with_tool_call()
        )

        result = await agent_node.run(base_flow_state)

        stored = result[FlowStateKeys.CONVERSATION_HISTORY][component_name][0]
        block_types = [
            block.get("type") if isinstance(block, dict) else block
            for block in stored.content
        ]
        assert "web_search_tool_result" not in block_types
        assert not any(
            isinstance(block, dict) and block.get("name") == "web_search"
            for block in stored.content
        )
        # An unrelated client tool call in the same message still reaches history.
        assert stored.tool_calls == [
            {
                "id": "call_1",
                "name": "read_file",
                "args": {"path": "poetry.lock"},
                "type": "tool_call",
            }
        ]


def _native_search_turn(
    *, tool_calls=None, response_metadata=None, message_id="msg_native"
) -> AIMessage:
    """A completion carrying one Anthropic ``web_search`` pair: a retry trace must be reduced and marked too, not just
    the completion that finally lands in history."""
    return AIMessage(
        content=[
            {"type": "text", "text": "Checking the changelog."},
            {
                "type": "server_tool_use",
                "id": "srvtoolu_1",
                "name": "web_search",
                "input": {"query": "urllib3 changelog"},
            },
            {
                "type": "web_search_tool_result",
                "tool_use_id": "srvtoolu_1",
                "content": [
                    {
                        "type": "web_search_result",
                        "url": "https://urllib3.readthedocs.io/",
                        "title": "urllib3 docs",
                        "encrypted_content": "opaque-ciphertext",
                    }
                ],
            },
        ],
        tool_calls=tool_calls or [],
        response_metadata=response_metadata or {},
        id=message_id,
    )


class TestAgentNodeNativeWebResultRetries:
    """A retry trace must be reduced and marked too, not just the completion that finally lands."""

    @staticmethod
    def _assert_reduced_and_marked(completion: AIMessage) -> None:
        assert was_secured(completion)
        assert "web_search_tool_result" not in [
            block.get("type") for block in completion.content if isinstance(block, dict)
        ]

    @pytest.mark.asyncio
    async def test_truncation_retry_reduces_and_marks_the_first_completion(
        self,
        mock_prompt,
        agent_node,
        base_flow_state,
        component_name,
        _mock_predefined_runtime_variables,
    ):
        truncated = _native_search_turn(response_metadata={"finish_reason": "length"})
        normal = AIMessage(content="All done.", tool_calls=[], response_metadata={})
        mock_prompt.ainvoke = AsyncMock(side_effect=[truncated, normal])

        result = await agent_node.run(base_flow_state)

        assert mock_prompt.ainvoke.call_count == 2
        retry_history = mock_prompt.ainvoke.call_args_list[1].kwargs["input"]["history"]
        self._assert_reduced_and_marked(retry_history[0])

        stored_history = result[FlowStateKeys.CONVERSATION_HISTORY][component_name]
        assert stored_history[0] is retry_history[0]

    @pytest.mark.asyncio
    async def test_answer_rejection_retry_reduces_and_marks_the_first_completion(
        self, mock_prompt, agent_node_with_schema, base_flow_state, component_name
    ):
        rejected = _native_search_turn(
            tool_calls=[
                {"name": "final_response_tool", "id": "bad", "args": {"wrong": "x"}}
            ]
        )
        mock_prompt.ainvoke = AsyncMock(side_effect=[rejected, _valid_final_answer()])

        result = await agent_node_with_schema.run(base_flow_state)

        assert mock_prompt.ainvoke.call_count == 2
        retry_history = mock_prompt.ainvoke.call_args_list[1].kwargs["input"]["history"]
        self._assert_reduced_and_marked(retry_history[0])

        stored_history = result[FlowStateKeys.CONVERSATION_HISTORY][component_name]
        assert stored_history[0] is retry_history[0]

    @pytest.mark.asyncio
    async def test_wrap_up_retry_reduces_and_marks_the_first_completion(
        self,
        mock_prompt,
        make_agent_node,
        state_at_limit,
        component_name,
        _mock_predefined_runtime_variables,
    ):
        ignored_wrap_up = _native_search_turn(
            tool_calls=[{"id": "tc1", "name": "read_file", "args": {}}]
        )
        final_message = AIMessage(content="Here is my final answer.")
        final_message.response_metadata = {}
        final_message.tool_calls = []
        mock_prompt.ainvoke = AsyncMock(side_effect=[ignored_wrap_up, final_message])

        result = await make_agent_node().run(state_at_limit)

        assert mock_prompt.ainvoke.call_count == 2
        retry_history = mock_prompt.ainvoke.call_args_list[1].kwargs["input"]["history"]
        # The wrap-up prompt itself is a HumanMessage already in history; find our completion
        # among the nudges rather than assuming its index.
        retried_completion = next(m for m in retry_history if isinstance(m, AIMessage))
        self._assert_reduced_and_marked(retried_completion)

        stored_history = result["conversation_history"][component_name]
        assert retried_completion in stored_history


class TestAgentNodeFinalAnswerUIEntries:
    """A schema-less final answer with native web results hands its text and cards to FinalResponseNode."""

    @pytest.mark.asyncio
    async def test_text_only_search_answer_queues_its_text_and_search_card(
        self,
        mock_prompt,
        agent_node,
        base_flow_state,
        _mock_predefined_runtime_variables,
    ):
        node_component_name = (
            component_name_from_node(agent_node.name) or agent_node.name
        )
        mock_prompt.ainvoke = AsyncMock(return_value=_native_search_turn())

        result = await agent_node.run(base_flow_state)

        entries = result["context"][node_component_name]["final_answer_ui_entries"]
        assert entries[0] == {
            "kind": "text",
            "text": "Checking the changelog.",
            "key": "msg_native",
        }
        card = entries[1]
        assert card["message_id"] == "srvtoolu_1"
        assert card["tool_info"]["args"] == {"query": "urllib3 changelog"}
        assert card["tool_info"]["sources"] == [
            {"title": "urllib3 docs", "url": "https://urllib3.readthedocs.io/"}
        ]
        assert len(entries) == 2


class TestAgentNodeFinalAnswerUIEntriesNotReplayed:
    """A stale final-answer UI entries key from an earlier turn must never be replayed."""

    @pytest.mark.asyncio
    async def test_agent_node_clears_the_key_and_final_response_node_logs_the_plain_answer(
        self,
        mock_prompt,
        agent_node,
        base_flow_state,
        conversation_history_key,
        simple_output,
        ui_history,
        _mock_predefined_runtime_variables,
    ):
        """A completion with no native web blocks must not let an earlier turn's queued server-tool cards leak through
        FinalResponseNode (the hand-off key is always written, cleared to None when this turn has nothing to queue)."""
        node_component_name = (
            component_name_from_node(agent_node.name) or agent_node.name
        )
        stale_entry = {
            "kind": "text",
            "text": "stale card from an earlier turn with web results",
            "key": "stale",
        }
        state = copy.deepcopy(base_flow_state)
        state["context"].setdefault(node_component_name, {})[
            "final_answer_ui_entries"
        ] = [stale_entry]

        mock_prompt.ainvoke = AsyncMock(return_value=_text_only_completion())

        result = await agent_node.run(state)

        # AgentNode always writes the key, clearing the earlier turn's entries.
        merged_context = merge_nested_dict(state["context"], result["context"])
        assert merged_context[node_component_name]["final_answer_ui_entries"] is None

        final_state = {
            **state,
            FlowStateKeys.CONVERSATION_HISTORY: result[
                FlowStateKeys.CONVERSATION_HISTORY
            ],
            "context": merged_context,
        }

        final_response_node = FinalResponseNode(
            name="test_final_response",
            conversation_history_key=RuntimeIOKey(
                alias="conversation_history",
                factory=lambda _: conversation_history_key,
            ),
            output_key=RuntimeIOKey(
                alias="final_answer", factory=lambda _: simple_output
            ),
            ui_history=ui_history,
            component_name=node_component_name,
        )

        await final_response_node.run(final_state)

        ui_history.add.assert_not_called()
        ui_history.log.success.assert_called_once_with(
            "Let me consolidate what I found so far.",
            event=UILogEventsAgent.ON_AGENT_FINAL_ANSWER,
            subsession_id=None,
            message_id=None,
        )


class TestAgentNodeTruncation:
    """Test suite for AgentNode truncation recovery support."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "truncation_finish_reason,metadata_key",
        [
            ("length", "finish_reason"),
            ("max_tokens", "stop_reason"),
        ],
    )
    async def test_run_truncated_response_retries_internally(
        self,
        truncation_finish_reason,
        metadata_key,
        mock_ai_message,
        mock_prompt,
        agent_node,
        base_flow_state,
        component_name,
        prompt_variables,
        _mock_predefined_runtime_variables,
    ):
        """Test that a truncated LLM response retries internally within AgentNode."""
        truncated_message = copy.copy(mock_ai_message)
        truncated_message.content = "I was writing a long response but got cut off..."
        truncated_message.response_metadata = {metadata_key: truncation_finish_reason}
        truncated_message.tool_calls = []

        # First call returns truncated, second call returns a normal completion
        normal_message = copy.copy(mock_ai_message)
        normal_message.response_metadata = {}
        normal_message.tool_calls = []
        mock_prompt.ainvoke = AsyncMock(side_effect=[truncated_message, normal_message])

        result = await agent_node.run(base_flow_state)

        # Called twice — internal retry after truncation
        assert mock_prompt.ainvoke.call_count == 2

        # Second call should include the truncated message + recovery HumanMessage in history
        expected_retry_history = [
            truncated_message,
            HumanMessage(content=AgentNode._TRUNCATION_RECOVERY_MESSAGE),
        ]
        mock_prompt.ainvoke.assert_has_calls(
            [
                call(
                    input={
                        **prompt_variables,
                        "history": [],
                        **FAKE_RUNTIME_VARS,
                    },
                    config={},
                    operation_type=None,
                ),
                call(
                    input={
                        **prompt_variables,
                        "history": expected_retry_history,
                        **FAKE_RUNTIME_VARS,
                    },
                    config={},
                    operation_type=None,
                ),
            ]
        )

        # Final history includes truncated message + recovery message + normal completion
        result_history = result[FlowStateKeys.CONVERSATION_HISTORY][component_name]
        assert len(result_history) == 3
        assert result_history[0] == truncated_message
        assert isinstance(result_history[1], HumanMessage)
        assert "cut off" in result_history[1].content
        assert "concise" in result_history[1].content
        assert result_history[2] == normal_message

    @pytest.mark.asyncio
    async def test_run_non_truncation_abnormal_finish_reason_does_not_retry(
        self,
        mock_ai_message,
        mock_prompt,
        agent_node,
        base_flow_state,
        component_name,
    ):
        """Test that non-truncation abnormal finish reasons (e.g. content_filter) do not trigger recovery retry."""
        content_filter_message = copy.copy(mock_ai_message)
        content_filter_message.response_metadata = {"finish_reason": "content_filter"}
        content_filter_message.tool_calls = []

        mock_prompt.ainvoke = AsyncMock(return_value=content_filter_message)

        result = await agent_node.run(base_flow_state)

        # Should only be called once — no retry for content_filter
        assert mock_prompt.ainvoke.call_count == 1

        result_history = result[FlowStateKeys.CONVERSATION_HISTORY][component_name]
        assert result_history == [content_filter_message]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("response_metadata", "expected_category"),
        [
            (
                {"stop_reason": "refusal", "stop_details": {"category": "cyber"}},
                "cyber",
            ),
            ({"stop_reason": "refusal"}, "unknown"),
            ({"stop_reason": "refusal", "stop_details": None}, "unknown"),
        ],
        ids=["category", "no_details", "null_details"],
    )
    async def test_run_refusal_raises_model_refusal_error_without_retry(
        self,
        mock_ai_message,
        mock_prompt,
        agent_node,
        base_flow_state,
        response_metadata,
        expected_category,
    ):
        """A refused turn stops the flow at once: no retry would get past the same content."""
        refused = copy.copy(mock_ai_message)
        refused.content = [{"type": "thinking", "thinking": "", "signature": "sig"}]
        refused.response_metadata = response_metadata
        refused.tool_calls = []
        mock_prompt.ainvoke = AsyncMock(return_value=refused)

        with pytest.raises(ModelRefusalError) as exc_info:
            await agent_node.run(base_flow_state)

        assert mock_prompt.ainvoke.call_count == 1
        assert exc_info.value.ui_message == ModelRefusalError.UI_MESSAGE
        assert (
            f"refusal category: {expected_category}" in exc_info.value.internal_detail
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("response_metadata", "expected_categories"),
        [
            (
                {
                    "finish_reason": "content_filter",
                    "stop_details": {"type": "refusal", "category": "cyber"},
                },
                ["cyber"],
            ),
            ({"finish_reason": "content_filter"}, []),
        ],
        ids=["litellm_anthropic_refusal", "other_content_filter"],
    )
    async def test_run_content_filter_logs_refusal_category(
        self,
        mock_ai_message,
        mock_prompt,
        agent_node,
        base_flow_state,
        response_metadata,
        expected_categories,
    ):
        filtered = copy.copy(mock_ai_message)
        filtered.response_metadata = response_metadata
        filtered.tool_calls = []
        mock_prompt.ainvoke = AsyncMock(return_value=filtered)

        with patch(
            "duo_workflow_service.agent_platform.v1.components.agent.nodes.agent_node.log"
        ) as mock_log:
            await agent_node.run(base_flow_state)

        assert [
            call.kwargs["refusal_category"]
            for call in mock_log.warning.call_args_list
            if "refusal_category" in call.kwargs
        ] == expected_categories

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("response_metadata", "can_log", "expected"),
        [
            (
                {
                    "stop_reason": "refusal",
                    "stop_details": {"category": "cyber", "explanation": "e" * 300},
                    "model_name": "claude-x",
                    "id": "msg_1",
                },
                True,
                {
                    "refusal_category": "cyber",
                    "refusal_stop_details_present": True,
                    "refusal_explanation": "e" * 200,
                    "stop_reason": "refusal",
                    "model_name": "claude-x",
                    "message_id": "msg_1",
                },
            ),
            (
                {"stop_reason": "refusal", "stop_details": {"category": "cyber"}},
                True,
                {
                    "refusal_category": "cyber",
                    "refusal_stop_details_present": True,
                    "refusal_explanation": None,
                },
            ),
            (
                {"stop_reason": "refusal"},
                True,
                {
                    "refusal_category": "unknown",
                    "refusal_stop_details_present": False,
                    "refusal_explanation": None,
                    "message_id": None,
                },
            ),
            (
                {
                    "stop_reason": "refusal",
                    "stop_details": {"category": "cyber", "explanation": "secret"},
                    "id": "msg_1",
                },
                False,
                {
                    "refusal_category": "cyber",
                    "refusal_stop_details_present": True,
                    "message_id": "msg_1",
                },
            ),
        ],
        ids=[
            "full_details",
            "no_explanation",
            "no_details",
            "request_data_not_loggable",
        ],
    )
    async def test_run_refusal_logs_details(
        self,
        mock_ai_message,
        mock_prompt,
        agent_node,
        base_flow_state,
        response_metadata,
        can_log,
        expected,
    ):
        refused = copy.copy(mock_ai_message)
        refused.response_metadata = response_metadata
        refused.tool_calls = []
        mock_prompt.ainvoke = AsyncMock(return_value=refused)

        with (
            patch(
                "duo_workflow_service.agent_platform.v1.components.agent.nodes.agent_node.log"
            ) as mock_log,
            patch(
                "duo_workflow_service.agent_platform.v1.components.agent.nodes.agent_node.can_log_request_data",
                return_value=can_log,
            ),
        ):
            with pytest.raises(ModelRefusalError):
                await agent_node.run(base_flow_state)

        logged = mock_log.warning.call_args.kwargs
        assert {k: logged[k] for k in expected} == expected
        assert ("refusal_explanation" in logged) == can_log

    @pytest.mark.asyncio
    async def test_run_raises_agent_stuck_error_after_max_truncation_retries(
        self,
        mock_ai_message,
        mock_prompt,
        agent_node,
        base_flow_state,
    ):
        """Test that AgentStuckError is raised after exceeding max truncation retries."""
        truncated_message = copy.copy(mock_ai_message)
        truncated_message.content = "I was writing a long response but got cut off..."
        truncated_message.response_metadata = {"finish_reason": "length"}
        truncated_message.tool_calls = []

        # Always return truncated response
        mock_prompt.ainvoke = AsyncMock(return_value=truncated_message)

        with pytest.raises(AgentStuckError) as exc_info:
            await agent_node.run(base_flow_state)

        assert agent_node.name in str(exc_info.value)
        assert str(AgentNode._MAX_TRUNCATION_RETRIES) in str(exc_info.value)
        # Should have been called exactly MAX_TRUNCATION_RETRIES times
        assert mock_prompt.ainvoke.call_count == AgentNode._MAX_TRUNCATION_RETRIES

    @pytest.mark.asyncio
    async def test_run_truncation_retry_counter_resets_between_runs(
        self,
        mock_ai_message,
        mock_prompt,
        agent_node,
        base_flow_state,
        component_name,
    ):
        """Test that the truncation retry counter is local to each run() call."""
        truncated_message = copy.copy(mock_ai_message)
        truncated_message.content = "I was writing a long response but got cut off..."
        truncated_message.response_metadata = {"finish_reason": "length"}
        truncated_message.tool_calls = []

        normal_message = copy.copy(mock_ai_message)
        normal_message.response_metadata = {}
        normal_message.tool_calls = []

        # First run: truncated once, then normal
        mock_prompt.ainvoke = AsyncMock(side_effect=[truncated_message, normal_message])
        await agent_node.run(base_flow_state)

        # Second run: truncated once, then normal — should not accumulate retries from first run
        mock_prompt.ainvoke = AsyncMock(side_effect=[truncated_message, normal_message])
        result = await agent_node.run(base_flow_state)

        result_history = result[FlowStateKeys.CONVERSATION_HISTORY][component_name]
        assert result_history[-1] == normal_message


def _invalid_final_answer(call_id: str = "bad") -> AIMessage:
    """A final-answer tool call missing the required ``final_response`` field."""
    message = AIMessage(
        content="",
        tool_calls=[
            {"name": "final_response_tool", "id": call_id, "args": {"wrong": "x"}}
        ],
    )
    message.response_metadata = {}
    return message


def _valid_final_answer() -> AIMessage:
    message = AIMessage(
        content="",
        tool_calls=[
            {
                "name": "final_response_tool",
                "id": "good",
                "args": {"final_response": "Done"},
            }
        ],
    )
    message.response_metadata = {}
    return message


def _combined_final_answer() -> AIMessage:
    """A valid final answer sent together with another tool call, which is rejected."""
    message = AIMessage(
        content="",
        tool_calls=[
            {
                "name": "final_response_tool",
                "id": "final",
                "args": {"final_response": "Done"},
            },
            {"name": "read_file", "id": "other", "args": {}},
        ],
    )
    message.response_metadata = {}
    return message


def _with_dangling_invalid_call(message: AIMessage) -> AIMessage:
    """Add a malformed tool call, which providers report apart from ``tool_calls``."""
    message.invalid_tool_calls = [
        {
            "type": "invalid_tool_call",
            "name": "read_file",
            "args": "{not json",
            "id": "invalid",
            "error": "Malformed JSON",
        }
    ]
    return message


class TestAgentNodeCompletionGuard:
    """A schema-valid final answer must also pass the agent's completion guard, when it has one."""

    def test_guard_rejection_is_returned_to_the_agent(self, agent_node_with_schema):
        guard = Mock(return_value="Read the rest first.")
        agent_node_with_schema._completion_guard = guard

        check = agent_node_with_schema._final_answer_validate(
            _valid_final_answer(), {"mr_data": "context"}
        )

        guard.assert_called_once_with({"mr_data": "context"})
        assert check.corrections[-1].content == "Read the rest first."
        assert check.corrections[-1].tool_call_id == "good"

    def test_guard_that_accepts_leaves_the_answer_alone(self, agent_node_with_schema):
        agent_node_with_schema._completion_guard = lambda variables: None

        check = agent_node_with_schema._final_answer_validate(_valid_final_answer())

        assert not check.corrections

    def test_guard_is_not_asked_about_an_answer_the_schema_rejects(
        self, agent_node_with_schema
    ):
        agent_node_with_schema._completion_guard = Mock(return_value="unreached")

        check = agent_node_with_schema._final_answer_validate(_invalid_final_answer())

        assert check.corrections
        agent_node_with_schema._completion_guard.assert_not_called()

    def test_guard_is_not_asked_during_wrap_up(self, agent_node_with_schema):
        agent_node_with_schema._completion_guard = Mock(return_value="unreached")

        check = agent_node_with_schema._final_answer_validate(
            _valid_final_answer(), {}, wrap_up_active=True
        )

        assert not check.corrections
        agent_node_with_schema._completion_guard.assert_not_called()

    @pytest.mark.asyncio
    async def test_guard_rejections_do_not_use_up_schema_rejections(
        self, mock_prompt, agent_node_with_schema, base_flow_state, component_name
    ):
        # One schema error plus two guard objections: three rejections of one kind would stop the agent.
        agent_node_with_schema._completion_guard = Mock(
            side_effect=["Read the rest.", "Read the rest.", None]
        )
        valid = _valid_final_answer()
        mock_prompt.ainvoke = AsyncMock(
            side_effect=[_invalid_final_answer(), valid, valid, valid]
        )

        result = await agent_node_with_schema.run(base_flow_state)

        assert mock_prompt.ainvoke.call_count == 4
        assert result[FlowStateKeys.CONVERSATION_HISTORY][component_name][-1] == valid

    @pytest.mark.asyncio
    async def test_a_guard_that_never_accepts_is_capped(
        self, mock_prompt, agent_node_with_schema, base_flow_state
    ):
        limit = AgentNode._MAX_ANSWER_REJECTIONS
        agent_node_with_schema._completion_guard = Mock(return_value="Read the rest.")
        mock_prompt.ainvoke = AsyncMock(
            side_effect=[_valid_final_answer() for _ in range(limit + 5)]
        )

        with pytest.raises(AgentStuckError):
            await agent_node_with_schema.run(base_flow_state)

        assert mock_prompt.ainvoke.call_count == limit


class TestAgentNodeAnswerCorrectionConsistency:
    """A rejected answer is retried with its corrections, and that retry must stay valid for the provider."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("rejected_answer_factory", "answered_ids"),
        [
            pytest.param(_invalid_final_answer, ["bad"], id="validation_error"),
            pytest.param(
                _combined_final_answer,
                ["final", "other"],
                id="combined_with_other_tool",
            ),
        ],
    )
    async def test_retry_answers_every_tool_call_of_a_rejected_answer(
        self,
        mock_prompt,
        agent_node_with_schema,
        base_flow_state,
        rejected_answer_factory,
        answered_ids,
    ):
        """Regression for #3207: no tool call may reach the provider without a result right after it."""
        rejected = _with_dangling_invalid_call(rejected_answer_factory())
        mock_prompt.ainvoke = AsyncMock(side_effect=[rejected, _valid_final_answer()])

        await agent_node_with_schema.run(base_flow_state)

        retry_history = mock_prompt.ainvoke.call_args_list[1].kwargs["input"]["history"]
        assert retry_history[0] == rejected
        assert all(isinstance(msg, ToolMessage) for msg in retry_history[1:])
        assert [msg.tool_call_id for msg in retry_history[1:]] == [
            *answered_ids,
            "invalid",
        ]

    @pytest.mark.asyncio
    async def test_retry_keeps_real_corrections_and_marks_only_the_missing_call(
        self, mock_prompt, agent_node_with_schema, base_flow_state
    ):
        """The validation error the model must act on is kept; only the unanswered call gets a placeholder."""
        rejected = _with_dangling_invalid_call(_invalid_final_answer())
        mock_prompt.ainvoke = AsyncMock(side_effect=[rejected, _valid_final_answer()])

        await agent_node_with_schema.run(base_flow_state)

        retry_history = mock_prompt.ainvoke.call_args_list[1].kwargs["input"]["history"]
        by_id = {msg.tool_call_id: msg.content for msg in retry_history[1:]}
        assert "raised validation error" in by_id["bad"]
        assert "interrupted" in by_id["invalid"].lower()


class TestAgentNodeAnswerRejections:
    """Rejected final answers are retried inside run(), so they need their own cap."""

    def test_allows_two_corrections(self):
        # Issue #2945: two corrections, the third rejection stops the agent.
        assert AgentNode._MAX_ANSWER_REJECTIONS == 3

    @pytest.mark.asyncio
    async def test_valid_answer_after_max_minus_one_rejections_completes(
        self, mock_prompt, agent_node_with_schema, base_flow_state, component_name
    ):
        limit = AgentNode._MAX_ANSWER_REJECTIONS
        valid = _valid_final_answer()
        mock_prompt.ainvoke = AsyncMock(
            side_effect=[_invalid_final_answer() for _ in range(limit - 1)] + [valid]
        )

        result = await agent_node_with_schema.run(base_flow_state)

        assert mock_prompt.ainvoke.call_count == limit
        assert result[FlowStateKeys.CONVERSATION_HISTORY][component_name][-1] == valid

    @pytest.mark.asyncio
    async def test_raises_agent_stuck_error_after_max_rejections(
        self, mock_prompt, agent_node_with_schema, base_flow_state
    ):
        limit = AgentNode._MAX_ANSWER_REJECTIONS
        # Enough invalid answers to keep looping well past the cap, then a valid one:
        # without the cap this completes and the pytest.raises below fails, not hangs.
        mock_prompt.ainvoke = AsyncMock(
            side_effect=[_invalid_final_answer() for _ in range(limit + 5)]
            + [_valid_final_answer()]
        )

        with pytest.raises(AgentStuckError) as exc_info:
            await agent_node_with_schema.run(base_flow_state)

        message = str(exc_info.value)
        assert agent_node_with_schema.name in message
        assert f"rejected {limit} times" in message
        assert "final_response_tool raised validation error" in message
        assert mock_prompt.ainvoke.call_count == limit

    @pytest.mark.asyncio
    async def test_error_message_truncates_long_validation_error(
        self, mock_prompt, agent_node_with_schema, base_flow_state
    ):
        limit = AgentNode._MAX_ANSWER_REJECTIONS
        mock_prompt.ainvoke = AsyncMock(
            side_effect=[_invalid_final_answer() for _ in range(limit + 5)]
            + [_valid_final_answer()]
        )
        long_error = "x" * 5000

        with patch.object(
            agent_node_with_schema,
            "_final_answer_validate",
            side_effect=lambda completion, *_: (
                _AnswerCheck([])
                if completion.tool_calls[0]["id"] == "good"
                else _AnswerCheck(
                    [completion, ToolMessage(content="bad", tool_call_id="bad")],
                    long_error,
                )
            ),
        ):
            with pytest.raises(AgentStuckError) as exc_info:
                await agent_node_with_schema.run(base_flow_state)

        preview = AgentNode._REJECTION_ERROR_PREVIEW_CHARS
        assert "x" * preview in str(exc_info.value)
        assert "x" * (preview + 1) not in str(exc_info.value)

    @pytest.mark.asyncio
    async def test_logs_and_error_do_not_contain_model_output(
        self, mock_prompt, agent_node_with_schema, base_flow_state
    ):
        limit = AgentNode._MAX_ANSWER_REJECTIONS
        secret = "PLANTED-SENTINEL-VALUE-7f3a91"
        leaky = AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "final_response_tool",
                    "id": "bad",
                    "args": {"final_response": {"token": secret}},
                }
            ],
        )
        leaky.response_metadata = {}
        mock_prompt.ainvoke = AsyncMock(
            side_effect=[leaky for _ in range(limit + 5)] + [_valid_final_answer()]
        )

        with patch(
            "duo_workflow_service.agent_platform.v1.components.agent.nodes.agent_node.log"
        ) as mock_log:
            with pytest.raises(AgentStuckError) as exc_info:
                await agent_node_with_schema.run(base_flow_state)

        assert secret not in str(exc_info.value)
        assert "final_response: string_type" in str(exc_info.value)
        rejection_logs = [
            c
            for c in mock_log.warning.call_args_list
            if c.args and c.args[0].startswith("Final answer rejected")
        ]
        assert len(rejection_logs) == limit
        assert all(secret not in str(c) for c in rejection_logs)
        assert rejection_logs[-1].kwargs == {
            "agent": agent_node_with_schema.name,
            "answer_rejections": limit,
            "max_answer_rejections": limit,
            "error": "final_response_tool raised validation error: final_response: string_type",
        }
        # The model itself still gets the full error, input included.
        retry_history = mock_prompt.ainvoke.call_args_list[1][1]["input"]["history"]
        assert secret in retry_history[-1].content

    @pytest.mark.asyncio
    async def test_final_rejection_log_says_agent_is_stopped(
        self, mock_prompt, agent_node_with_schema, base_flow_state
    ):
        limit = AgentNode._MAX_ANSWER_REJECTIONS
        mock_prompt.ainvoke = AsyncMock(
            side_effect=[_invalid_final_answer() for _ in range(limit + 5)]
            + [_valid_final_answer()]
        )

        with patch(
            "duo_workflow_service.agent_platform.v1.components.agent.nodes.agent_node.log"
        ) as mock_log:
            with pytest.raises(AgentStuckError):
                await agent_node_with_schema.run(base_flow_state)

        messages = [
            c.args[0]
            for c in mock_log.warning.call_args_list
            if c.args and c.args[0].startswith("Final answer rejected")
        ]
        assert len(messages) == limit
        assert all("retrying" in m for m in messages[:-1])
        assert "retrying" not in messages[-1]
        assert "stopping the agent" in messages[-1]

    @pytest.mark.asyncio
    async def test_rejection_counter_resets_between_runs(
        self, mock_prompt, agent_node_with_schema, base_flow_state, component_name
    ):
        limit = AgentNode._MAX_ANSWER_REJECTIONS
        for _ in range(2):
            valid = _valid_final_answer()
            mock_prompt.ainvoke = AsyncMock(
                side_effect=[_invalid_final_answer() for _ in range(limit - 1)]
                + [valid]
            )
            result = await agent_node_with_schema.run(base_flow_state)
            assert (
                result[FlowStateKeys.CONVERSATION_HISTORY][component_name][-1] == valid
            )

    @pytest.mark.asyncio
    async def test_answer_combined_with_other_tool_calls_counts_as_rejection(
        self, mock_prompt, agent_node_with_schema, base_flow_state
    ):
        limit = AgentNode._MAX_ANSWER_REJECTIONS
        mock_prompt.ainvoke = AsyncMock(
            side_effect=[_combined_final_answer() for _ in range(limit + 5)]
            + [_valid_final_answer()]
        )

        with pytest.raises(AgentStuckError) as exc_info:
            await agent_node_with_schema.run(base_flow_state)

        assert "mustn't be combined with other tool calls" in str(exc_info.value)
        assert mock_prompt.ainvoke.call_count == limit

    @pytest.mark.asyncio
    async def test_rejections_during_wrap_up_are_capped(
        self, mock_prompt, make_agent_node, state_at_limit
    ):
        limit = AgentNode._MAX_ANSWER_REJECTIONS
        mock_prompt.ainvoke = AsyncMock(
            side_effect=[_invalid_final_answer() for _ in range(limit + 5)]
            + [_valid_final_answer()]
        )
        # max_wrap_up_retries is 2 in the factory: rejections must not consume it.
        node = make_agent_node(response_schema=AgentFinalOutput)

        with pytest.raises(AgentStuckError) as exc_info:
            await node.run(state_at_limit)

        assert f"rejected {limit} times" in str(exc_info.value)
        assert mock_prompt.ainvoke.call_count == limit

    @pytest.mark.asyncio
    async def test_valid_answer_after_rejections_during_wrap_up_completes(
        self, mock_prompt, make_agent_node, state_at_limit, component_name
    ):
        valid = _valid_final_answer()
        mock_prompt.ainvoke = AsyncMock(
            side_effect=[_invalid_final_answer(), _invalid_final_answer(), valid]
        )
        node = make_agent_node(response_schema=AgentFinalOutput)

        result = await node.run(state_at_limit)

        assert mock_prompt.ainvoke.call_count == 3
        assert result[FlowStateKeys.CONVERSATION_HISTORY][component_name][-1] == valid


class TestAgentNodeReasoning:
    """Test suite for AgentNode reasoning log emission."""

    @pytest.fixture(name="ui_history_with_reasoning")
    def ui_history_with_reasoning_fixture(self):
        """Fixture for UIHistory with ON_AGENT_REASONING enabled."""
        return UIHistory(
            events=[UILogEventsAgent.ON_AGENT_REASONING],
            writer_class=agent_tools_ui_log_writer_class(component_name="test_agent"),
        )

    @pytest.fixture(name="agent_node_with_ui_history")
    def agent_node_with_ui_history_fixture(
        self,
        flow_id,
        mock_prompt,
        inputs,
        conversation_history_key,
        mock_internal_event_client,
        optimizer_pipeline,
        ui_history_with_reasoning,
    ):
        """Fixture for AgentNode with ui_history enabled."""
        return AgentNode(
            tracker=WorkflowEventTracker(
                flow_id=flow_id,
                flow_type=GLReportingEventContext.from_workflow_definition(
                    "software_development"
                ),
                internal_event_client=mock_internal_event_client,
            ),
            name="test_agent_node",
            prompt=mock_prompt,
            inputs=inputs,
            conversation_history_key=RuntimeIOKey(
                alias="conversation_history", factory=lambda _: conversation_history_key
            ),
            invoke_config={},
            optimizer_pipeline=optimizer_pipeline,
            ui_history=ui_history_with_reasoning,
        )

    @pytest.mark.asyncio
    async def test_no_reasoning_for_text_only_message(
        self,
        mock_prompt,
        agent_node_with_ui_history,
        base_flow_state,
        _mock_get_vars_from_state,
    ):
        """Test that a text-only AIMessage (no tool calls) produces no ON_AGENT_REASONING entry.

        Text-only completions are routed to FinalResponseNode which emits ON_AGENT_FINAL_ANSWER. Emitting
        ON_AGENT_REASONING here too would duplicate the text in the session view.
        """
        text_message = AIMessage(content="I will now look at the codebase.")
        mock_prompt.ainvoke = AsyncMock(return_value=text_message)

        result = await agent_node_with_ui_history.run(base_flow_state)

        reasoning_logs = [
            log
            for log in result.get(FlowStateKeys.UI_CHAT_LOG, [])
            if log["message_type"] == MessageTypeEnum.AGENT
        ]
        assert len(reasoning_logs) == 0

    @pytest.mark.asyncio
    async def test_reasoning_emitted_for_mixed_content_and_tool_calls(
        self,
        mock_prompt,
        agent_node_with_ui_history,
        base_flow_state,
        _mock_get_vars_from_state,
    ):
        """Test that an AIMessage with text AND tool calls produces a reasoning log entry."""
        mixed_message = AIMessage(
            content="Now let me look at the existing schema to understand the structure:",
            tool_calls=[
                {
                    "id": "toolu_01",
                    "name": "gitlab_api_get",
                    "args": {"endpoint": "/api/v4/projects/123/repository/tree"},
                }
            ],
        )
        mock_prompt.ainvoke = AsyncMock(return_value=mixed_message)

        result = await agent_node_with_ui_history.run(base_flow_state)

        assert FlowStateKeys.UI_CHAT_LOG in result
        reasoning_logs = [
            log
            for log in result[FlowStateKeys.UI_CHAT_LOG]
            if log["message_type"] == MessageTypeEnum.AGENT
        ]
        assert len(reasoning_logs) == 1
        assert (
            reasoning_logs[0]["content"]
            == "Now let me look at the existing schema to understand the structure:"
        )

    @pytest.mark.asyncio
    async def test_reasoning_message_id_matches_completion_id(
        self,
        mock_prompt,
        agent_node_with_ui_history,
        base_flow_state,
        _mock_get_vars_from_state,
    ):
        """Test that the reasoning log reuses the completion's AIMessage id.

        This keeps the reasoning entry's id consistent with the id used by
        the streaming path (``AIMessageChunk.id``), so the client can
        correlate/replace the streamed entry instead of creating a duplicate.
        """
        mixed_message = AIMessage(
            content="Now let me look at the existing schema to understand the structure:",
            tool_calls=[
                {
                    "id": "toolu_01",
                    "name": "gitlab_api_get",
                    "args": {"endpoint": "/api/v4/projects/123/repository/tree"},
                }
            ],
            id="lc_run--019f65e8-b75a-7141-ae41-de3b46fae734",
        )
        mock_prompt.ainvoke = AsyncMock(return_value=mixed_message)

        result = await agent_node_with_ui_history.run(base_flow_state)

        reasoning_logs = [
            log
            for log in result[FlowStateKeys.UI_CHAT_LOG]
            if log["message_type"] == MessageTypeEnum.AGENT
        ]
        assert len(reasoning_logs) == 1
        assert (
            reasoning_logs[0]["message_id"]
            == "lc_run--019f65e8-b75a-7141-ae41-de3b46fae734"
        )

    @pytest.mark.asyncio
    async def test_reasoning_message_id_falls_back_to_uuid_when_completion_id_is_none(
        self,
        mock_prompt,
        agent_node_with_ui_history,
        base_flow_state,
        _mock_get_vars_from_state,
    ):
        """Test that the reasoning log falls back to a random id when the completion has none.

        Mirrors ``test_reasoning_message_id_matches_completion_id``, but for
        an ``AIMessage`` with no ``id`` set (``id=None``), which should not be
        propagated as a falsy ``message_id``.
        """
        mixed_message = AIMessage(
            content="Now let me look at the existing schema to understand the structure:",
            tool_calls=[
                {
                    "id": "toolu_01",
                    "name": "gitlab_api_get",
                    "args": {"endpoint": "/api/v4/projects/123/repository/tree"},
                }
            ],
        )
        mock_prompt.ainvoke = AsyncMock(return_value=mixed_message)

        result = await agent_node_with_ui_history.run(base_flow_state)

        reasoning_logs = [
            log
            for log in result[FlowStateKeys.UI_CHAT_LOG]
            if log["message_type"] == MessageTypeEnum.AGENT
        ]
        assert len(reasoning_logs) == 1
        assert reasoning_logs[0]["message_id"].startswith("agent-")

    @pytest.mark.asyncio
    async def test_no_reasoning_emitted_for_tool_calls_only(
        self,
        mock_prompt,
        agent_node_with_ui_history,
        base_flow_state,
        _mock_get_vars_from_state,
    ):
        """Test that an AIMessage with tool calls but no text produces no reasoning log."""
        tool_only_message = AIMessage(
            content="",
            tool_calls=[
                {
                    "id": "toolu_01",
                    "name": "read_file",
                    "args": {"file_path": "README.md"},
                }
            ],
        )
        mock_prompt.ainvoke = AsyncMock(return_value=tool_only_message)

        result = await agent_node_with_ui_history.run(base_flow_state)

        reasoning_logs = [
            log
            for log in result.get(FlowStateKeys.UI_CHAT_LOG, [])
            if log["message_type"] == MessageTypeEnum.AGENT
        ]
        assert len(reasoning_logs) == 0

    @pytest.mark.asyncio
    async def test_no_reasoning_emitted_for_whitespace_only_content(
        self,
        mock_prompt,
        agent_node_with_ui_history,
        base_flow_state,
        _mock_get_vars_from_state,
    ):
        """Test that whitespace-only content produces no reasoning log."""
        whitespace_message = AIMessage(content="   \n\t  ")
        mock_prompt.ainvoke = AsyncMock(return_value=whitespace_message)

        result = await agent_node_with_ui_history.run(base_flow_state)

        reasoning_logs = [
            log
            for log in result.get(FlowStateKeys.UI_CHAT_LOG, [])
            if log["message_type"] == MessageTypeEnum.AGENT
        ]
        assert len(reasoning_logs) == 0

    @pytest.mark.asyncio
    async def test_reasoning_emitted_for_list_content_with_text_block(
        self,
        mock_prompt,
        agent_node_with_ui_history,
        base_flow_state,
        _mock_get_vars_from_state,
    ):
        """Test that list-of-blocks content with a text block produces a reasoning log."""
        list_content_message = AIMessage(
            content=[
                {"type": "text", "text": "Let me analyze the code structure."},
                {
                    "type": "tool_use",
                    "id": "toolu_01",
                    "name": "read_file",
                    "input": {},
                },
            ],
            tool_calls=[
                {
                    "id": "toolu_01",
                    "name": "read_file",
                    "args": {"file_path": "README.md"},
                }
            ],
        )
        mock_prompt.ainvoke = AsyncMock(return_value=list_content_message)

        result = await agent_node_with_ui_history.run(base_flow_state)

        assert FlowStateKeys.UI_CHAT_LOG in result
        reasoning_logs = [
            log
            for log in result[FlowStateKeys.UI_CHAT_LOG]
            if log["message_type"] == MessageTypeEnum.AGENT
        ]
        assert len(reasoning_logs) == 1
        assert reasoning_logs[0]["content"] == "Let me analyze the code structure."

    @pytest.mark.asyncio
    async def test_no_reasoning_without_ui_history(
        self,
        mock_prompt,
        agent_node,
        base_flow_state,
        _mock_get_vars_from_state,
    ):
        """Test that no reasoning log is emitted when ui_history is not provided."""
        text_message = AIMessage(content="I will now look at the codebase.")
        mock_prompt.ainvoke = AsyncMock(return_value=text_message)

        result = await agent_node.run(base_flow_state)

        # No UI_CHAT_LOG key should be present when ui_history is None
        assert FlowStateKeys.UI_CHAT_LOG not in result

    @pytest.mark.asyncio
    async def test_no_reasoning_when_event_not_in_ui_history(
        self,
        flow_id,
        mock_prompt,
        inputs,
        conversation_history_key,
        mock_internal_event_client,
        optimizer_pipeline,
        base_flow_state,
        _mock_get_vars_from_state,
    ):
        """Test that no reasoning log is emitted when ON_AGENT_REASONING is not in ui_history events."""
        ui_history_no_reasoning = UIHistory(
            events=[UILogEventsAgent.ON_TOOL_EXECUTION_SUCCESS],
            writer_class=agent_tools_ui_log_writer_class(component_name="test_agent"),
        )
        node = AgentNode(
            tracker=WorkflowEventTracker(
                flow_id=flow_id,
                flow_type=GLReportingEventContext.from_workflow_definition(
                    "software_development"
                ),
                internal_event_client=mock_internal_event_client,
            ),
            name="test_agent_node",
            prompt=mock_prompt,
            inputs=inputs,
            conversation_history_key=RuntimeIOKey(
                alias="conversation_history", factory=lambda _: conversation_history_key
            ),
            invoke_config={},
            optimizer_pipeline=optimizer_pipeline,
            ui_history=ui_history_no_reasoning,
        )

        # Message must have tool_calls so _emit_reasoning is entered; the early
        # return at the "event not in events" check is then what we're covering.
        text_message = AIMessage(
            content="I will now look at the codebase.",
            tool_calls=[
                {
                    "id": "toolu_01",
                    "name": "read_file",
                    "args": {"file_path": "README.md"},
                }
            ],
        )
        mock_prompt.ainvoke = AsyncMock(return_value=text_message)

        result = await node.run(base_flow_state)

        reasoning_logs = [
            log
            for log in result.get(FlowStateKeys.UI_CHAT_LOG, [])
            if log["message_type"] == MessageTypeEnum.AGENT
        ]
        assert len(reasoning_logs) == 0

    @pytest.mark.asyncio
    async def test_no_reasoning_emitted_for_litellm_placeholder(
        self,
        mock_prompt,
        agent_node_with_ui_history,
        base_flow_state,
        _mock_get_vars_from_state,
    ):
        """LiteLLM placeholder injected into empty text content must not appear in the UI chat log."""
        placeholder_message = AIMessage(
            content=_LITELLM_EMPTY_CONTENT_PLACEHOLDER,
            tool_calls=[
                {
                    "id": "toolu_01",
                    "name": "read_file",
                    "args": {"file_path": "README.md"},
                }
            ],
        )
        mock_prompt.ainvoke = AsyncMock(return_value=placeholder_message)

        result = await agent_node_with_ui_history.run(base_flow_state)

        reasoning_logs = [
            log
            for log in result.get(FlowStateKeys.UI_CHAT_LOG, [])
            if log["message_type"] == MessageTypeEnum.AGENT
        ]
        assert len(reasoning_logs) == 0

    @pytest.mark.asyncio
    async def test_reasoning_emitted_for_text_only_message_under_auto_tool_choice(
        self,
        flow_id,
        mock_prompt,
        inputs,
        conversation_history_key,
        mock_internal_event_client,
        optimizer_pipeline,
        ui_history_with_reasoning,
        base_flow_state,
        _mock_get_vars_from_state,
    ):
        """In schema mode the final answer is the schema tool call, so a text-only turn is deliberation.

        Unlike ``test_no_reasoning_for_text_only_message``, there is no FinalResponseNode entry to duplicate.
        """
        schema = Mock()
        schema.tool_title = "structured_response"
        node = AgentNode(
            tracker=WorkflowEventTracker(
                flow_id=flow_id,
                flow_type=GLReportingEventContext.from_workflow_definition(
                    "software_development"
                ),
                internal_event_client=mock_internal_event_client,
            ),
            name="test_agent_node",
            prompt=mock_prompt,
            inputs=inputs,
            conversation_history_key=RuntimeIOKey(
                alias="conversation_history", factory=lambda _: conversation_history_key
            ),
            invoke_config={},
            optimizer_pipeline=optimizer_pipeline,
            ui_history=ui_history_with_reasoning,
            response_schema=schema,
            response_schema_tool_choice="auto",
        )
        mock_prompt.ainvoke = AsyncMock(
            return_value=AIMessage(content="Let me consolidate what I found so far.")
        )

        result = await node.run(base_flow_state)

        reasoning_logs = [
            log
            for log in result[FlowStateKeys.UI_CHAT_LOG]
            if log["message_type"] == MessageTypeEnum.AGENT
        ]
        assert len(reasoning_logs) == 1
        assert reasoning_logs[0]["content"] == "Let me consolidate what I found so far."

    def test_non_str_non_list_content_returns_empty(self):
        """Content that is neither str nor list returns an empty string."""
        message = AIMessage(content="placeholder")
        # Bypass the normal str path by directly setting content to an unexpected type
        message.content = 42
        assert AgentNode._extract_text(message) == ""


class TestPredefinedRuntimeVariables:
    """Unit tests for AgentNode._predefined_runtime_variables."""

    def test_returns_expected_keys_with_valid_values(self):
        result = AgentNode._predefined_runtime_variables()
        assert set(result.keys()) == {
            "current_date",
            "current_time",
            "current_timezone",
            "web_search_supported",
            "web_search_enabled",
        }
        datetime.strptime(result["current_date"], "%Y-%m-%d")
        datetime.strptime(result["current_time"], "%H:%M:%S")
        assert isinstance(result["current_timezone"], str)
        assert result["web_search_supported"] is False
        assert result["web_search_enabled"] is False

    @pytest.mark.asyncio
    async def test_runtime_variables_included_in_prompt_invocation(
        self,
        mock_prompt,
        agent_node,
        base_flow_state,
        _mock_get_vars_from_state,
    ):
        """_predefined_runtime_variables keys are passed to the prompt ainvoke call."""
        await agent_node.run(base_flow_state)

        invoked_input = mock_prompt.ainvoke.call_args[1]["input"]
        assert "current_date" in invoked_input
        assert "current_time" in invoked_input
        assert "current_timezone" in invoked_input

    @pytest.mark.parametrize(
        "component_cls",
        [
            "duo_workflow_service.agent_platform.v1.components.agent.component.AgentComponentBase",
            "duo_workflow_service.agent_platform.v1.components.one_off.component.OneOffComponent",
        ],
    )
    def test_runtime_injected_vars(self, component_cls):
        """_RUNTIME_INJECTED_VARS includes history, current_time, and current_timezone."""

        module_path, cls_name = component_cls.rsplit(".", 1)
        cls = getattr(importlib.import_module(module_path), cls_name)
        assert cls._RUNTIME_INJECTED_VARS >= {
            "history",
            "current_date",
            "current_time",
            "current_timezone",
        }


class TestAgentNodeInvokeConfig:
    """Test suite for AgentNode invoke_config (TAG_NOSTREAM) support."""

    @pytest.mark.asyncio
    async def test_invoke_config_forwarded_to_ainvoke(
        self,
        flow_id,
        mock_prompt,
        inputs,
        conversation_history_key,
        mock_internal_event_client,
        optimizer_pipeline,
        base_flow_state,
        _mock_get_vars_from_state,
        _mock_predefined_runtime_variables,
        prompt_variables,
    ):
        """invoke_config is passed as config= to every ainvoke call."""
        config = {"tags": ["some tag"]}
        node = AgentNode(
            tracker=WorkflowEventTracker(
                flow_id=flow_id,
                flow_type=GLReportingEventContext.from_workflow_definition(
                    "software_development"
                ),
                internal_event_client=mock_internal_event_client,
            ),
            name="test_agent_node",
            prompt=mock_prompt,
            inputs=inputs,
            conversation_history_key=RuntimeIOKey(
                alias="conversation_history",
                factory=lambda _: conversation_history_key,
            ),
            invoke_config=config,
            optimizer_pipeline=optimizer_pipeline,
        )

        await node.run(base_flow_state)

        mock_prompt.ainvoke.assert_called_once_with(
            input={
                **prompt_variables,
                "history": [],
                **FAKE_RUNTIME_VARS,
            },
            config=config,
            operation_type=None,
        )


def _tool_call(name: str, call_id: str) -> dict[str, Any]:
    return {"name": name, "args": {}, "id": call_id, "type": "tool_call"}


_SEARCH_HISTORY = [
    HumanMessage(content="Latest Rails?"),
    AIMessage(content="", tool_calls=[_tool_call("web_search", "1")]),
    mark_next_call_unbilled(ToolMessage(content="results", tool_call_id="1")),
]


class TestAgentNodeOperationType:
    """The LLM call after the results the tool node marked is tagged as non-billable."""

    @pytest.mark.parametrize(
        ("history", "expected"),
        [
            (_SEARCH_HISTORY, "web_search_agentcore"),
            (
                [
                    *_SEARCH_HISTORY[:2],
                    ToolMessage(content="Rejected by user", tool_call_id="1"),
                ],
                None,
            ),
            (
                [
                    HumanMessage(content="Latest Rails?"),
                    AIMessage(
                        content="",
                        tool_calls=[
                            _tool_call("web_search", "1"),
                            _tool_call("web_search", "2"),
                        ],
                    ),
                    mark_next_call_unbilled(
                        ToolMessage(content="results", tool_call_id="1")
                    ),
                    ToolMessage(content="Rejected by user", tool_call_id="2"),
                ],
                None,
            ),
        ],
        ids=["after_marked_results", "search_not_run", "one_parallel_search_not_run"],
    )
    @pytest.mark.asyncio
    async def test_operation_type_passed_to_ainvoke(
        self,
        mock_prompt,
        make_agent_node,
        base_flow_state,
        component_name,
        _mock_get_vars_from_state,
        _mock_predefined_runtime_variables,
        history,
        expected,
    ):
        base_flow_state["conversation_history"] = {component_name: history}

        await make_agent_node().run(base_flow_state)

        assert mock_prompt.ainvoke.call_args.kwargs["operation_type"] == expected

    @pytest.mark.parametrize(
        ("first_reply", "expected"),
        [
            (
                AIMessage(content="cut", response_metadata={"finish_reason": "length"}),
                ["web_search_agentcore", None],
            ),
            (
                APIStatusError("Overloaded", response=Mock(status_code=529), body=None),
                ["web_search_agentcore", "web_search_agentcore"],
            ),
        ],
        ids=["recovery_after_truncation", "retry_after_error"],
    )
    @pytest.mark.asyncio
    async def test_only_the_call_after_the_search_is_tagged(
        self,
        mock_prompt,
        mock_ai_message,
        make_agent_node,
        base_flow_state,
        component_name,
        _mock_get_vars_from_state,
        _mock_predefined_runtime_variables,
        first_reply,
        expected,
    ):
        """A recovery call is billed; a retry of a failed call is the same call."""
        mock_prompt.ainvoke = AsyncMock(side_effect=[first_reply, mock_ai_message])
        base_flow_state["conversation_history"] = {component_name: _SEARCH_HISTORY}

        with patch(
            "duo_workflow_service.errors.error_handler.asyncio.sleep", new=AsyncMock()
        ):
            await make_agent_node().run(base_flow_state)

        assert [
            c.kwargs["operation_type"] for c in mock_prompt.ainvoke.call_args_list
        ] == expected

    @pytest.mark.asyncio
    async def test_wrap_up_message_after_search_keeps_the_tag(
        self,
        mock_prompt,
        make_agent_node,
        state_at_limit,
        component_name,
        _mock_get_vars_from_state,
        _mock_predefined_runtime_variables,
    ):
        state_at_limit["conversation_history"] = {component_name: _SEARCH_HISTORY}
        node = make_agent_node()

        await node.run(state_at_limit)

        call_kwargs = mock_prompt.ainvoke.call_args.kwargs
        assert isinstance(call_kwargs["input"]["history"][-1], HumanMessage)
        assert call_kwargs["operation_type"] == "web_search_agentcore"


@pytest.fixture(name="cycle_count_key")
def cycle_count_key_fixture(component_name):
    """RuntimeIOKey for tracking cycle count."""
    static_key = IOKey(
        target="context",
        subkeys=[component_name, "cycle_count"],
        optional=True,
    )
    return RuntimeIOKey(
        alias="cycle_count",
        factory=lambda _: static_key,
    )


@pytest.fixture(name="make_agent_node")
def make_agent_node_fixture(
    flow_id,
    mock_prompt,
    inputs,
    conversation_history_key,
    mock_internal_event_client,
    optimizer_pipeline,
    cycle_count_key,
):
    """Factory building an AgentNode with soft-cycle-limit defaults, overridable per test."""
    default_budget = CycleBudget(
        max_cycles=3, cycle_count_key=cycle_count_key, max_wrap_up_retries=2
    )
    budget_field_names = {field.name for field in fields(CycleBudget)}

    def _make(**overrides):
        # Accept CycleBudget fields as flat kwargs so call sites stay terse
        # (e.g. ``make_agent_node(iteration_warning_offset=1)``).
        budget_overrides = {
            name: overrides.pop(name)
            for name in list(overrides)
            if name in budget_field_names
        }
        kwargs = {
            "tracker": WorkflowEventTracker(
                flow_id=flow_id,
                flow_type=GLReportingEventContext.from_workflow_definition("developer"),
                internal_event_client=mock_internal_event_client,
            ),
            "name": "test_agent_node",
            "prompt": mock_prompt,
            "inputs": inputs,
            "conversation_history_key": RuntimeIOKey(
                alias="conversation_history", factory=lambda _: conversation_history_key
            ),
            "invoke_config": {},
            "optimizer_pipeline": optimizer_pipeline,
            "cycle_budget": replace(default_budget, **budget_overrides),
        }
        kwargs.update(overrides)
        return AgentNode(**kwargs)

    return _make


@pytest.fixture(name="state_at_limit")
def state_at_limit_fixture(base_flow_state, component_name):
    """Flow state where cycle_count already equals max_cycles (3)."""
    state = copy.deepcopy(base_flow_state)
    state["context"].setdefault(component_name, {})["cycle_count"] = 3
    return state


class TestAgentNodeMaxCycles:
    """Test suite for AgentNode max_cycles soft limit."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "senders,expected_count",
        [
            ([User()], 1),
            ([Component(name="supervisor")], 4),
            ([None], 4),
            ([None, User()], 1),
        ],
        ids=[
            "a_message_from_the_user_starts_it_again",
            "a_component_cannot",
            "the_engines_recovery_cannot",
            "the_users_message_after_the_recovery_still_does",
        ],
    )
    async def test_the_cycle_budget_starts_again_only_for_a_message_from_the_user(
        self,
        make_agent_node,
        mock_prompt,
        state_at_limit,
        component_name,
        senders,
        expected_count,
        _mock_get_vars_from_state,
        _mock_predefined_runtime_variables,
    ):
        """A person who writes to an agent can break its loop, and an agent writing to another can't."""
        mock_prompt.message_tpl = Mock()
        mock_prompt.render_message = AsyncMock(
            return_value=HumanMessage(content="rendered")
        )
        # A run with an inbox reads the reply's ID, so the reply is a real message.
        mock_prompt.ainvoke = AsyncMock(return_value=AIMessage(content="answer"))
        agent_node = make_agent_node()
        agent_node.claimant = lambda _state: Claimant(accepts_unaddressed=True)
        inbox = RunInbox()
        for index, sender in enumerate(senders):
            # No sender stands for the engine's recovery, which has none.
            inbox.put(
                Recovery(id=f"recover-{index}")
                if sender is None
                else Message(
                    id=f"next-{index}",
                    content=(TextPart(type="text", text="next"),),
                    sender=sender,
                )
            )
        graph = StateGraph(FlowState, context_schema=RunInbox)
        graph.add_node("agent", agent_node.run)
        graph.add_edge(START, "agent")
        graph.add_edge("agent", END)

        state = await graph.compile().ainvoke(state_at_limit, context=inbox)

        assert state["context"][component_name]["cycle_count"] == expected_count

    @pytest.mark.asyncio
    async def test_cycle_count_accumulates_across_calls(
        self,
        make_agent_node,
        base_flow_state,
        component_name,
        _mock_get_vars_from_state,
        _mock_predefined_runtime_variables,
    ):
        """Cycle count is written to state and accumulates across sequential calls."""
        agent_node = make_agent_node()

        # First run: state has no cycle count, so it is written as 1
        result1 = await agent_node.run(base_flow_state)
        assert result1["context"][component_name]["cycle_count"] == 1

        # Merge result into state the way LangGraph would, then run again
        state2 = merge_nested_dict(copy.deepcopy(base_flow_state), result1)
        result2 = await agent_node.run(state2)
        assert result2["context"][component_name]["cycle_count"] == 2

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "cycle_count, expect_wrap_up",
        [(3, True), (1, False)],
    )
    async def test_wrap_up_message_injection_respects_threshold(
        self,
        cycle_count,
        expect_wrap_up,
        make_agent_node,
        base_flow_state,
        component_name,
        mock_prompt,
        prompt_variables,
        _mock_predefined_runtime_variables,
    ):
        """Wrap-up HumanMessage is injected only when cycle_count >= max_cycles."""
        with patch(
            "duo_workflow_service.agent_platform.v1.components.agent.nodes.agent_node.get_vars_from_state"
        ) as mock_get_vars:
            mock_get_vars.return_value = prompt_variables

            state = copy.deepcopy(base_flow_state)
            state["context"].setdefault(component_name, {})["cycle_count"] = cycle_count

            await make_agent_node().run(state)

            call_history = mock_prompt.ainvoke.call_args[1]["input"]["history"]
            human_messages = [m for m in call_history if isinstance(m, HumanMessage)]
            if expect_wrap_up:
                assert len(human_messages) == 1
                assert "maximum number of iterations" in human_messages[0].content
            else:
                assert not human_messages

    @pytest.mark.asyncio
    async def test_no_cycle_count_update_when_max_cycles_not_set(
        self,
        agent_node,
        base_flow_state,
        _mock_get_vars_from_state,
        _mock_predefined_runtime_variables,
    ):
        """When max_cycles is not configured (None), no cycle_count is written to state."""
        result = await agent_node.run(base_flow_state)

        context = result.get("context", {})
        for component_context in context.values():
            if isinstance(component_context, dict):
                assert "cycle_count" not in component_context

    @pytest.mark.asyncio
    async def test_wrap_up_logged_as_warning(
        self,
        make_agent_node,
        state_at_limit,
        _mock_get_vars_from_state,
        _mock_predefined_runtime_variables,
    ):
        """Reaching max_cycles emits a structlog warning."""
        with patch(
            "duo_workflow_service.agent_platform.v1.components.agent.nodes.agent_node.log"
        ) as mock_log:
            await make_agent_node().run(state_at_limit)
            mock_log.warning.assert_called_once()
            call_kwargs = mock_log.warning.call_args
            assert "max_cycles" in str(call_kwargs)

    @pytest.mark.asyncio
    async def test_soft_limit_tags_langsmith_run_tree(
        self,
        make_agent_node,
        state_at_limit,
        component_name,
        _mock_get_vars_from_state,
        _mock_predefined_runtime_variables,
    ):
        """Reaching max_cycles attaches 'soft_limit_reached' tag and metadata to the LangSmith run tree."""
        # id == trace_id: this run tree is its own trace root, so no extra API call to tag a separate root.
        mock_run_tree = Mock(id="run-id", trace_id="run-id", tags=[])
        with patch(
            "duo_workflow_service.tracking.langsmith_tags.get_current_run_tree",
            return_value=mock_run_tree,
        ):
            await make_agent_node().run(state_at_limit)

        mock_run_tree.add_tags.assert_called_once_with(["soft_limit_reached"])
        mock_run_tree.add_metadata.assert_called_once_with(
            {
                "agent_name": "test_agent_node",
                "cycle_count": 4,  # state_at_limit has cycle_count=3, incremented to 4
                "max_cycles": 3,
            }
        )

    @pytest.mark.asyncio
    async def test_soft_limit_no_langsmith_tag_when_run_tree_is_none(
        self,
        make_agent_node,
        state_at_limit,
        _mock_get_vars_from_state,
        _mock_predefined_runtime_variables,
    ):
        """When LangSmith tracing is disabled (run tree is None), tagging is a no-op."""
        with patch(
            "duo_workflow_service.tracking.langsmith_tags.get_current_run_tree",
            return_value=None,
        ):
            # Should not raise even when run tree is None
            await make_agent_node().run(state_at_limit)

    @pytest.mark.asyncio
    async def test_no_langsmith_tag_when_below_max_cycles(
        self,
        make_agent_node,
        base_flow_state,
        _mock_get_vars_from_state,
        _mock_predefined_runtime_variables,
    ):
        """When below max_cycles, no LangSmith tag is attached."""
        mock_run_tree = Mock()
        with patch(
            "duo_workflow_service.tracking.langsmith_tags.get_current_run_tree",
            return_value=mock_run_tree,
        ):
            await make_agent_node().run(base_flow_state)

        mock_run_tree.add_tags.assert_not_called()
        mock_run_tree.add_metadata.assert_not_called()

    @pytest.mark.asyncio
    async def test_soft_limit_tracks_internal_event(
        self,
        make_agent_node,
        base_flow_state,
        component_name,
        mock_internal_event_client,
    ):
        """Crossing max_cycles emits the event once; staying above it does not re-emit."""
        state = copy.deepcopy(base_flow_state)
        state["context"].setdefault(component_name, {})["cycle_count"] = 2
        agent_node = make_agent_node()

        await agent_node.run(state)

        mock_internal_event_client.track_event.assert_called_once_with(
            event_name="duo_workflow_max_cycles_reached",
            additional_properties=InternalEventAdditionalProperties(
                label="test_agent_node",
                property="workflow_id",
                value="test_flow_id",
                max_cycles=3,
                cycle_count=3,
            ),
            category="developer",
        )

        state["context"][component_name]["cycle_count"] = 3
        await agent_node.run(state)

        mock_internal_event_client.track_event.assert_called_once()

    @pytest.mark.asyncio
    async def test_soft_limit_event_label_strips_node_role_suffix(
        self,
        make_agent_node,
        base_flow_state,
        component_name,
        mock_internal_event_client,
    ):
        """The event is labelled with the component name, not the `{component}#agent` node name.

        AgentComponent builds its AgentNode with the runtime node name, so the raw value would
        otherwise disagree with how `duo_workflow_compaction_executed` labels the same agent.
        """
        state = copy.deepcopy(base_flow_state)
        state["context"].setdefault(component_name, {})["cycle_count"] = 2
        agent_node = make_agent_node(name="fix_pipeline_execution#agent")

        await agent_node.run(state)

        _, kwargs = mock_internal_event_client.track_event.call_args
        assert kwargs["additional_properties"].label == "fix_pipeline_execution"

    @pytest.mark.asyncio
    async def test_soft_limit_event_has_no_label_when_the_node_name_carries_no_component(
        self,
        make_agent_node,
        base_flow_state,
        component_name,
        mock_internal_event_client,
    ):
        """A node named with nothing reports the event unlabelled, and still reports it."""
        state = copy.deepcopy(base_flow_state)
        state["context"].setdefault(component_name, {})["cycle_count"] = 2
        agent_node = make_agent_node(name="")

        await agent_node.run(state)

        mock_internal_event_client.track_event.assert_called_once()
        properties = mock_internal_event_client.track_event.call_args.kwargs[
            "additional_properties"
        ]
        assert properties.label is None
        assert (properties.property, properties.value) == (
            "workflow_id",
            "test_flow_id",
        )
        assert properties.extra == {"max_cycles": 3, "cycle_count": 3}


class TestAgentNodeIterationWarning:
    """Test suite for AgentNode approaching-soft-limit warning (iteration_warning_offset)."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "stored_cycle_count, expected",
        [
            (1, "warning"),  # incremented cycle_count=2 == max_cycles(3) - offset(1)
            (0, "none"),  # incremented cycle_count=1, below the warning threshold
            (2, "wrap_up"),  # incremented cycle_count=3 hits the wrap-up threshold
        ],
    )
    async def test_warning_injected_only_at_threshold(
        self,
        stored_cycle_count,
        expected,
        mock_prompt,
        make_agent_node,
        base_flow_state,
        component_name,
        prompt_variables,
        _mock_predefined_runtime_variables,
    ):
        """Warning HumanMessage is injected only when cycle_count == max_cycles - offset.

        `_check_and_increment_cycle_count` increments the stored value by 1 before comparing,
        so `stored_cycle_count` here is one less than the cycle_count used for the check.

        max_cycles=3, iteration_warning_offset=1 -> warning fires at cycle_count=2 only.
        cycle_count=3 hits the wrap-up threshold instead, not the approaching-limit warning
        (mutually exclusive — the `if`/`elif` in AgentNode.run() means wrap-up always wins).
        """
        with patch(
            "duo_workflow_service.agent_platform.v1.components.agent.nodes.agent_node.get_vars_from_state"
        ) as mock_get_vars:
            mock_get_vars.return_value = prompt_variables

            state = copy.deepcopy(base_flow_state)
            state["context"].setdefault(component_name, {})["cycle_count"] = (
                stored_cycle_count
            )

            await make_agent_node(iteration_warning_offset=1).run(state)

            call_history = mock_prompt.ainvoke.call_args[1]["input"]["history"]
            human_messages = [m for m in call_history if isinstance(m, HumanMessage)]
            if expected == "warning":
                assert len(human_messages) == 1
                assert "approaching the maximum number of iterations" in (
                    human_messages[0].content
                )
                assert "no longer be able to make any tool calls" in (
                    human_messages[0].content
                )
            elif expected == "wrap_up":
                assert len(human_messages) == 1
                assert "You have reached the maximum number of iterations" in (
                    human_messages[0].content
                )
            else:
                assert not human_messages

    @pytest.mark.asyncio
    async def test_warning_names_the_schema_tool_when_schema_configured(
        self,
        mock_prompt,
        make_agent_node,
        base_flow_state,
        component_name,
        prompt_variables,
        _mock_predefined_runtime_variables,
    ):
        """With a response schema the schema tool stays callable past the limit, so the warning says so."""
        with patch(
            "duo_workflow_service.agent_platform.v1.components.agent.nodes.agent_node.get_vars_from_state"
        ) as mock_get_vars:
            mock_get_vars.return_value = prompt_variables

            state = copy.deepcopy(base_flow_state)
            state["context"].setdefault(component_name, {})["cycle_count"] = 1

            await make_agent_node(
                iteration_warning_offset=1, response_schema=AgentFinalOutput
            ).run(state)

            call_history = mock_prompt.ainvoke.call_args[1]["input"]["history"]
            human_messages = [m for m in call_history if isinstance(m, HumanMessage)]
            assert len(human_messages) == 1
            assert "only be able to call the final_response_tool tool" in (
                human_messages[0].content
            )
            assert "no longer be able to make any tool calls" not in (
                human_messages[0].content
            )

    @pytest.mark.asyncio
    async def test_no_warning_when_offset_not_set(
        self,
        mock_prompt,
        make_agent_node,
        base_flow_state,
        component_name,
        prompt_variables,
        _mock_predefined_runtime_variables,
    ):
        """No warning is injected when iteration_warning_offset is None (default constructor arg)."""
        with patch(
            "duo_workflow_service.agent_platform.v1.components.agent.nodes.agent_node.get_vars_from_state"
        ) as mock_get_vars:
            mock_get_vars.return_value = prompt_variables

            # Incremented cycle_count=2, which would hit the warning threshold if offset
            # were set — but it isn't, so no HumanMessage should be injected at all.
            state = copy.deepcopy(base_flow_state)
            state["context"].setdefault(component_name, {})["cycle_count"] = 1

            await make_agent_node().run(state)

            call_history = mock_prompt.ainvoke.call_args[1]["input"]["history"]
            assert not [m for m in call_history if isinstance(m, HumanMessage)]

    @pytest.mark.asyncio
    async def test_wrap_up_takes_priority_over_warning_when_offset_zero(
        self,
        mock_prompt,
        make_agent_node,
        state_at_limit,
        prompt_variables,
        _mock_predefined_runtime_variables,
    ):
        """When iteration_warning_offset=0 coincides with the wrap-up threshold, only the wrap-up message fires."""
        with patch(
            "duo_workflow_service.agent_platform.v1.components.agent.nodes.agent_node.get_vars_from_state"
        ) as mock_get_vars:
            mock_get_vars.return_value = prompt_variables

            await make_agent_node(iteration_warning_offset=0).run(state_at_limit)

            call_history = mock_prompt.ainvoke.call_args[1]["input"]["history"]
            human_messages = [m for m in call_history if isinstance(m, HumanMessage)]
            assert len(human_messages) == 1
            assert "maximum number of iterations for this task. You must now" in (
                human_messages[0].content
            )

    @pytest.mark.asyncio
    async def test_warning_logged_with_cycles_remaining(
        self,
        make_agent_node,
        base_flow_state,
        component_name,
        _mock_get_vars_from_state,
        _mock_predefined_runtime_variables,
    ):
        """Approaching the soft limit emits a structlog warning including cycles_remaining."""
        state = copy.deepcopy(base_flow_state)
        # Incremented cycle_count=2 == max_cycles(3) - offset(1).
        state["context"].setdefault(component_name, {})["cycle_count"] = 1

        with patch(
            "duo_workflow_service.agent_platform.v1.components.agent.nodes.agent_node.log"
        ) as mock_log:
            await make_agent_node(iteration_warning_offset=1).run(state)
            mock_log.warning.assert_called_once()
            call_kwargs = mock_log.warning.call_args
            assert "cycles_remaining" in str(call_kwargs)


def _text_only_completion() -> AIMessage:
    """A completion with prose and no tool calls, as an "auto"-mode agent produces while deliberating."""
    message = AIMessage(content="Let me consolidate what I found so far.")
    message.response_metadata = {}
    message.tool_calls = []
    return message


class TestAgentNodeWrapUpRetries:
    """Test suite for AgentNode wrap-up retry behavior after max_cycles is reached."""

    @pytest.mark.asyncio
    async def test_wrap_up_retry_when_agent_makes_tool_calls_after_limit(
        self,
        mock_prompt,
        make_agent_node,
        state_at_limit,
        component_name,
        prompt_variables,
        _mock_predefined_runtime_variables,
    ):
        """When agent makes non-final tool calls after max_cycles, wrap-up message is re-injected."""
        with patch(
            "duo_workflow_service.agent_platform.v1.components.agent.nodes.agent_node.get_vars_from_state"
        ) as mock_get_vars:
            mock_get_vars.return_value = prompt_variables

            # First response: tool call (ignores wrap-up)
            tool_call_message = AIMessage(
                content="",
                tool_calls=[{"id": "tc1", "name": "read_file", "args": {}}],
            )
            tool_call_message.response_metadata = {}
            # Second response: no tool calls (complies with wrap-up)
            final_message = AIMessage(content="Here is my final answer.")
            final_message.response_metadata = {}
            final_message.tool_calls = []

            mock_prompt.ainvoke = AsyncMock(
                side_effect=[tool_call_message, final_message]
            )

            result = await make_agent_node().run(state_at_limit)

            # Should have been called twice: once with tool call, once with final answer
            assert mock_prompt.ainvoke.call_count == 2

            # The second call should include the wrap-up message re-injected
            second_call_history = mock_prompt.ainvoke.call_args_list[1][1]["input"][
                "history"
            ]
            human_messages = [
                m for m in second_call_history if isinstance(m, HumanMessage)
            ]
            assert len(human_messages) == 2  # original wrap-up + re-injected wrap-up
            assert "maximum number of iterations" in human_messages[-1].content

            # Final result should contain the final message
            result_history = result["conversation_history"][component_name]
            assert result_history[-1] == final_message

    @pytest.mark.asyncio
    async def test_agent_stuck_error_raised_after_max_wrap_up_retries(
        self,
        mock_prompt,
        make_agent_node,
        state_at_limit,
        _mock_predefined_runtime_variables,
    ):
        """AgentStuckError is raised when agent repeatedly ignores wrap-up instructions."""
        with patch(
            "duo_workflow_service.agent_platform.v1.components.agent.nodes.agent_node.get_vars_from_state"
        ) as mock_get_vars:
            mock_get_vars.return_value = {}

            # Always return a tool call (never complies with wrap-up)
            tool_call_message = AIMessage(
                content="",
                tool_calls=[{"id": "tc1", "name": "read_file", "args": {}}],
            )
            tool_call_message.response_metadata = {}
            mock_prompt.ainvoke = AsyncMock(return_value=tool_call_message)

            with pytest.raises(AgentStuckError) as exc_info:
                await make_agent_node().run(state_at_limit)

            assert "test_agent_node" in str(exc_info.value)
            assert "2" in str(exc_info.value)  # max_wrap_up_retries
            # Should have been called exactly max_wrap_up_retries times
            assert mock_prompt.ainvoke.call_count == 2

    @pytest.mark.asyncio
    async def test_auto_tool_choice_text_only_completions_exhaust_wrap_up_retries(
        self,
        mock_prompt,
        make_agent_node,
        state_at_limit,
        prompt_variables,
        _mock_predefined_runtime_variables,
    ):
        """An "auto"-mode agent that keeps deliberating in text instead of answering must still be bounded."""
        with patch(
            "duo_workflow_service.agent_platform.v1.components.agent.nodes.agent_node.get_vars_from_state"
        ) as mock_get_vars:
            mock_get_vars.return_value = prompt_variables

            schema = Mock()
            schema.tool_title = "structured_response"
            mock_prompt.ainvoke = AsyncMock(
                side_effect=[_text_only_completion() for _ in range(3)]
            )

            node = make_agent_node(
                response_schema=schema, response_schema_tool_choice="auto"
            )

            with pytest.raises(
                AgentStuckError, match="ignored the wrap-up instruction"
            ):
                await node.run(state_at_limit)

            assert mock_prompt.ainvoke.call_count == 2

    @pytest.mark.asyncio
    async def test_any_tool_choice_text_only_completion_returns_without_retrying(
        self,
        mock_prompt,
        make_agent_node,
        state_at_limit,
        component_name,
        prompt_variables,
        _mock_predefined_runtime_variables,
    ):
        """Default "any" mode keeps its previous behaviour: the turn is returned so the router can raise, rather than
        being retried into a generic AgentStuckError."""
        with patch(
            "duo_workflow_service.agent_platform.v1.components.agent.nodes.agent_node.get_vars_from_state"
        ) as mock_get_vars:
            mock_get_vars.return_value = prompt_variables

            schema = Mock()
            schema.tool_title = "structured_response"
            completion = _text_only_completion()
            mock_prompt.ainvoke = AsyncMock(side_effect=[completion])

            result = await make_agent_node(response_schema=schema).run(state_at_limit)

            assert mock_prompt.ainvoke.call_count == 1
            assert result["conversation_history"][component_name][-1] == completion

    @pytest.mark.asyncio
    async def test_no_wrap_up_retry_when_agent_complies_immediately(
        self,
        mock_prompt,
        make_agent_node,
        state_at_limit,
        component_name,
        _mock_predefined_runtime_variables,
    ):
        """When agent complies with wrap-up on first try, no retry occurs."""
        with patch(
            "duo_workflow_service.agent_platform.v1.components.agent.nodes.agent_node.get_vars_from_state"
        ) as mock_get_vars:
            mock_get_vars.return_value = {}

            # Immediately returns no tool calls (complies with wrap-up)
            final_message = AIMessage(content="Here is my final answer.")
            final_message.response_metadata = {}
            final_message.tool_calls = []
            mock_prompt.ainvoke = AsyncMock(return_value=final_message)

            result = await make_agent_node().run(state_at_limit)

            assert mock_prompt.ainvoke.call_count == 1
            result_history = result["conversation_history"][component_name]
            assert result_history[-1] == final_message

    @pytest.mark.asyncio
    async def test_wrap_up_retry_uses_schema_tool_message_when_schema_configured(
        self,
        mock_prompt,
        make_agent_node,
        state_at_limit,
        _mock_predefined_runtime_variables,
    ):
        """When a response schema is configured, the wrap-up message names the schema tool."""
        node = make_agent_node(response_schema=AgentFinalOutput)

        with patch(
            "duo_workflow_service.agent_platform.v1.components.agent.nodes.agent_node.get_vars_from_state"
        ) as mock_get_vars:
            mock_get_vars.return_value = {}

            # First response: non-final tool call (ignores wrap-up)
            tool_call_message = AIMessage(
                content="",
                tool_calls=[{"id": "tc1", "name": "read_file", "args": {}}],
            )
            tool_call_message.response_metadata = {}
            # Second response: final_response_tool (complies)
            final_message = AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "tc2",
                        "name": "final_response_tool",
                        "args": {"final_response": "Done"},
                    }
                ],
            )
            final_message.response_metadata = {}
            mock_prompt.ainvoke = AsyncMock(
                side_effect=[tool_call_message, final_message]
            )

            await node.run(state_at_limit)

            # The re-injected wrap-up message should mention the schema tool
            second_call_history = mock_prompt.ainvoke.call_args_list[1][1]["input"][
                "history"
            ]
            human_messages = [
                m for m in second_call_history if isinstance(m, HumanMessage)
            ]
            assert any("final_response_tool" in m.content for m in human_messages), (
                "Wrap-up message should mention the schema tool name"
            )

    @pytest.mark.asyncio
    async def test_wrap_up_turns_use_the_wrap_up_prompt(
        self,
        mock_prompt,
        make_agent_node,
        state_at_limit,
        _mock_get_vars_from_state,
        _mock_predefined_runtime_variables,
    ):
        """Past max_cycles, every call in the run goes through the wrap-up prompt, retries included."""
        wrap_up_prompt = Mock(spec=Prompt)
        tool_call_message = AIMessage(
            content="",
            tool_calls=[{"id": "tc1", "name": "read_file", "args": {}}],
        )
        tool_call_message.response_metadata = {}
        final_message = AIMessage(
            content="",
            tool_calls=[
                {
                    "id": "tc2",
                    "name": "final_response_tool",
                    "args": {"final_response": "Done"},
                }
            ],
        )
        final_message.response_metadata = {}
        wrap_up_prompt.ainvoke = AsyncMock(
            side_effect=[tool_call_message, final_message]
        )

        await make_agent_node(
            response_schema=AgentFinalOutput,
            wrap_up_prompt=WrapUpPrompt(prompt=wrap_up_prompt),
        ).run(state_at_limit)

        assert wrap_up_prompt.ainvoke.call_count == 2
        mock_prompt.ainvoke.assert_not_called()

    @pytest.mark.asyncio
    async def test_wrap_up_turns_use_the_wrap_up_template_inputs(
        self,
        make_agent_node,
        state_at_limit,
        _mock_get_vars_from_state,
        _mock_predefined_runtime_variables,
    ):
        """The wrap-up prompt binds only the schema tool, so it gets its own `tools_enabled`."""
        wrap_up_prompt = Mock(spec=Prompt)
        final_message = AIMessage(
            content="",
            tool_calls=[
                {
                    "id": "tc1",
                    "name": "final_response_tool",
                    "args": {"final_response": "Done"},
                }
            ],
        )
        final_message.response_metadata = {}
        wrap_up_prompt.ainvoke = AsyncMock(return_value=final_message)

        await make_agent_node(
            response_schema=AgentFinalOutput,
            wrap_up_prompt=WrapUpPrompt(
                prompt=wrap_up_prompt,
                template_inputs={"tools_enabled": {"web_search": False}},
            ),
            prompt_template_inputs={"tools_enabled": {"web_search": True}},
        ).run(state_at_limit)

        invoke_input = wrap_up_prompt.ainvoke.call_args.kwargs["input"]
        assert invoke_input["tools_enabled"] == {"web_search": False}

    @pytest.mark.asyncio
    async def test_turns_below_max_cycles_use_the_main_prompt(
        self,
        mock_prompt,
        make_agent_node,
        base_flow_state,
        _mock_get_vars_from_state,
        _mock_predefined_runtime_variables,
    ):
        """The wrap-up prompt is only used once max_cycles is reached."""
        wrap_up_prompt = Mock(spec=Prompt)
        wrap_up_prompt.ainvoke = AsyncMock()

        await make_agent_node(wrap_up_prompt=WrapUpPrompt(prompt=wrap_up_prompt)).run(
            base_flow_state
        )

        mock_prompt.ainvoke.assert_called_once()
        wrap_up_prompt.ainvoke.assert_not_called()

    @pytest.mark.asyncio
    async def test_no_wrap_up_retry_when_below_max_cycles(
        self,
        mock_prompt,
        make_agent_node,
        base_flow_state,
        component_name,
        _mock_predefined_runtime_variables,
    ):
        """When below max_cycles, tool calls do not trigger wrap-up retry logic."""
        node = make_agent_node()

        with patch(
            "duo_workflow_service.agent_platform.v1.components.agent.nodes.agent_node.get_vars_from_state"
        ) as mock_get_vars:
            mock_get_vars.return_value = {}

            # Tool call response (cycle_count is 1, below max_cycles=3)
            tool_call_message = AIMessage(
                content="",
                tool_calls=[{"id": "tc1", "name": "read_file", "args": {}}],
            )
            tool_call_message.response_metadata = {}
            mock_prompt.ainvoke = AsyncMock(return_value=tool_call_message)

            result = await node.run(base_flow_state)

            # Should only be called once — no wrap-up retry below max_cycles
            assert mock_prompt.ainvoke.call_count == 1
            # cycle_count should be 1 (first run)
            assert result["context"][component_name]["cycle_count"] == 1


def _tool_call_completion() -> AIMessage:
    """A completion calling a regular (non-final) tool."""
    message = AIMessage(
        content="",
        tool_calls=[{"id": "tc1", "name": "read_file", "args": {}}],
    )
    message.response_metadata = {}
    return message


_NUDGE = (
    "Continue. When you are done, call the `structured_response` tool with your "
    "final answer."
)


def _nudge() -> HumanMessage:
    return HumanMessage(content=_NUDGE)


class TestAgentNodeTextOnlyTurns:
    """Consecutive text-only turns in schema mode under "auto" are nudged, and bounded independently of max_cycles."""

    @pytest.fixture(name="schema")
    def schema_fixture(self):
        schema = Mock()
        schema.tool_title = "structured_response"
        return schema

    @pytest.fixture(name="auto_node")
    def auto_node_fixture(self, make_agent_node, schema):
        return make_agent_node(
            max_cycles=None, response_schema=schema, response_schema_tool_choice="auto"
        )

    @staticmethod
    def _state(base_flow_state, component_name, history):
        state = copy.deepcopy(base_flow_state)
        state["conversation_history"] = {component_name: history}
        return state

    @staticmethod
    def _request_history(mock_prompt, call_index=-1):
        return mock_prompt.ainvoke.call_args_list[call_index][1]["input"]["history"]

    @pytest.mark.asyncio
    async def test_text_only_reply_to_the_wrap_up_instruction_raises(  # pylint: disable=too-many-arguments,too-many-positional-arguments
        self,
        mock_prompt,
        auto_node,
        base_flow_state,
        component_name,
        _mock_get_vars_from_state,
        _mock_predefined_runtime_variables,
    ):
        """After three text-only turns the request carries the wrap-up instruction; a fourth text reply raises."""
        mock_prompt.ainvoke = AsyncMock(return_value=_text_only_completion())
        state = self._state(
            base_flow_state,
            component_name,
            [
                HumanMessage(content="go"),
                _text_only_completion(),
                _nudge(),
                _text_only_completion(),
                _nudge(),
                _text_only_completion(),
            ],
        )

        with patch(
            "duo_workflow_service.agent_platform.v1.components.agent.nodes.agent_node.log"
        ) as mock_log:
            with pytest.raises(
                AgentStuckError,
                match="'test_agent_node' is stuck: it replied in text without calling a tool "
                "4 times in a row, the last after the wrap-up instruction",
            ):
                await auto_node.run(state)

        mock_log.warning.assert_called_once_with(
            "Agent replied in text without calling a tool",
            agent="test_agent_node",
            text_only_turns=4,
            max_text_only_turns=3,
        )
        assert mock_prompt.ainvoke.call_count == 1
        assert self._request_history(mock_prompt)[-1] == HumanMessage(
            content=auto_node._wrap_up_message()  # pylint: disable=protected-access
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("stop_details", "expected_category"),
        [({"type": "refusal", "category": "cyber"}, "cyber"), (None, "unknown")],
        ids=["anthropic_refusal", "no_category"],
    )
    async def test_content_filter_reply_to_the_wrap_up_instruction_raises_refusal(  # pylint: disable=too-many-arguments,too-many-positional-arguments
        self,
        mock_prompt,
        auto_node,
        base_flow_state,
        component_name,
        stop_details,
        expected_category,
        _mock_get_vars_from_state,
        _mock_predefined_runtime_variables,
    ):
        """A content filter that also blocks the wrap-up turn is a refusal, not a stuck agent."""
        filtered = AIMessage(content="")
        filtered.response_metadata = {
            "finish_reason": "content_filter",
            **({"stop_details": stop_details} if stop_details else {}),
        }
        mock_prompt.ainvoke = AsyncMock(return_value=filtered)
        state = self._state(
            base_flow_state,
            component_name,
            [
                HumanMessage(content="go"),
                _text_only_completion(),
                _nudge(),
                _text_only_completion(),
                _nudge(),
                _text_only_completion(),
            ],
        )

        with pytest.raises(ModelRefusalError) as exc_info:
            await auto_node.run(state)

        assert mock_prompt.ainvoke.call_count == 1
        assert exc_info.value.ui_message == ModelRefusalError.UI_MESSAGE
        assert exc_info.value.internal_detail == (
            f"The model refused (refusal category: {expected_category}) "
            "for agent test_agent_node"
        )

    @pytest.mark.asyncio
    async def test_text_only_turn_is_followed_by_a_persisted_nudge(  # pylint: disable=too-many-arguments,too-many-positional-arguments
        self,
        mock_prompt,
        auto_node,
        base_flow_state,
        component_name,
        _mock_get_vars_from_state,
        _mock_predefined_runtime_variables,
    ):
        """The request after a text-only turn no longer ends on an assistant message, and the nudge is kept."""
        earlier = _text_only_completion()
        completion = _text_only_completion()
        mock_prompt.ainvoke = AsyncMock(return_value=completion)
        go = HumanMessage(content="go")

        result = await auto_node.run(
            self._state(base_flow_state, component_name, [go, earlier])
        )

        assert self._request_history(mock_prompt) == [go, earlier, _nudge()]
        assert result["conversation_history"][component_name] == [
            go,
            earlier,
            _nudge(),
            completion,
        ]

    @pytest.mark.asyncio
    async def test_compaction_continue_message_does_not_reset_the_count(  # pylint: disable=too-many-arguments,too-many-positional-arguments
        self,
        mock_prompt,
        auto_node,
        optimizer_pipeline,
        base_flow_state,
        component_name,
        _mock_get_vars_from_state,
        _mock_predefined_runtime_variables,
    ):
        """Compaction's continue message after a text-only tail does not reset the count."""
        compaction_continue = HumanMessage(content=COMPACTION_CONTINUE_MESSAGE)

        async def compact_once(history):
            if optimizer_pipeline.optimize.await_count == 1:
                return [*history, compaction_continue], []
            return history, []

        optimizer_pipeline.optimize = AsyncMock(side_effect=compact_once)
        mock_prompt.ainvoke = AsyncMock(side_effect=lambda **_: _text_only_completion())
        state = self._state(
            base_flow_state,
            component_name,
            [
                HumanMessage(content="go"),
                _text_only_completion(),
                _nudge(),
                _text_only_completion(),
            ],
        )

        result = await auto_node.run(state)
        assert self._request_history(mock_prompt)[-2:] == [
            compaction_continue,
            _nudge(),
        ]

        with pytest.raises(AgentStuckError, match="4 times in a row"):
            await auto_node.run(
                self._state(
                    base_flow_state,
                    component_name,
                    result["conversation_history"][component_name],
                )
            )
        assert self._request_history(mock_prompt)[-1] == HumanMessage(
            content=auto_node._wrap_up_message()  # pylint: disable=protected-access
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize("content", [[], ""], ids=["empty_list", "empty_string"])
    async def test_empty_replies_forever_stop_after_four_calls(  # pylint: disable=too-many-arguments,too-many-positional-arguments
        self,
        content,
        mock_prompt,
        auto_node,
        base_flow_state,
        component_name,
        _mock_get_vars_from_state,
        _mock_predefined_runtime_variables,
    ):
        """Feeding each run's history into the next, as the router's loop-back does, an empty reply that the trimmer
        drops still changes the next request and still counts."""

        def empty_reply(**_kwargs):
            message = AIMessage(content=content)
            message.response_metadata = {}
            return message

        mock_prompt.ainvoke = AsyncMock(side_effect=empty_reply)
        state = self._state(
            base_flow_state, component_name, [HumanMessage(content="go")]
        )

        with pytest.raises(AgentStuckError, match="4 times in a row"):
            for _ in range(10):
                result = await auto_node.run(state)
                state = self._state(
                    base_flow_state,
                    component_name,
                    result["conversation_history"][component_name],
                )

        assert mock_prompt.ainvoke.call_count == 4
        # Each request carries one more nudge (the last: the wrap-up), so none repeats the one before.
        request_lengths = [len(self._request_history(mock_prompt, i)) for i in range(4)]
        assert request_lengths == sorted(set(request_lengths))

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("history", "nudged"),
        [
            ([HumanMessage(content="go"), _text_only_completion()], True),
            (
                [
                    HumanMessage(content="go"),
                    _text_only_completion(),
                    _nudge(),
                    _text_only_completion(),
                    _tool_call_completion(),
                    ToolMessage(content="file contents", tool_call_id="tc1"),
                ],
                False,
            ),
            (
                [
                    HumanMessage(content="go"),
                    _text_only_completion(),
                    _nudge(),
                    _text_only_completion(),
                    _tool_call_completion(),
                    ToolMessage(content="file contents", tool_call_id="tc1"),
                    _text_only_completion(),
                ],
                True,
            ),
            (
                [
                    HumanMessage(content="go"),
                    _text_only_completion(),
                    _nudge(),
                    _text_only_completion(),
                ],
                True,
            ),
        ],
        ids=[
            "below_limit",
            "reset_by_tool_call",
            "reset_then_one_text_turn",
            "third_turn_does_not_raise",
        ],
    )
    async def test_text_only_turn_below_the_limit_is_returned(  # pylint: disable=too-many-arguments,too-many-positional-arguments
        self,
        history,
        nudged,
        mock_prompt,
        auto_node,
        base_flow_state,
        component_name,
        _mock_get_vars_from_state,
        _mock_predefined_runtime_variables,
    ):
        """A tool call resets the count, and a text turn below the limit loops back as before."""
        completion = _text_only_completion()
        mock_prompt.ainvoke = AsyncMock(return_value=completion)

        result = await auto_node.run(
            self._state(base_flow_state, component_name, history)
        )

        assert result["conversation_history"][component_name][-1] == completion
        assert (self._request_history(mock_prompt)[-1] == _nudge()) is nudged

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("tool_choice", "with_schema"),
        [("auto", False), ("any", True)],
        ids=["no_schema", "any_tool_choice"],
    )
    async def test_other_modes_are_unaffected(  # pylint: disable=too-many-arguments,too-many-positional-arguments
        self,
        tool_choice,
        with_schema,
        mock_prompt,
        make_agent_node,
        base_flow_state,
        component_name,
        schema,
        _mock_get_vars_from_state,
        _mock_predefined_runtime_variables,
    ):
        """Without a schema a text reply is the final answer; under "any" the router handles it.

        Neither gets a nudge or a cap.
        """
        node_kwargs = {"response_schema_tool_choice": tool_choice}
        if with_schema:
            node_kwargs["response_schema"] = schema
        completion = _text_only_completion()
        mock_prompt.ainvoke = AsyncMock(return_value=completion)
        history = [HumanMessage(content="go")] + [
            _text_only_completion() for _ in range(3)
        ]

        result = await make_agent_node(max_cycles=None, **node_kwargs).run(
            self._state(base_flow_state, component_name, history)
        )

        assert self._request_history(mock_prompt) == history
        assert result["conversation_history"][component_name][-1] == completion


_MANY_IMAGES_MESSAGE = (
    "messages.1.content.5.image.source.base64.data: At least one of the image "
    "dimensions exceed max allowed size for many-image requests: 2000 pixels"
)
_IMAGE_INPUT_MESSAGE = (
    "Error code: 400 - {'error': {'message': 'The image data you provided does not "
    "represent a valid image. Please check your input and try again.', 'type': "
    "'invalid_request_error', 'param': 'input', 'code': 'invalid_value'}}"
)
_INVENTED_MESSAGE = (
    "Error code: 400 - the request was declined for a reason worded tomorrow"
)
_CONTEXT_WINDOW_MESSAGE = (
    "This model's maximum context length is 16384 tokens. However, you requested "
    "17000 tokens. Please reduce the length of the messages."
)
_ONE_IMAGE_MESSAGE = (
    "messages.1.content.3.image.source.base64.data: At least one of the image "
    "dimensions exceed max allowed size: 8000 pixels"
)


def _image_limit_error(
    message: str = _MANY_IMAGES_MESSAGE, status_code: int = 400
) -> APIStatusError:
    return APIStatusError(message, response=Mock(status_code=status_code), body=None)


def _image_tool_message(call_id: str) -> ToolMessage:
    return ToolMessage(
        content=[
            {"type": "text", "text": f"Read image file: {call_id}.png"},
            image_content_block(base64="aW1n", mime_type="image/png"),
        ],
        tool_call_id=call_id,
    )


def _live_images(messages) -> int:
    return sum(
        1
        for message in messages
        if isinstance(message.content, list)
        for block in message.content
        if is_image_content_block(block)
    )


class TestAgentNodeImageLimitFallback:
    @pytest.fixture(name="two_rounds")
    def two_rounds_fixture(self):
        return [
            HumanMessage(
                content=[
                    {"type": "text", "text": "fix what the screenshot shows"},
                    image_content_block(base64="aW1n", mime_type="image/png"),
                ]
            ),
            AIMessage(
                content="", tool_calls=[{"id": "a", "name": "read_file", "args": {}}]
            ),
            _image_tool_message("a"),
            AIMessage(
                content="", tool_calls=[{"id": "b", "name": "read_file", "args": {}}]
            ),
            _image_tool_message("b"),
        ]

    @staticmethod
    def _run(agent_node, base_flow_state, component_name, history):
        base_flow_state["conversation_history"] = {component_name: history}
        return agent_node.run(base_flow_state)

    @pytest.mark.parametrize(
        "error",
        [
            pytest.param(_image_limit_error(), id="many_image_400"),
            pytest.param(
                _image_limit_error("request too large", status_code=413), id="413"
            ),
        ],
    )
    @pytest.mark.asyncio
    async def test_seen_images_leave_the_saved_history_and_the_request_is_retried(
        self,
        agent_node,
        base_flow_state,
        component_name,
        mock_prompt,
        mock_ai_message,
        two_rounds,
        error,
        _mock_get_vars_from_state,
        _mock_predefined_runtime_variables,
    ):
        mock_prompt.ainvoke = AsyncMock(side_effect=[error, mock_ai_message])

        result = await self._run(
            agent_node, base_flow_state, component_name, two_rounds
        )

        saved = result["conversation_history"][component_name]
        assert mock_prompt.ainvoke.call_count == 2
        retried = mock_prompt.ainvoke.call_args.kwargs["input"]["history"]
        assert retried == saved[:-1]
        assert _live_images(saved) == 1
        assert is_image_content_block(saved[4].content[1])
        assert saved[0].content[1] == {
            "type": "text",
            "text": "[image/png removed from history after its turn]",
        }
        assert saved[2].content[1]["type"] == "text"
        assert saved[-2] == HumanMessage(content=IMAGE_LIMIT_SEEN_MESSAGE)
        assert saved[-1] == mock_ai_message

    @pytest.mark.asyncio
    async def test_a_second_rejection_removes_the_current_round_too(
        self,
        agent_node,
        base_flow_state,
        component_name,
        mock_prompt,
        mock_ai_message,
        two_rounds,
        _mock_get_vars_from_state,
        _mock_predefined_runtime_variables,
    ):
        mock_prompt.ainvoke = AsyncMock(
            side_effect=[_image_limit_error(), _image_limit_error(), mock_ai_message]
        )

        result = await self._run(
            agent_node, base_flow_state, component_name, two_rounds
        )

        saved = result["conversation_history"][component_name]
        assert mock_prompt.ainvoke.call_count == 3
        assert _live_images(saved) == 0
        assert [m.content for m in saved if isinstance(m, HumanMessage)][1:] == [
            IMAGE_LIMIT_SEEN_MESSAGE,
            IMAGE_LIMIT_LATEST_MESSAGE,
        ]

    @pytest.mark.parametrize(
        "message",
        [
            pytest.param(_IMAGE_INPUT_MESSAGE, id="known_wording"),
            pytest.param(_INVENTED_MESSAGE, id="wording_never_seen"),
        ],
    )
    @pytest.mark.asyncio
    async def test_an_unclassified_rejection_removes_the_current_round_first(
        self,
        agent_node,
        base_flow_state,
        component_name,
        mock_prompt,
        mock_ai_message,
        two_rounds,
        message,
        _mock_get_vars_from_state,
        _mock_predefined_runtime_variables,
    ):
        """Recovery never depends on the provider's wording: the newest images are the only unproven content."""
        mock_prompt.ainvoke = AsyncMock(
            side_effect=[_image_limit_error(message), mock_ai_message]
        )

        result = await self._run(
            agent_node, base_flow_state, component_name, two_rounds
        )

        saved = result["conversation_history"][component_name]
        assert mock_prompt.ainvoke.call_count == 2
        assert _live_images(saved) == 2
        assert saved[4].content[1]["type"] == "text"
        assert saved[-2] == HumanMessage(content=IMAGE_REJECTED_LATEST_MESSAGE)

    @pytest.mark.asyncio
    async def test_an_unclassified_rejection_then_takes_the_seen_images(
        self,
        agent_node,
        base_flow_state,
        component_name,
        mock_prompt,
        mock_ai_message,
        two_rounds,
        _mock_get_vars_from_state,
        _mock_predefined_runtime_variables,
    ):
        mock_prompt.ainvoke = AsyncMock(
            side_effect=[
                _image_limit_error(_INVENTED_MESSAGE),
                _image_limit_error(_INVENTED_MESSAGE),
                mock_ai_message,
            ]
        )

        result = await self._run(
            agent_node, base_flow_state, component_name, two_rounds
        )

        saved = result["conversation_history"][component_name]
        assert mock_prompt.ainvoke.call_count == 3
        assert _live_images(saved) == 0
        assert [m.content for m in saved if isinstance(m, HumanMessage)][1:] == [
            IMAGE_REJECTED_LATEST_MESSAGE,
            IMAGE_REJECTED_SEEN_MESSAGE,
        ]

    @pytest.mark.asyncio
    async def test_a_rejection_unrelated_to_the_images_surfaces_after_the_loop(
        self,
        agent_node,
        base_flow_state,
        component_name,
        mock_prompt,
        two_rounds,
        _mock_get_vars_from_state,
        _mock_predefined_runtime_variables,
    ):
        """The structural retry costs at most two extra requests while images are live, then the error surfaces."""
        unrelated = APIStatusError(
            "tools.0.name: invalid", response=Mock(status_code=400), body=None
        )
        mock_prompt.ainvoke = AsyncMock(side_effect=unrelated)

        with pytest.raises(ModelError) as raised:
            await self._run(agent_node, base_flow_state, component_name, two_rounds)

        assert raised.value.status_code == 400
        assert "tools.0.name" in raised.value.message
        assert mock_prompt.ainvoke.call_count == 3

    @pytest.mark.asyncio
    async def test_one_oversized_image_removes_the_current_round_first(
        self,
        agent_node,
        base_flow_state,
        component_name,
        mock_prompt,
        mock_ai_message,
        two_rounds,
        _mock_get_vars_from_state,
        _mock_predefined_runtime_variables,
    ):
        mock_prompt.ainvoke = AsyncMock(
            side_effect=[_image_limit_error(_ONE_IMAGE_MESSAGE), mock_ai_message]
        )

        result = await self._run(
            agent_node, base_flow_state, component_name, two_rounds
        )

        saved = result["conversation_history"][component_name]
        assert mock_prompt.ainvoke.call_count == 2
        assert _live_images(saved) == 2
        assert is_image_content_block(saved[0].content[1])
        assert is_image_content_block(saved[2].content[1])
        assert saved[4].content[1]["type"] == "text"
        assert saved[-2] == HumanMessage(
            content=IMAGE_TOO_LARGE_MESSAGE.format(limit=" (one side is over 8000 px)")
        )

    @pytest.mark.asyncio
    async def test_the_kind_may_change_between_attempts(
        self,
        agent_node,
        base_flow_state,
        component_name,
        mock_prompt,
        mock_ai_message,
        two_rounds,
        _mock_get_vars_from_state,
        _mock_predefined_runtime_variables,
    ):
        """Removing the seen images drops the request under the many-image threshold, so the per-image rule names the
        new one next."""
        mock_prompt.ainvoke = AsyncMock(
            side_effect=[
                _image_limit_error(),
                _image_limit_error(_ONE_IMAGE_MESSAGE),
                mock_ai_message,
            ]
        )

        result = await self._run(
            agent_node, base_flow_state, component_name, two_rounds
        )

        saved = result["conversation_history"][component_name]
        assert mock_prompt.ainvoke.call_count == 3
        assert _live_images(saved) == 0
        assert [m.content for m in saved if isinstance(m, HumanMessage)][1:] == [
            IMAGE_LIMIT_SEEN_MESSAGE,
            IMAGE_TOO_LARGE_MESSAGE.format(limit=" (one side is over 8000 px)"),
        ]

    @pytest.mark.asyncio
    async def test_an_unseen_image_is_removed_on_the_first_pass_when_nothing_was_seen(
        self,
        agent_node,
        base_flow_state,
        component_name,
        mock_prompt,
        mock_ai_message,
        _mock_get_vars_from_state,
        _mock_predefined_runtime_variables,
    ):
        history = [
            HumanMessage(
                content=[image_content_block(base64="aW1n", mime_type="image/png")]
            )
        ]
        mock_prompt.ainvoke = AsyncMock(
            side_effect=[_image_limit_error(), mock_ai_message]
        )

        result = await self._run(agent_node, base_flow_state, component_name, history)

        saved = result["conversation_history"][component_name]
        assert mock_prompt.ainvoke.call_count == 2
        assert _live_images(saved) == 0
        assert saved[1] == HumanMessage(content=IMAGE_LIMIT_LATEST_MESSAGE)

    @pytest.mark.asyncio
    async def test_a_third_rejection_raises(
        self,
        agent_node,
        base_flow_state,
        component_name,
        mock_prompt,
        two_rounds,
        _mock_get_vars_from_state,
        _mock_predefined_runtime_variables,
    ):
        mock_prompt.ainvoke = AsyncMock(side_effect=[_image_limit_error()] * 3)

        with pytest.raises(ModelError) as raised:
            await self._run(agent_node, base_flow_state, component_name, two_rounds)

        assert raised.value.status_code == 400
        assert mock_prompt.ainvoke.call_count == 3

    @pytest.mark.parametrize(
        ("error", "history"),
        [
            pytest.param(
                APIStatusError(
                    "invalid x-api-key", response=Mock(status_code=401), body=None
                ),
                [HumanMessage(content=[image_content_block("aW1n", "image/png")])],
                id="a_status_outside_400_and_413_with_images",
            ),
            pytest.param(
                _image_limit_error(),
                [HumanMessage(content="no images at all")],
                id="image_limit_without_images",
            ),
            pytest.param(
                _image_limit_error(_INVENTED_MESSAGE),
                [HumanMessage(content="no images at all")],
                id="unclassified_400_without_images",
            ),
        ],
    )
    @pytest.mark.asyncio
    async def test_other_errors_and_imageless_histories_raise_as_before(
        self,
        agent_node,
        base_flow_state,
        component_name,
        mock_prompt,
        error,
        history,
        _mock_get_vars_from_state,
        _mock_predefined_runtime_variables,
    ):
        mock_prompt.ainvoke = AsyncMock(side_effect=error)

        with pytest.raises(ModelError):
            await self._run(agent_node, base_flow_state, component_name, history)

        assert mock_prompt.ainvoke.call_count == 1


_HELP_PATH = f"/help/{IMAGE_SUPPORT_HELP_PATH}#{IMAGE_SUPPORT_HELP_ANCHOR}"
# The default instance when neither OIDC nor gateway URL is configured.
_HELP_URL = f"https://gitlab.com{_HELP_PATH}"


class TestAgentNodeImageRejectionSignal:
    """A customer-configured model that rejects images gets one UI pointer to the docs; every rejection is counted."""

    _METRICS = (
        "duo_workflow_service.agent_platform.v1.components.agent.nodes.agent_node."
        "duo_workflow_metrics"
    )
    _VISION = (
        "duo_workflow_service.agent_platform.v1.components.agent.nodes.agent_node."
        "model_supports_vision"
    )

    @pytest.fixture(name="vision_verdict", autouse=True)
    def vision_verdict_fixture(self):
        """Unknown image support by default, so no test depends on LiteLLM's registry."""
        with patch(self._VISION, return_value=None) as verdict:
            yield verdict

    @pytest.fixture(name="one_round")
    def one_round_fixture(self):
        return [
            HumanMessage(content="describe the screenshot"),
            AIMessage(
                content="", tool_calls=[{"id": "a", "name": "read_file", "args": {}}]
            ),
            _image_tool_message("a"),
        ]

    @staticmethod
    def _as_custom_model(mock_prompt):
        """A self-hosted model: the LiteLLM model class with the customer's provider on the model object."""
        mock_prompt.requested_model = "Mistral-7B-Instruct-v0.3"
        mock_prompt.reported_model_name = "Mistral-7B-Instruct-v0.3"
        mock_prompt.model_provider = "litellm"
        mock_prompt.model_vendor = "custom_openai"

    @staticmethod
    def _run(agent_node, base_flow_state, component_name, history):
        base_flow_state["conversation_history"] = {component_name: history}
        return agent_node.run(base_flow_state)

    @pytest.mark.asyncio
    async def test_custom_model_rejection_writes_one_ui_line_and_links_the_docs(
        self,
        agent_node,
        base_flow_state,
        component_name,
        mock_prompt,
        mock_ai_message,
        one_round,
        monkeypatch,
        _mock_get_vars_from_state,
        _mock_predefined_runtime_variables,
    ):
        """The link follows the configured instance: its bundled docs, or the docs host the admin set."""
        self._as_custom_model(mock_prompt)
        mock_prompt.ainvoke = AsyncMock(
            side_effect=[_image_limit_error(_IMAGE_INPUT_MESSAGE), mock_ai_message]
        )
        monkeypatch.delenv("DUO_WORKFLOW_AUTH__OIDC_GITLAB_URL", raising=False)
        monkeypatch.setenv("AIGW_GITLAB_URL", "https://gitlab.example.test/")
        url = f"https://gitlab.example.test{_HELP_PATH}"

        with patch(self._METRICS):
            result = await self._run(
                agent_node, base_flow_state, component_name, one_round
            )

        ui_logs = result[FlowStateKeys.UI_CHAT_LOG]
        assert len(ui_logs) == 1
        assert ui_logs[0]["message_type"] == "agent"
        assert ui_logs[0]["message_sub_type"] == "image_rejected"
        assert ui_logs[0]["content"] == IMAGE_REJECTED_UI_MESSAGE.format(url=url)
        assert ui_logs[0]["component_name"] == "test_agent_node"

        saved = result["conversation_history"][component_name]
        assert saved[-2] == HumanMessage(
            content=IMAGE_REJECTED_LATEST_CUSTOM_MESSAGE.format(url=url)
        )

    @pytest.mark.asyncio
    async def test_the_link_uses_the_url_the_browser_opened(
        self,
        agent_node,
        base_flow_state,
        component_name,
        mock_prompt,
        mock_ai_message,
        one_round,
        monkeypatch,
        _mock_get_vars_from_state,
        _mock_predefined_runtime_variables,
    ):
        """The service may reach GitLab through an internal address that a browser cannot open."""
        self._as_custom_model(mock_prompt)
        mock_prompt.ainvoke = AsyncMock(
            side_effect=[_image_limit_error(_IMAGE_INPUT_MESSAGE), mock_ai_message]
        )
        monkeypatch.delenv("DUO_WORKFLOW_AUTH__OIDC_GITLAB_URL", raising=False)
        monkeypatch.setenv("AIGW_GITLAB_URL", "http://gitlab.internal:8080")
        token = gitlab_web_url.set("https://gitlab.example.test/group/project")
        try:
            with patch(self._METRICS):
                result = await self._run(
                    agent_node, base_flow_state, component_name, one_round
                )
        finally:
            gitlab_web_url.reset(token)

        url = f"https://gitlab.example.test{_HELP_PATH}"
        ui_logs = result[FlowStateKeys.UI_CHAT_LOG]
        assert ui_logs[0]["content"] == IMAGE_REJECTED_UI_MESSAGE.format(url=url)

    @pytest.mark.parametrize(
        "verdict",
        [
            pytest.param(True, id="known_to_read_images"),
            pytest.param(False, id="declared_text_only"),
        ],
    )
    @pytest.mark.asyncio
    async def test_known_image_support_gets_the_file_advice_not_the_pointer(
        self,
        agent_node,
        base_flow_state,
        component_name,
        mock_prompt,
        mock_ai_message,
        one_round,
        vision_verdict,
        verdict,
        _mock_get_vars_from_state,
        _mock_predefined_runtime_variables,
    ):
        """A model known to read images rejected the file; a declared one needs no pointer."""
        self._as_custom_model(mock_prompt)
        vision_verdict.return_value = verdict
        mock_prompt.ainvoke = AsyncMock(
            side_effect=[_image_limit_error(_IMAGE_INPUT_MESSAGE), mock_ai_message]
        )

        with patch(self._METRICS):
            result = await self._run(
                agent_node, base_flow_state, component_name, one_round
            )

        vision_verdict.assert_called_once_with(
            "Mistral-7B-Instruct-v0.3", "custom_openai"
        )
        assert FlowStateKeys.UI_CHAT_LOG not in result
        saved = result["conversation_history"][component_name]
        assert saved[-2] == HumanMessage(content=IMAGE_REJECTED_LATEST_MESSAGE)

    @pytest.mark.asyncio
    async def test_managed_model_rejection_is_counted_but_stays_silent(
        self,
        agent_node,
        base_flow_state,
        component_name,
        mock_prompt,
        mock_ai_message,
        one_round,
        vision_verdict,
        _mock_get_vars_from_state,
        _mock_predefined_runtime_variables,
    ):
        """``requested_model`` is unset for a GitLab-managed model: no declaration exists, so no pointer."""
        mock_prompt.ainvoke = AsyncMock(
            side_effect=[_image_limit_error(_IMAGE_INPUT_MESSAGE), mock_ai_message]
        )

        with patch(self._METRICS) as metrics:
            result = await self._run(
                agent_node, base_flow_state, component_name, one_round
            )

        vision_verdict.assert_not_called()
        assert FlowStateKeys.UI_CHAT_LOG not in result
        saved = result["conversation_history"][component_name]
        assert saved[-2] == HumanMessage(content=IMAGE_REJECTED_LATEST_MESSAGE)
        assert metrics.count_image_fallback.call_count == 1
        assert metrics.count_image_fallback.call_args.kwargs["kind"] == "image_input"

    @pytest.mark.asyncio
    async def test_a_wrap_up_rejection_looks_up_the_wrap_up_model(
        self,
        mock_prompt,
        make_agent_node,
        state_at_limit,
        component_name,
        one_round,
        vision_verdict,
        _mock_get_vars_from_state,
        _mock_predefined_runtime_variables,
    ):
        """Past max_cycles the wrap-up prompt makes the call, so its model decides the pointer."""
        self._as_custom_model(mock_prompt)
        wrap_up_prompt = Mock(spec=Prompt)
        wrap_up_prompt.requested_model = "wrap-up-model"
        wrap_up_prompt.reported_model_name = "wrap-up-model"
        wrap_up_prompt.model_vendor = "hosted_vllm"
        final_message = AIMessage(
            content="",
            tool_calls=[
                {
                    "id": "final",
                    "name": "final_response_tool",
                    "args": {"final_response": "Done"},
                }
            ],
        )
        final_message.response_metadata = {}
        wrap_up_prompt.ainvoke = AsyncMock(
            side_effect=[_image_limit_error(_IMAGE_INPUT_MESSAGE), final_message]
        )
        state_at_limit["conversation_history"] = {component_name: one_round}

        with patch(self._METRICS):
            await make_agent_node(
                response_schema=AgentFinalOutput,
                wrap_up_prompt=WrapUpPrompt(prompt=wrap_up_prompt),
            ).run(state_at_limit)

        vision_verdict.assert_called_once_with("wrap-up-model", "hosted_vllm")

    @pytest.mark.asyncio
    async def test_a_rejection_that_does_not_name_images_gets_no_pointer(
        self,
        agent_node,
        base_flow_state,
        component_name,
        mock_prompt,
        mock_ai_message,
        one_round,
        _mock_get_vars_from_state,
        _mock_predefined_runtime_variables,
    ):
        """A context-window 400 clears once the images are gone, yet says nothing about image support."""
        self._as_custom_model(mock_prompt)
        mock_prompt.ainvoke = AsyncMock(
            side_effect=[_image_limit_error(_CONTEXT_WINDOW_MESSAGE), mock_ai_message]
        )

        with patch(self._METRICS) as metrics:
            result = await self._run(
                agent_node, base_flow_state, component_name, one_round
            )

        assert FlowStateKeys.UI_CHAT_LOG not in result
        saved = result["conversation_history"][component_name]
        assert saved[-2] == HumanMessage(content=IMAGE_REJECTED_LATEST_MESSAGE)
        assert metrics.count_image_fallback.call_args.kwargs["kind"] == "unclassified"

    @pytest.mark.asyncio
    async def test_size_limit_rejection_is_counted_without_a_pointer(
        self,
        agent_node,
        base_flow_state,
        component_name,
        mock_prompt,
        mock_ai_message,
        one_round,
        _mock_get_vars_from_state,
        _mock_predefined_runtime_variables,
    ):
        """A many-image or oversize limit is a provider rule, not a missing declaration, even on a custom model."""
        self._as_custom_model(mock_prompt)
        mock_prompt.ainvoke = AsyncMock(
            side_effect=[_image_limit_error(_ONE_IMAGE_MESSAGE), mock_ai_message]
        )

        with patch(self._METRICS) as metrics:
            result = await self._run(
                agent_node, base_flow_state, component_name, one_round
            )

        assert FlowStateKeys.UI_CHAT_LOG not in result
        saved = result["conversation_history"][component_name]
        assert "/help/" not in saved[-2].content
        assert metrics.count_image_fallback.call_args.kwargs["kind"] == "single_image"

    @pytest.mark.asyncio
    async def test_a_second_rejection_in_the_same_node_adds_no_second_line(
        self,
        agent_node,
        base_flow_state,
        component_name,
        mock_prompt,
        mock_ai_message,
        _mock_get_vars_from_state,
        _mock_predefined_runtime_variables,
    ):
        self._as_custom_model(mock_prompt)
        two_rounds = [
            HumanMessage(
                content=[
                    {"type": "text", "text": "fix what the screenshot shows"},
                    image_content_block(base64="aW1n", mime_type="image/png"),
                ]
            ),
            AIMessage(
                content="", tool_calls=[{"id": "a", "name": "read_file", "args": {}}]
            ),
            _image_tool_message("a"),
        ]
        mock_prompt.ainvoke = AsyncMock(
            side_effect=[
                _image_limit_error(_IMAGE_INPUT_MESSAGE),
                _image_limit_error(_IMAGE_INPUT_MESSAGE),
                mock_ai_message,
            ]
        )

        with patch(self._METRICS) as metrics:
            result = await self._run(
                agent_node, base_flow_state, component_name, two_rounds
            )

        assert mock_prompt.ainvoke.call_count == 3
        assert len(result[FlowStateKeys.UI_CHAT_LOG]) == 1
        assert metrics.count_image_fallback.call_count == 2
        assert agent_node._pending_ui_logs == []
        saved = result["conversation_history"][component_name]
        assert [m.content for m in saved if isinstance(m, HumanMessage)][1:] == [
            IMAGE_REJECTED_LATEST_CUSTOM_MESSAGE.format(url=_HELP_URL),
            IMAGE_REJECTED_SEEN_CUSTOM_MESSAGE.format(url=_HELP_URL),
        ]


class TestAgentNodeImageFallbackCounter:
    _METRICS = (
        "duo_workflow_service.agent_platform.v1.components.agent.nodes.agent_node."
        "duo_workflow_metrics"
    )

    @staticmethod
    def _one_image_round() -> list:
        return [
            HumanMessage(content="describe the screenshot"),
            AIMessage(
                content="", tool_calls=[{"id": "a", "name": "read_file", "args": {}}]
            ),
            _image_tool_message("a"),
        ]

    @pytest.mark.parametrize(
        ("error", "kind"),
        [
            pytest.param(_image_limit_error(), "request", id="many_image_400"),
            pytest.param(
                _image_limit_error("request too large", status_code=413),
                "request",
                id="413",
            ),
            pytest.param(
                _image_limit_error(_ONE_IMAGE_MESSAGE), "single_image", id="one_image"
            ),
            pytest.param(
                _image_limit_error(_IMAGE_INPUT_MESSAGE),
                "image_input",
                id="image_input",
            ),
            pytest.param(
                _image_limit_error(_INVENTED_MESSAGE),
                "unclassified",
                id="unclassified",
            ),
        ],
    )
    @pytest.mark.asyncio
    async def test_every_retry_without_images_is_counted(
        self,
        agent_node,
        base_flow_state,
        component_name,
        mock_prompt,
        mock_ai_message,
        error,
        kind,
        _mock_get_vars_from_state,
        _mock_predefined_runtime_variables,
    ):
        """Labels: flow type, rejection kind, and the prompt's model name and vendor."""
        mock_prompt.reported_model_name = "Mistral-7B-Instruct-v0.3"
        mock_prompt.model_vendor = "custom_openai"
        mock_prompt.ainvoke = AsyncMock(side_effect=[error, mock_ai_message])
        base_flow_state["conversation_history"] = {
            component_name: self._one_image_round()
        }

        with patch(self._METRICS) as metrics:
            await agent_node.run(base_flow_state)

        metrics.count_image_fallback.assert_called_once_with(
            flow_type=agent_node._tracker.flow_type.value,
            kind=kind,
            model_name="Mistral-7B-Instruct-v0.3",
            model_vendor="custom_openai",
        )

    @pytest.mark.asyncio
    async def test_each_retry_is_counted_with_its_own_kind(
        self,
        agent_node,
        base_flow_state,
        component_name,
        mock_prompt,
        mock_ai_message,
        _mock_get_vars_from_state,
        _mock_predefined_runtime_variables,
    ):
        """Each retry is counted with the kind of its own rejection."""
        mock_prompt.ainvoke = AsyncMock(
            side_effect=[
                _image_limit_error(_MANY_IMAGES_MESSAGE),
                _image_limit_error(_ONE_IMAGE_MESSAGE),
                mock_ai_message,
            ]
        )
        base_flow_state["conversation_history"] = {
            component_name: [
                *self._one_image_round(),
                AIMessage(
                    content="",
                    tool_calls=[{"id": "b", "name": "read_file", "args": {}}],
                ),
                _image_tool_message("b"),
            ]
        }

        with patch(self._METRICS) as metrics:
            await agent_node.run(base_flow_state)

        assert [
            c.kwargs["kind"] for c in metrics.count_image_fallback.call_args_list
        ] == ["request", "single_image"]

    @pytest.mark.asyncio
    async def test_a_wrap_up_rejection_is_labelled_from_the_wrap_up_prompt(
        self,
        mock_prompt,
        make_agent_node,
        state_at_limit,
        component_name,
        _mock_get_vars_from_state,
        _mock_predefined_runtime_variables,
    ):
        """Past max_cycles the wrap-up prompt makes the call, so its labels are the ones counted."""
        mock_prompt.reported_model_name = "main-model"
        wrap_up_prompt = Mock(spec=Prompt)
        wrap_up_prompt.reported_model_name = "wrap-up-model"
        wrap_up_prompt.model_vendor = "custom_openai"
        final_message = AIMessage(
            content="",
            tool_calls=[
                {
                    "id": "final",
                    "name": "final_response_tool",
                    "args": {"final_response": "Done"},
                }
            ],
        )
        final_message.response_metadata = {}
        wrap_up_prompt.ainvoke = AsyncMock(
            side_effect=[_image_limit_error(_MANY_IMAGES_MESSAGE), final_message]
        )
        state_at_limit["conversation_history"] = {
            component_name: self._one_image_round()
        }

        with patch(self._METRICS) as metrics:
            await make_agent_node(
                response_schema=AgentFinalOutput,
                wrap_up_prompt=WrapUpPrompt(prompt=wrap_up_prompt),
            ).run(state_at_limit)

        mock_prompt.ainvoke.assert_not_called()
        metrics.count_image_fallback.assert_called_once()
        labels = metrics.count_image_fallback.call_args.kwargs
        assert (labels["model_name"], labels["model_vendor"]) == (
            "wrap-up-model",
            "custom_openai",
        )


class TestAgentNodeSelfHostedBilling:
    """Self-hosted billing charges an LLM call once, however many times the agent retries it."""

    @pytest.fixture(name="billing_outbox")
    def billing_outbox_fixture(self):
        outbox = Mock(spec=Outbox)
        outbox.put_action_and_wait_for_response = AsyncMock()
        return outbox

    @pytest.fixture(name="reply_with")
    def reply_with_fixture(self, mock_prompt, billing_outbox):
        """Make the prompt run the billing callback before each reply, as `Prompt.ainvoke` does."""
        billing = SelfHostedBillingPromptCallbackHandler(
            "test-workflow",
            GLReportingEventContext.from_workflow_definition("software_development"),
            billing_outbox,
        )

        def reply_with(*replies):
            pending = iter(replies)

            async def ainvoke(**_kwargs):
                await billing.on_before_llm_call()
                reply = next(pending)
                if isinstance(reply, Exception):
                    raise reply
                return reply

            mock_prompt.ainvoke = AsyncMock(side_effect=ainvoke)

        return reply_with

    @pytest.fixture(name="_no_retry_delay")
    def _no_retry_delay_fixture(self):
        with patch(
            "duo_workflow_service.errors.error_handler.asyncio.sleep", new=AsyncMock()
        ):
            yield

    @staticmethod
    def _truncated(message: AIMessage) -> AIMessage:
        truncated = copy.copy(message)
        truncated.response_metadata = {"finish_reason": "length"}
        truncated.tool_calls = []
        return truncated

    @pytest.mark.parametrize(
        "error",
        [
            pytest.param(
                APIStatusError(
                    "Rate limit exceeded", response=Mock(status_code=429), body=None
                ),
                id="anthropic_rate_limit",
            ),
            pytest.param(
                litellm.RateLimitError(
                    message="Rate limit exceeded",
                    llm_provider="fireworks_ai",
                    model="test-model",
                ),
                id="litellm_rate_limit",
            ),
            pytest.param(
                litellm.InternalServerError(
                    message="Internal server error",
                    llm_provider="fireworks_ai",
                    model="test-model",
                ),
                id="litellm_internal_server_error",
            ),
        ],
    )
    @pytest.mark.asyncio
    async def test_bills_once_when_a_retry_succeeds(
        self,
        agent_node,
        base_flow_state,
        mock_prompt,
        mock_ai_message,
        billing_outbox,
        reply_with,
        error,
        _no_retry_delay,
    ):
        reply_with(error, error, mock_ai_message)

        await agent_node.run(base_flow_state)

        assert mock_prompt.ainvoke.call_count == 3
        billing_outbox.put_action_and_wait_for_response.assert_called_once()

    @pytest.mark.asyncio
    async def test_bills_once_when_every_retry_fails(
        self,
        agent_node,
        base_flow_state,
        mock_prompt,
        billing_outbox,
        reply_with,
        _no_retry_delay,
    ):
        rate_limit = APIStatusError(
            "Rate limit exceeded", response=Mock(status_code=429), body=None
        )
        reply_with(*[rate_limit] * 4)

        with pytest.raises(ModelError):
            await agent_node.run(base_flow_state)

        assert mock_prompt.ainvoke.call_count == 4
        billing_outbox.put_action_and_wait_for_response.assert_called_once()

    @pytest.mark.asyncio
    async def test_bills_once_when_the_request_is_retried_without_images(
        self,
        agent_node,
        base_flow_state,
        component_name,
        mock_prompt,
        mock_ai_message,
        billing_outbox,
        reply_with,
    ):
        base_flow_state["conversation_history"] = {
            component_name: [
                HumanMessage(
                    content=[
                        {"type": "text", "text": "fix what the screenshot shows"},
                        image_content_block(base64="aW1n", mime_type="image/png"),
                    ]
                )
            ]
        }
        reply_with(_image_limit_error(), mock_ai_message)

        await agent_node.run(base_flow_state)

        assert mock_prompt.ainvoke.call_count == 2
        billing_outbox.put_action_and_wait_for_response.assert_called_once()

    @pytest.mark.asyncio
    async def test_bills_each_call_after_the_model_replies(
        self,
        agent_node,
        base_flow_state,
        mock_prompt,
        mock_ai_message,
        billing_outbox,
        reply_with,
        _no_retry_delay,
    ):
        rate_limit = APIStatusError(
            "Rate limit exceeded", response=Mock(status_code=429), body=None
        )
        truncated = self._truncated(mock_ai_message)
        reply_with(rate_limit, truncated, truncated, mock_ai_message)

        await agent_node.run(base_flow_state)

        # Call 1 is billed and fails. Call 2 repeats it, so it is free.
        # Calls 3 and 4 follow a model reply, so each one is billed.
        assert mock_prompt.ainvoke.call_count == 4
        assert billing_outbox.put_action_and_wait_for_response.call_count == 3


class _FakeModel(FakeMessagesListChatModel):
    """A fake that also answers what the prompt layer asks of a real model."""

    @property
    def _identifying_params(self) -> dict[str, Any]:
        return {"model": "fake-model"}


def _messages(*texts: str, recipient: str | None = None) -> list[InboundMessage]:
    messages = [
        inbound_message(
            id=f"m{index}",
            content=[{"type": "text", "text": text}],
            sender=User(),
            recipient=recipient,
        )
        for index, text in enumerate(texts)
    ]

    return [message for message in messages if not isinstance(message, InvalidInput)]


def _inbox(*messages: InboundMessage) -> RunInbox:
    inbox = RunInbox()
    for message in messages:
        inbox.put(message)

    return inbox


def _prompt(
    template: dict[str, Any], reply: AIMessage = AIMessage(content="answer")
) -> Prompt:
    config = PromptConfig(
        name="test_prompt",
        unit_primitive="duo_agent_platform",
        template=Template(**template),
    )
    model = _FakeModel(responses=[reply])

    return Prompt(
        model_provider=ModelClassProvider.ANTHROPIC,
        model_factory=lambda **_: model,  # type: ignore[arg-type]
        config=config,
    )


class TestTheAgentRendersWhatItReceives:
    """The agent is attached to a real `StateGraph`, and the inbox reaches it as the run's runtime context."""

    @pytest.fixture(name="build_node")
    def build_node_fixture(self, prompt):
        def build(**kwargs):
            kwargs.setdefault("prompt", prompt)
            node = AgentNode(
                tracker=WorkflowEventTracker(
                    flow_id="flow-1",
                    flow_type=GLReportingEventContext.from_workflow_definition(
                        "software_development"
                    ),
                    internal_event_client=None,
                ),
                name="agent#agent",
                inputs=[],
                conversation_history_key=RuntimeIOKey(
                    alias="conversation_history",
                    factory=lambda _: IOKey(
                        target="conversation_history", subkeys=["agent"]
                    ),
                ),
                invoke_config={},
                optimizer_pipeline=_NoOptimizer(),
                **kwargs,
            )
            # What a top-level component gives its agent.
            node.claimant = lambda _state: Claimant(
                recipient=Address.of("agent"), accepts_unaddressed=True
            )

            return node

        return build

    @pytest.fixture(name="node")
    def node_fixture(self, build_node):
        return build_node()

    @pytest.fixture(name="prompt")
    def prompt_fixture(self):
        return _prompt(
            {
                "system": "instructions",
                "message": "<msg>{{ inbound_messages.text }}</msg>",
            }
        )

    @staticmethod
    def _state(history: list[Any] | None = None) -> dict[str, Any]:
        return {
            FlowStateKeys.CONVERSATION_HISTORY: {"agent": history or []},
            FlowStateKeys.CONTEXT: {},
            FlowStateKeys.STATUS: "Execution",
        }

    @staticmethod
    async def _run(node: AgentNode, state: dict[str, Any], inbox: RunInbox | None):
        graph = StateGraph(FlowState, context_schema=RunInbox)
        graph.add_node("agent", node.run)
        graph.add_edge(START, "agent")
        graph.add_edge("agent", END)

        return await graph.compile().ainvoke(cast(FlowState, state), context=inbox)

    @staticmethod
    def _texts(result: dict[str, Any]) -> list[str]:
        return [m.text for m in result[FlowStateKeys.CONVERSATION_HISTORY]["agent"]]

    @pytest.mark.asyncio
    async def test_it_renders_what_it_claimed_from_the_inbox(self, node):
        inbox = _inbox(*_messages("fix the pipeline"))

        result = await self._run(node, self._state(), inbox)

        assert self._texts(result) == ["<msg>fix the pipeline</msg>", "answer"]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "senders,framework_written",
        [
            ([User()], False),
            ([Component(name="supervisor")], True),
            ([Component(name="supervisor"), User()], False),
        ],
        ids=["the_user", "a_component", "a_component_and_the_user"],
    )
    async def test_a_render_with_nothing_from_the_user_is_marked_as_the_frameworks(
        self, node, senders, framework_written
    ):
        """The auto mode classifier never reads a supervisor's delegation as the user's reply."""
        inbox = _inbox(
            *(
                Message(
                    id=f"m{index}",
                    content=(TextPart(type="text", text="post them"),),
                    sender=sender,
                )
                for index, sender in enumerate(senders)
            )
        )

        result = await self._run(node, self._state(), inbox)

        rendered = result[FlowStateKeys.CONVERSATION_HISTORY]["agent"][0]
        assert isinstance(rendered, HumanMessage)
        assert (
            rendered.additional_kwargs.get(FRAMEWORK_WRITTEN_KWARG, False)
            is framework_written
        )

    @pytest.mark.asyncio
    async def test_it_renders_every_pending_message_together(self, node):
        inbox = _inbox(*_messages("fix the pipeline", "on my branch"))

        result = await self._run(node, self._state(), inbox)

        assert self._texts(result) == [
            "<msg>fix the pipeline\n\non my branch</msg>",
            "answer",
        ]

    @staticmethod
    def _recovering(history: list[Any]) -> dict[str, Any]:
        return {
            **TestTheAgentRendersWhatItReceives._state(history),
            FlowStateKeys.STATUS: WorkflowStatusEnum.RECOVERY,
        }

    @pytest.mark.asyncio
    async def test_a_subagent_yields_while_the_turn_is_being_recovered(self, node):
        # The component says it is a subagent: the message that recovers the turn is its supervisor's.
        node.is_subagent = True
        inbox = _inbox(*_messages("fix the pipeline"))

        result = await self._run(
            node, self._recovering([HumanMessage(content="hi")]), inbox
        )

        # It did not call the model, and it wrote nothing: its history is as it was and nothing was claimed.
        assert result[FlowStateKeys.CONVERSATION_HISTORY]["agent"][0].text == "hi"
        assert len(result[FlowStateKeys.CONVERSATION_HISTORY]["agent"]) == 1
        assert result[FlowStateKeys.STATUS] == WorkflowStatusEnum.RECOVERY
        assert inbox.claim(TaskId("later"), Claimant(accepts_unaddressed=True))

    @pytest.mark.asyncio
    async def test_an_agent_that_is_not_a_subagent_reads_the_message_and_ends_the_recovery(
        self, node
    ):
        # It is the next agent to run, so the message is its own: it claims it, answers, and the turn is running again.
        # The node has no cycle budget, so ending the recovery is the agent's own step and not a side effect of counting.
        node.is_subagent = False
        inbox = _inbox(*_messages("fix the pipeline"))

        result = await self._run(
            node, self._recovering([HumanMessage(content="hi")]), inbox
        )

        assert self._texts(result) == ["hi", "<msg>fix the pipeline</msg>", "answer"]
        assert result[FlowStateKeys.STATUS] == WorkflowStatusEnum.EXECUTION

    @pytest.mark.asyncio
    async def test_a_subagent_that_is_not_recovering_runs_as_before(self, node):
        # The status is what says so, and a waiting message in the inbox isn't: a steer is for whoever claims it.
        node.is_subagent = True
        node.claimant = lambda _state: Claimant(recipient=Address.of("agent"))
        inbox = _inbox(*_messages("use bar"))

        result = await self._run(node, self._state([HumanMessage(content="hi")]), inbox)

        assert self._texts(result) == ["hi", "answer"]

    @staticmethod
    def _open_call() -> AIMessage:
        return AIMessage(
            content="",
            tool_calls=[{"id": "call-1", "name": "a_tool", "args": {"body": "foo"}}],
        )

    @staticmethod
    def _ui_history() -> UIHistory:
        """The node's own history, which the settler logs into."""
        return UIHistory(
            events=[UILogEventsAgent.ON_TOOL_EXECUTION_FAILED],
            writer_class=agent_tools_ui_log_writer_class(component_name="agent"),
        )

    @staticmethod
    def _settler() -> InterruptedCallSettler:
        """The settler a component builds for the chat surface, over the keys the node reads its history through."""
        tool = Mock(spec=BaseTool)
        tool.name = "a_tool"
        return InterruptedCallSettler(
            toolset={tool.name: tool},
            conversation_history_key=RuntimeIOKey(
                alias="conversation_history",
                factory=lambda _: IOKey(
                    target="conversation_history", subkeys=["agent"]
                ),
            ),
            session_id_key=DEFAULT_SESSION_ID_KEY,
            ui_chat_log_key=IOKey(target="ui_chat_log", optional=True),
        )

    @staticmethod
    def _cards(result: dict[str, Any]) -> list[tuple[str, ToolStatus]]:
        return [
            (entry["message_id"], entry["status"])
            for entry in result.get(FlowStateKeys.UI_CHAT_LOG, [])
            if entry["message_type"] == MessageTypeEnum.TOOL
        ]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "status,settled",
        [
            # The stop landed before any node touched the call, so its card is still pending: the agent settles it.
            (WorkflowStatusEnum.RECOVERY, True),
            # A call that is open while the turn runs is the tool node's to answer.
            (WorkflowStatusEnum.EXECUTION, False),
        ],
        ids=["recovering", "not_recovering"],
    )
    async def test_the_agent_settles_the_cards_of_calls_the_stopped_turn_left_open_only_when_recovering(
        self, build_node, status, settled
    ):
        node = build_node(
            ui_history=self._ui_history(), interrupted_call_settler=self._settler()
        )
        state = {
            **self._state([HumanMessage(content="hi"), self._open_call()]),
            FlowStateKeys.STATUS: status,
        }

        result = await self._run(node, state, _inbox(*_messages("use bar")))

        assert self._cards(result) == (
            [("call-1", ToolStatus.FAILURE)] if settled else []
        )

    @pytest.mark.asyncio
    async def test_the_settled_cards_come_before_what_the_agent_logs_for_its_own_reply(
        self, build_node
    ):
        # Settling closes the last cycle of the turn that stopped, so it is the first thing a recovering agent does.
        ui_history = self._ui_history()
        ui_history.events.append(UILogEventsAgent.ON_AGENT_REASONING)
        node = build_node(
            prompt=_prompt(
                {"system": "instructions", "message": "{{ inbound_messages.text }}"},
                AIMessage(
                    content="thinking",
                    tool_calls=[{"id": "call-2", "name": "a_tool", "args": {}}],
                ),
            ),
            ui_history=ui_history,
            interrupted_call_settler=self._settler(),
        )
        state = self._recovering([HumanMessage(content="hi"), self._open_call()])

        result = await self._run(node, state, _inbox(*_messages("use bar")))

        entries = result[FlowStateKeys.UI_CHAT_LOG]
        assert (entries[0]["message_type"], entries[0]["message_id"]) == (
            MessageTypeEnum.TOOL,
            "call-1",
        )
        assert [e["message_type"] for e in entries[1:]] == [MessageTypeEnum.AGENT]

    @pytest.mark.asyncio
    async def test_a_subagent_settles_the_cards_when_it_steps_aside(self, build_node):
        # It leaves the message to its supervisor and never reaches the model, so nothing else would settle them.
        node = build_node(
            ui_history=self._ui_history(), interrupted_call_settler=self._settler()
        )
        node.is_subagent = True
        state = self._recovering([HumanMessage(content="hi"), self._open_call()])

        result = await self._run(node, state, _inbox(*_messages("use bar")))

        assert self._cards(result) == [("call-1", ToolStatus.FAILURE)]

    @pytest.mark.asyncio
    async def test_an_agent_that_was_not_recovering_leaves_the_status_alone(self, node):
        result = await self._run(
            node, self._state([HumanMessage(content="hi")]), _inbox()
        )

        assert result[FlowStateKeys.STATUS] == "Execution"

    @pytest.mark.asyncio
    async def test_an_agent_no_component_gave_a_claimant_fails_the_run(self, node):
        # Its prompt renders messages, so running on would drop them without a word.
        node.claimant = None
        inbox = _inbox(*_messages("fix the pipeline"))

        with pytest.raises(RuntimeError, match="gave it no claimant"):
            await self._run(node, self._state(), inbox)

        assert inbox.claim(TaskId("later"), Claimant(accepts_unaddressed=True))

    @pytest.mark.asyncio
    async def test_a_claim_with_no_text_renders_nothing(self, node):
        # An approval with no feedback. The author's framing would render around nothing, so nothing is rendered.
        approval = Answer(
            id="approval", in_reply_to="question-1", decision=Decision(choice="approve")
        )
        node.claimant = lambda _state: Claimant(in_reply_to="question-1")

        result = await self._run(
            node, self._state([HumanMessage(content="hi")]), _inbox(approval)
        )

        assert self._texts(result) == ["hi", "answer"]

    @pytest.mark.asyncio
    async def test_a_message_is_claimed_once_per_run(self, node):
        inbox = _inbox(*_messages("fix the pipeline"))

        await self._run(node, self._state(), inbox)
        second = await self._run(node, self._state(), inbox)

        # A new task finds nothing left: the first one claimed it.
        assert self._texts(second) == ["answer"]

    @pytest.mark.asyncio
    async def test_it_leaves_history_alone_when_nothing_arrived(self, node):
        result = await self._run(
            node, self._state([HumanMessage(content="hi")]), _inbox()
        )

        assert self._texts(result) == ["hi", "answer"]

    @pytest.mark.asyncio
    async def test_it_runs_without_an_inbox(self, node):
        result = await self._run(node, self._state([HumanMessage(content="hi")]), None)

        assert self._texts(result) == ["hi", "answer"]

    @pytest.mark.asyncio
    async def test_it_leaves_a_message_addressed_elsewhere_in_the_inbox(self, node):
        inbox = _inbox(*_messages("for the reviewer", recipient="reviewer"))

        result = await self._run(node, self._state([HumanMessage(content="hi")]), inbox)

        assert self._texts(result) == ["hi", "answer"]

    @pytest.mark.asyncio
    async def test_it_claims_a_message_addressed_to_its_component(self, node):
        inbox = _inbox(*_messages("for the agent", recipient="agent"))

        result = await self._run(node, self._state(), inbox)

        assert self._texts(result) == ["<msg>for the agent</msg>", "answer"]

    @pytest.mark.asyncio
    async def test_an_old_format_prompt_leaves_a_pending_message_alone(self, node):
        # It renders the first message itself, from `goal`, so it must not get it a second time.
        node.claimant = None
        node._prompt = Prompt(  # pylint: disable=protected-access
            model_provider=ModelClassProvider.ANTHROPIC,
            model_factory=lambda **_: _FakeModel(
                responses=[AIMessage(content="answer")]
            ),
            config=PromptConfig(
                name="old",
                unit_primitive="duo_agent_platform",
                prompt_template={"system": "x"},
            ),
        )
        inbox = _inbox(*_messages("fix the pipeline"))

        result = await self._run(node, self._state([HumanMessage(content="hi")]), inbox)

        assert self._texts(result) == ["hi", "answer"]
        # Still pending, for a component whose prompt does render it.
        assert inbox.claim(TaskId("later"), Claimant(accepts_unaddressed=True))

    _OUTCOME_KEY = RuntimeIOKey(
        alias="outcome",
        factory=lambda _: IOKey(
            target="context", subkeys=["supervisor", "agent", "1", "outcome"]
        ),
    )

    @classmethod
    def _subagent(cls, node: AgentNode) -> AgentNode:
        """What a supervisor's binding gives the agent: it runs for the supervisor and reads its outcome."""
        node.is_subagent = True
        node.outcome_key = cls._OUTCOME_KEY
        return node

    @classmethod
    def _after(cls, outcome: str | None, history: list[Any]) -> dict[str, Any]:
        """A state whose subsession's last delegation ended with `outcome`, or is still running for `None`."""
        return {
            **cls._state(history),
            FlowStateKeys.CONTEXT: {
                "supervisor": {"agent": {"1": {"outcome": outcome}}}
            },
        }

    @staticmethod
    def _outcome(result: dict[str, Any]) -> Any:
        return result[FlowStateKeys.CONTEXT]["supervisor"]["agent"]["1"]["outcome"]

    _PRIOR = [HumanMessage(content="first task"), AIMessage(content="done")]

    @pytest.mark.parametrize(
        "state",
        [
            pytest.param(lambda cls: cls._state(), id="first_delegation"),
            pytest.param(
                lambda cls: cls._after("answered", cls._PRIOR), id="after_an_answer"
            ),
            pytest.param(
                lambda cls: cls._after("undelivered", cls._PRIOR),
                id="after_an_undelivered_one",
            ),
        ],
    )
    @pytest.mark.asyncio
    async def test_a_delegation_that_starts_with_nothing_to_claim_is_handed_back_undelivered(
        self, node, state
    ):
        result = await self._run(
            self._subagent(node), state(TestTheAgentRendersWhatItReceives), _inbox()
        )

        assert self._outcome(result) == "undelivered"
        # The model wasn't called: nothing was added to the history.
        assert (
            result[FlowStateKeys.CONVERSATION_HISTORY]["agent"]
            == (
                state(TestTheAgentRendersWhatItReceives)[
                    FlowStateKeys.CONVERSATION_HISTORY
                ]["agent"]
            )
        )

    _GOAL_KEY = IOKey(
        target="context", subkeys=["supervisor", "agent", "1", "goal"], optional=True
    )

    @classmethod
    def _with_goal(
        cls, goal: str, outcome: str | None = None, history: list[Any] | None = None
    ) -> dict[str, Any]:
        """A state whose subsession has `goal`, the task of its first delegation."""
        return {
            **cls._state(history),
            FlowStateKeys.CONTEXT: {
                "supervisor": {"agent": {"1": {"goal": goal, "outcome": outcome}}}
            },
        }

    @pytest.mark.asyncio
    async def test_a_first_delegation_with_nothing_to_claim_is_read_from_its_goal(
        self, node
    ):
        # The run that put the delegation in the inbox stopped before the agent stored its render.
        node = self._subagent(node)
        node.goal_key = self._GOAL_KEY

        result = await self._run(node, self._with_goal("first task"), _inbox())

        assert self._texts(result) == ["<msg>first task</msg>", "answer"]
        assert self._outcome(result) is None

    @pytest.mark.parametrize(
        "state",
        [
            pytest.param(lambda cls: cls._with_goal("  "), id="a_blank_goal"),
            pytest.param(
                # The goal is the first delegation's, which a recovery ended before the agent rendered it.
                lambda cls: cls._with_goal("first task", outcome="interrupted"),
                id="a_goal_whose_delegation_ended",
            ),
            pytest.param(
                lambda cls: cls._with_goal(
                    "first task", outcome="answered", history=cls._PRIOR
                ),
                id="a_later_delegation",
            ),
        ],
    )
    @pytest.mark.asyncio
    async def test_a_goal_that_isnt_the_delegation_that_starts_is_left_alone(
        self, node, state
    ):
        node = self._subagent(node)
        node.goal_key = self._GOAL_KEY

        result = await self._run(
            node, state(TestTheAgentRendersWhatItReceives), _inbox()
        )

        assert self._outcome(result) == "undelivered"

    @pytest.mark.asyncio
    async def test_a_delegation_that_starts_renders_what_it_claimed_and_clears_the_outcome(
        self, node
    ):
        inbox = _inbox(*_messages("now part two", recipient="agent"))

        result = await self._run(
            self._subagent(node),
            self._after(outcome="answered", history=self._PRIOR),
            inbox,
        )

        assert self._texts(result) == [
            "first task",
            "done",
            "<msg>now part two</msg>",
            "answer",
        ]
        assert self._outcome(result) is None

    @pytest.mark.asyncio
    async def test_its_own_loop_needs_nothing_to_claim(self, node):
        # Back from a tool or an approval: the delegation is already in the history, and the outcome was cleared.
        result = await self._run(
            self._subagent(node), self._after(None, self._PRIOR), _inbox()
        )

        assert self._texts(result) == ["first task", "done", "answer"]
        assert self._outcome(result) is None

    @pytest.mark.asyncio
    async def test_a_subagent_requires_nothing_without_an_inbox(self, node):
        # A run that delivers its input as it did before the inbox: the task isn't a message, so the agent requires none
        # and calls its model.
        result = await self._run(self._subagent(node), self._state(), None)

        assert self._texts(result) == ["answer"]

    @pytest.mark.asyncio
    async def test_a_subagent_on_the_old_prompt_format_requires_nothing(
        self, build_node
    ):
        # It reads its task from `goal`, and the supervisor puts nothing in the inbox for it.
        node = self._subagent(
            build_node(
                prompt=Prompt(
                    model_provider=ModelClassProvider.ANTHROPIC,
                    model_factory=lambda **_: _FakeModel(
                        responses=[AIMessage(content="answer")]
                    ),
                    config=PromptConfig(
                        name="old",
                        unit_primitive="duo_agent_platform",
                        prompt_template={"system": "x"},
                    ),
                )
            )
        )

        result = await self._run(node, self._state(), _inbox())

        assert self._texts(result) == ["answer"]


class _NoOptimizer:
    async def optimize(self, history):
        return history, []


class TestAgentNodeCompletionId:
    """A tool approval is answered by the ID of the completion it guards, so a run with an inbox stores one."""

    @pytest.fixture(autouse=True)
    def _a_prompt_that_renders_no_messages(self, mock_prompt):
        # The agent claims nothing, so only the completion is under test.
        mock_prompt.message_tpl = None

    @staticmethod
    def _stored(result, component_name) -> AIMessage:
        return result[FlowStateKeys.CONVERSATION_HISTORY][component_name][-1]

    @pytest.mark.asyncio
    async def test_a_completion_without_an_id_gets_one_in_a_run_with_an_inbox(
        self,
        mock_prompt,
        agent_node,
        base_flow_state,
        component_name,
        runtime_with_inbox,
        _mock_get_vars_from_state,
        _mock_predefined_runtime_variables,
    ):
        completion = _tool_call_completion()
        mock_prompt.ainvoke = AsyncMock(return_value=completion)

        result = await agent_node.run(base_flow_state, runtime_with_inbox())

        stored = self._stored(result, component_name)
        assert completion.id is None
        assert stored.id is not None and stored.id.startswith("ai-")
        assert stored.tool_calls == completion.tool_calls

    @pytest.mark.asyncio
    async def test_a_completion_with_an_empty_id_gets_one_in_a_run_with_an_inbox(
        self,
        mock_prompt,
        agent_node,
        base_flow_state,
        component_name,
        runtime_with_inbox,
        _mock_get_vars_from_state,
        _mock_predefined_runtime_variables,
    ):
        completion = _tool_call_completion()
        completion.id = ""
        mock_prompt.ainvoke = AsyncMock(return_value=completion)

        result = await agent_node.run(base_flow_state, runtime_with_inbox())

        stored = self._stored(result, component_name)
        assert stored.id.startswith("ai-")
        assert stored.tool_calls == completion.tool_calls

    @pytest.mark.asyncio
    async def test_a_completion_with_an_id_keeps_it(
        self,
        mock_prompt,
        agent_node,
        base_flow_state,
        component_name,
        runtime_with_inbox,
        _mock_get_vars_from_state,
        _mock_predefined_runtime_variables,
    ):
        completion = _tool_call_completion()
        completion.id = "msg_from_the_provider"
        mock_prompt.ainvoke = AsyncMock(return_value=completion)

        result = await agent_node.run(base_flow_state, runtime_with_inbox())

        assert self._stored(result, component_name) is completion
        assert completion.id == "msg_from_the_provider"

    @pytest.mark.asyncio
    async def test_a_run_without_an_inbox_stores_the_completion_as_it_came(
        self,
        mock_prompt,
        agent_node,
        base_flow_state,
        component_name,
        _mock_get_vars_from_state,
        _mock_predefined_runtime_variables,
    ):
        completion = _tool_call_completion()
        mock_prompt.ainvoke = AsyncMock(return_value=completion)

        result = await agent_node.run(base_flow_state)

        assert self._stored(result, component_name) is completion
        assert completion.id is None
