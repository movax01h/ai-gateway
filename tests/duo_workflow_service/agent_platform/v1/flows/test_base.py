# pylint: disable=too-many-lines
from contextlib import contextmanager
from typing import Annotated, Any, Callable, Optional, TypedDict
from unittest.mock import AsyncMock, MagicMock, Mock, patch
from uuid import uuid4

import pytest
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import CheckpointTuple
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.errors import GraphRecursionError
from langgraph.graph import START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.runtime import Runtime
from langgraph.types import Command, interrupt
from structlog.testing import capture_logs

from ai_gateway.model_selection.errors import ModelBoundaryRefusal
from ai_gateway.prompts.config.base import InMemoryPromptConfig
from ai_gateway.prompts.in_memory_registry import InMemoryPromptRegistry
from ai_gateway.response_schemas.config import InlineResponseSchemaConfig
from contract import contract_pb2
from duo_workflow_service.agent_platform.constants import RECURSION_LIMIT
from duo_workflow_service.agent_platform.core.inbox import (
    Answer,
    Claimant,
    Decision,
    Question,
    Reply,
    RunInbox,
    TaskId,
    TextPart,
    answer_or_pause,
    waiting_questions,
)
from duo_workflow_service.agent_platform.core.inbox.message import (
    InvalidInput,
    User,
    inbound_message,
)
from duo_workflow_service.agent_platform.utils.exceptions import (
    NotifiableAgentException,
)
from duo_workflow_service.agent_platform.v1.catalog import (
    AiCatalogAgent,
    CatalogItemRef,
    CatalogItems,
)
from duo_workflow_service.agent_platform.v1.catalog.transport import (
    FetchedCatalogAgents,
)
from duo_workflow_service.agent_platform.v1.components.base import (
    BaseComponent,
    EndComponent,
)
from duo_workflow_service.agent_platform.v1.flows.base import (
    _ENVELOPE_DEFAULT_CONSTRAINT,
    _ENVELOPE_DEFAULT_VERSION,
    Flow,
    MailboxRows,
    UserDecision,
)
from duo_workflow_service.agent_platform.v1.flows.flow_config import (
    FlowConfig,
    FlowConfigInput,
    FlowConfigMetadata,
)
from duo_workflow_service.agent_platform.v1.flows.inputs import CANCELLED_TURN_CATEGORY
from duo_workflow_service.agent_platform.v1.routers.router import Router
from duo_workflow_service.agent_platform.v1.state.base import (
    FlowEventType,
    merge_nested_dict,
)
from duo_workflow_service.checkpointer.content_retention import (
    ERROR_NOTICE_ID_PREFIX,
    reduce_ui_chat_log_entry,
)
from duo_workflow_service.checkpointer.gitlab_workflow import (
    GitLabWorkflow,
    WorkflowStatusEventEnum,
)
from duo_workflow_service.checkpointer.notifier import UserInterface
from duo_workflow_service.components.tools_registry import (
    _AGENT_PRIVILEGES,
    ToolsRegistry,
)
from duo_workflow_service.entities.state import (
    MessageTypeEnum,
    ToolStatus,
    UiChatLog,
    WorkflowStatusEnum,
)
from duo_workflow_service.errors.typing import (
    GENERIC_WORKFLOW_ERROR_MESSAGE,
    CheckpointFetchError,
    EnvelopeVersionMismatchException,
    InvalidRequestException,
    RequiredToolBlockedByAdministratorError,
    RunNotAdmittedError,
)
from duo_workflow_service.gitlab.gitlab_api import Namespace
from duo_workflow_service.gitlab.gitlab_instance_info_service import GitLabInstanceInfo
from duo_workflow_service.gitlab.mailbox import MAILBOX_CAPABILITY
from duo_workflow_service.interceptors.route.usage_billing import (
    PromptRegistrySelfHostedBillingSupport,
)
from duo_workflow_service.workflows import abstract_workflow
from duo_workflow_service.workflows.abstract_workflow import (
    AbstractWorkflow,
    GraphInvocation,
    TraceableException,
)
from duo_workflow_service.workflows.type_definitions import AdditionalContext
from lib.context import client_capabilities, gitlab_version
from lib.events import GLReportingEventContext
from lib.internal_events.context import (
    merge_request_url_context,
    pipeline_source_context,
)
from lib.version import resolve_version

_GATED_RUN: RunnableConfig = {"configurable": {"thread_id": "test-workflow-123"}}
_QUESTION = Question(in_reply_to="question-1", asker="agent")


def _merged(old: dict[str, Any], new: dict[str, Any]) -> dict[str, Any]:
    return {**old, **new}


def _appended(old: list[Answer], new: list[Answer]) -> list[Answer]:
    return old + new


class _GatedState(TypedDict, total=False):
    context: Annotated[dict[str, Any], _merged]
    answered: Annotated[list[Answer], _appended]


def _gated_graph(
    *, fails_before_its_gate: bool = False
) -> CompiledStateGraph[Any, Any, Any, Any]:
    """A graph whose one gate asks `_QUESTION`, after a step that can fail once before the gate is reached."""
    failures = iter(
        [RuntimeError("The step before the gate was lost.")]
        if fails_before_its_gate
        else []
    )

    async def work(state: _GatedState) -> _GatedState:
        for failure in failures:
            raise failure
        return {}

    async def gate(state: _GatedState, *, runtime: Runtime[RunInbox]) -> _GatedState:
        return {"answered": [answer_or_pause(runtime, _QUESTION)]}

    builder = StateGraph(_GatedState, context_schema=RunInbox)
    builder.add_node("work", work)
    builder.add_node("gate", gate)
    builder.add_edge(START, "work")
    builder.add_edge("work", "gate")
    return builder.compile(checkpointer=InMemorySaver())


async def _paused_at_its_gate() -> CompiledStateGraph[Any, Any, Any, Any]:
    graph = _gated_graph()
    await graph.ainvoke({"answered": []}, _GATED_RUN, context=RunInbox())
    return graph


async def _stopped_before_its_gate() -> CompiledStateGraph[Any, Any, Any, Any]:
    graph = _gated_graph(fails_before_its_gate=True)
    with pytest.raises(RuntimeError):
        await graph.ainvoke({"answered": []}, _GATED_RUN, context=RunInbox())
    return graph


def _graph_whose_gate_is_next(
    first_run: Callable[[], Any],
) -> CompiledStateGraph[Any, Any, Any, Any]:
    """A graph whose gate does `first_run` the first time it runs, and asks `_QUESTION` every time after."""
    runs = iter([first_run])

    async def gate(state: _GatedState, *, runtime: Runtime[RunInbox]) -> _GatedState:
        for run in runs:
            run()
        return {"answered": [answer_or_pause(runtime, _QUESTION)]}

    builder = StateGraph(_GatedState, context_schema=RunInbox)
    builder.add_node("gate", gate)
    builder.add_edge(START, "gate")
    return builder.compile(checkpointer=InMemorySaver())


async def _paused_before_gates_asked_questions() -> CompiledStateGraph[
    Any, Any, Any, Any
]:
    """A gate that paused with the plain string every gate paused with before it asked a question."""
    graph = _graph_whose_gate_is_next(
        lambda: interrupt("Workflow interrupted; waiting for tool approval.")
    )
    await graph.ainvoke({"answered": []}, _GATED_RUN, context=RunInbox())
    return graph


async def _stopped_as_its_gate_ran() -> CompiledStateGraph[Any, Any, Any, Any]:
    """A gate whose run was lost before its pause was saved, so the gate is still the next step."""

    def lost() -> None:
        raise RuntimeError("The gate was lost before it paused.")

    graph = _graph_whose_gate_is_next(lost)
    with pytest.raises(RuntimeError):
        await graph.ainvoke({"answered": []}, _GATED_RUN, context=RunInbox())
    return graph


def _approval(**approved: Any) -> contract_pb2.Approval:
    return contract_pb2.Approval(approval=contract_pb2.Approval.Approved(**approved))


def _rejection(message: str = "") -> contract_pb2.Approval:
    return contract_pb2.Approval(
        rejection=contract_pb2.Approval.Rejected(message=message)
    )


_AGENTS_MD_ITEM = AdditionalContext(
    category="user_rule",
    id="agents-md-user-instructions",
    content="# AGENTS.md content",
)


def _memory_item(content: str, kind: str = "user_memory") -> AdditionalContext:
    return AdditionalContext(
        category="user_rule",
        id=f"gitlab-{kind}",
        content=content,
        metadata={"kind": kind},
    )


_NO_MEMORY: dict[str, list[str]] = {"user_memory": [], "project_memory": []}


@pytest.mark.usefixtures("mock_duo_workflow_service_container")
class TestFlow:  # pylint: disable=too-many-public-methods
    """Test Flow class functionality."""

    def mock_component(self, name: str):
        mock_component = MagicMock(spec=BaseComponent)
        mock_component.name = name
        mock_component.__entry_hook__.return_value = f"{name}_entry_node"
        mock_component.max_iterations.return_value = 1
        mock_component.graph_steps.side_effect = lambda added_nodes: added_nodes
        return mock_component

    @contextmanager
    def mock_components(self, names: list[str]):
        mock_components = [self.mock_component(name) for name in names]

        with patch(
            "duo_workflow_service.agent_platform.v1.flows.graph_builder.load_component_class"
        ) as mock_load_class:
            mock_load_class.side_effect = [
                MagicMock(return_value=mock_comp) for mock_comp in mock_components
            ]
            yield mock_components

    @pytest.fixture(name="flow_type")
    def flow_type_fixture(self) -> GLReportingEventContext:
        return GLReportingEventContext.from_workflow_definition("chat")

    @pytest.fixture(name="mock_tools_registry")
    def mock_tools_registry_fixture(self):
        with patch(
            "duo_workflow_service.workflows.abstract_workflow.ToolsRegistry"
        ) as mock_tools_registry_class:
            mock_tools_registry = Mock()
            mock_tools_registry.toolset.return_value = []
            mock_tools_registry.mcp_tool_names.return_value = []
            mock_tools_registry_class.configure = AsyncMock(
                return_value=mock_tools_registry
            )
            yield mock_tools_registry

    @pytest.fixture(name="mock_flow_metadata")
    def mock_flow_metadata_fixture(self):
        """Fixture providing mock flow metadata."""
        return {
            "git_url": "https://gitlab.com/test/project",
            "git_sha": "abc123",
            "extended_logging": False,
        }

    @pytest.fixture(name="sample_flow_config_metadata")
    def sample_flow_config_metadata_fixture(self):
        return FlowConfigMetadata(
            entry_point="agent",
            inputs=[
                FlowConfigInput(
                    category="file",
                    input_schema={
                        "contents": {"type": "string"},
                        "file_name": {"type": "string"},
                    },
                ),
                FlowConfigInput(
                    category="snippet", input_schema={"snippet_str": {"type": "string"}}
                ),
            ],
        )

    @pytest.fixture(name="sample_flow_config")
    def sample_flow_config_fixture(self, sample_flow_config_metadata):
        """Fixture providing a sample flow configuration."""
        return FlowConfig(
            flow=sample_flow_config_metadata,
            components=[
                {
                    "name": "agent",
                    "type": "AgentComponent",
                    "inputs": ["context:goal"],
                    "prompt_id": "test/prompt",
                    "prompt_version": "v1",
                    "toolset": ["read_file"],
                },
            ],
            routers=[{"from": "agent", "to": "end"}],
            environment="ambient",
            version="v1",
        )

    @pytest.fixture(name="checkpoint_tuple")
    def checkpoint_tuple_fixture(self):
        """Fixture providing a CheckpointTuple for testing."""
        return CheckpointTuple(
            config={
                "configurable": {"thread_id": "123", "checkpoint_id": str(uuid4())}
            },
            checkpoint={
                "channel_values": {"status": WorkflowStatusEnum.NOT_STARTED},
                "id": str(uuid4()),
                "channel_versions": {},
                "pending_sends": [],
                "versions_seen": {},
                "ts": "",
                "v": 0,
            },
            metadata={"step": 0},
            parent_config={"configurable": {"thread_id": "123", "checkpoint_id": None}},
        )

    @pytest.fixture(name="flow_instance")
    def flow_instance_fixture(  # pylint: disable=unused-argument  # fixture-on-fixture ordering deps
        self,
        mock_flow_metadata,
        user,
        sample_flow_config,
        mock_checkpointer,
        mock_tools_registry,
        mock_state_graph,
        flow_type: GLReportingEventContext,
    ):
        """Fixture providing a Flow instance with mocked dependencies."""
        with (
            self.mock_components(["AgentComponent"]),
            patch("duo_workflow_service.agent_platform.v1.flows.graph_builder.Router"),
        ):
            flow = Flow(
                workflow_id="test-workflow-123",
                workflow_metadata=mock_flow_metadata,
                workflow_type=flow_type,
                user=user,
                config=sample_flow_config,
            )
            yield flow

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "status_event,goal,expected_type,first_checkpoint",
        [
            (WorkflowStatusEventEnum.START, "test goal", dict, None),
            ("unknown_event", "test goal", type(None), None),
            (
                WorkflowStatusEventEnum.RETRY,
                "test goal",
                type(None),
                {"checkpoint": "test"},
            ),
            (WorkflowStatusEventEnum.RETRY, "test goal", dict, None),
        ],
        ids=[
            "start_event",
            "unknown_event",
            "retry_with_checkpoint",
            "retry_without_checkpoint",
        ],
    )
    @pytest.mark.usefixtures("mock_fetch_workflow_and_container_data")
    async def test_graph_input(
        self,
        flow_instance: Flow,
        status_event,
        goal,
        expected_type,
        mock_checkpointer,
        mock_state_graph,
        project,
    ):
        """Test get_graph_input returns appropriate input based on status event."""
        mock_checkpointer.initial_status_event = status_event
        await flow_instance.run(goal)

        kwargs = mock_state_graph.compile.return_value.astream.call_args[1]

        input = kwargs.get("input")
        if expected_type is dict:
            assert isinstance(input, expected_type)
            assert input["context"]["goal"] == goal
            assert input["context"]["project_id"] == project["id"]
            assert input["context"]["namespace"] is None
            assert input["status"] == WorkflowStatusEnum.NOT_STARTED
            assert "conversation_history" in input
            assert "ui_chat_log" in input
            assert len(input["ui_chat_log"]) == 1
            assert input["ui_chat_log"][0]["message_type"] == MessageTypeEnum.TOOL
            assert input["ui_chat_log"][0]["content"] == "Starting Flow: " + goal
            assert "context" in input
        else:
            assert input is None

    @pytest.mark.asyncio
    @staticmethod
    async def _enter(flow: Flow, goal: str, status_event: str, checkpoint_tuple=None):
        flow._project = None
        flow._namespace = None
        return await flow._resolve_graph_invocation(
            compiled_graph=Mock(),
            graph_config={"configurable": {"thread_id": "test-workflow-123"}},
            goal=goal,
            status_event=status_event,
            checkpoint_tuple=checkpoint_tuple,
        )

    @pytest.mark.parametrize(
        ("approval", "goal", "reply"),
        [
            (
                _approval(tool_name="run_command", tool_args_json='{"command": "ls"}'),
                "",
                Reply(choice="approve", approval_source="user_explicit"),
            ),
            (
                _approval(
                    approval_source=contract_pb2.Approval.APPROVAL_SOURCE_PREAPPROVED_CONFIG,
                    policy_ref=contract_pb2.Approval.PolicyRef(origin="gitlab_default"),
                ),
                "",
                Reply(
                    choice="approve",
                    approval_source="preapproved_config",
                    policy_ref={"origin": "gitlab_default"},
                ),
            ),
            (
                _rejection("Not that file"),
                "",
                Reply(choice="reject", text="Not that file"),
            ),
            (_rejection(), "", Reply(choice="reject")),
            (None, "Use the other file", Reply(text="Use the other file")),
            (
                contract_pb2.Approval(),
                "Use the other file",
                Reply(text="Use the other file"),
            ),
            (None, "", Reply()),
        ],
        ids=[
            "an approval that names a tool call, which isn't read",
            "an approval with the client's attribution",
            "a rejection with a message",
            "a rejection without a message",
            "a typed message",
            "a typed message beside an approval with no decision",
            "an empty request",
        ],
    )
    def test_a_request_is_read_as_the_reply_it_carries(
        self, flow_instance: Flow, approval, goal: str, reply: Reply
    ):
        flow_instance._approval = approval

        assert flow_instance._reply(goal) == reply

    @staticmethod
    async def _resume(flow: Flow, graph: Any, goal: str = "", approval=None):
        flow._approval = approval
        with patch.object(Flow, "_delivers_through_inbox", return_value=True):
            return await flow._resolve_graph_invocation(
                compiled_graph=graph,
                graph_config=_GATED_RUN,
                goal=goal,
                status_event=WorkflowStatusEventEnum.RESUME,
                checkpoint_tuple=None,
            )

    @staticmethod
    def _answers_in(invocation: GraphInvocation) -> tuple:
        return invocation.context.claim(
            TaskId("a-task"), Claimant(in_reply_to=_QUESTION.in_reply_to)
        )

    @staticmethod
    async def _run(
        graph: CompiledStateGraph[Any, Any, Any, Any], invocation: GraphInvocation
    ) -> dict:
        return await graph.ainvoke(
            invocation.graph_input,
            invocation.graph_config,
            context=invocation.context,
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("approval", "goal", "answer"),
        [
            (
                _approval(),
                "",
                Answer(
                    id="reply-to-question-1",
                    in_reply_to="question-1",
                    decision=Decision(
                        choice="approve", approval_source="user_explicit"
                    ),
                ),
            ),
            (
                _rejection("Not that file"),
                "",
                Answer(
                    id="reply-to-question-1",
                    in_reply_to="question-1",
                    content=(TextPart(type="text", text="Not that file"),),
                    decision=Decision(choice="reject"),
                ),
            ),
            (
                None,
                "Use the other file",
                Answer(
                    id="reply-to-question-1",
                    in_reply_to="question-1",
                    content=(TextPart(type="text", text="Use the other file"),),
                ),
            ),
        ],
        ids=["an approval", "a rejection with a message", "a typed message"],
    )
    async def test_a_reply_is_put_in_the_inbox_as_the_answer_to_the_waiting_question(
        self, flow_instance: Flow, approval, goal: str, answer: Answer
    ):
        graph = await _paused_at_its_gate()

        invocation = await self._resume(flow_instance, graph, goal, approval)

        assert invocation.graph_input is None
        assert invocation.graph_config == _GATED_RUN
        assert self._answers_in(invocation) == (answer,)

    @pytest.mark.asyncio
    async def test_the_gate_a_resume_wakes_claims_the_answer_without_a_resume_value(
        self, flow_instance: Flow
    ):
        graph = await _paused_at_its_gate()

        invocation = await self._resume(flow_instance, graph, "Use the other file")
        state = await self._run(graph, invocation)

        assert [answer.in_reply_to for answer in state["answered"]] == ["question-1"]
        assert await waiting_questions(graph, _GATED_RUN) == ()

    @pytest.mark.asyncio
    async def test_a_refused_reply_puts_nothing_in_the_inbox_and_leaves_the_run_paused(
        self, flow_instance: Flow
    ):
        graph = await _paused_at_its_gate()

        with pytest.raises(
            InvalidRequestException, match="A reply needs a decision or a message."
        ):
            await self._resume(flow_instance, graph)

        assert await waiting_questions(graph, _GATED_RUN) == (_QUESTION,)

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "stopped",
        [
            _stopped_before_its_gate,
            _paused_before_gates_asked_questions,
            _stopped_as_its_gate_ran,
        ],
        ids=[
            "stopped before its gate",
            "paused in the old format",
            "lost before its pause was saved",
        ],
    )
    @pytest.mark.parametrize(
        ("approval", "goal", "choice"),
        [
            (_approval(), "", "approve"),
            (_rejection(), "", "reject"),
            (None, "Use the other file", None),
        ],
        ids=["an approval", "a rejection", "a typed message"],
    )
    async def test_a_reply_to_a_run_that_recorded_no_question_is_answered_when_it_is_sent_again(
        self, flow_instance: Flow, stopped, approval, goal: str, choice
    ):
        graph = await stopped()

        first = await self._resume(flow_instance, graph, goal, approval)
        state = await self._run(graph, first)

        # The reply answered nothing: the run went to its pause, where the gate recorded its question.
        assert first.graph_input is None
        assert self._answers_in(first) == ()
        assert state["answered"] == []
        assert await waiting_questions(graph, _GATED_RUN) == (_QUESTION,)

        again = await self._resume(flow_instance, graph, goal, approval)
        state = await self._run(graph, again)

        assert [
            (answer.in_reply_to, answer.decision and answer.decision.choice)
            for answer in state["answered"]
        ] == [("question-1", choice)]
        assert await waiting_questions(graph, _GATED_RUN) == ()

    @pytest.mark.asyncio
    async def test_a_request_that_says_nothing_retries_a_run_that_stopped_before_its_gate(
        self, flow_instance: Flow
    ):
        graph = await _stopped_before_its_gate()

        invocation = await self._resume(flow_instance, graph)

        assert invocation.graph_input is None
        assert invocation.graph_config == _GATED_RUN
        assert self._answers_in(invocation) == ()

    @pytest.mark.asyncio
    async def test_a_reply_to_a_run_with_no_question_and_no_steps_left_answers_nothing(
        self, flow_instance: Flow
    ):
        graph = await _paused_at_its_gate()
        answered = await self._resume(flow_instance, graph, "Use the other file")
        await self._run(graph, answered)

        with pytest.raises(
            InvalidRequestException, match="Nothing is waiting for an answer."
        ):
            await self._resume(flow_instance, graph, "And this one")

    @pytest.mark.asyncio
    async def test_a_resume_of_a_flow_without_an_inbox_carries_the_reply_as_its_resume_value(
        self, flow_instance: Flow
    ):
        invocation = await self._enter(
            flow_instance, "Use the other file", WorkflowStatusEventEnum.RESUME
        )

        assert isinstance(invocation.graph_input, Command)
        assert invocation.graph_input.resume == {
            "event_type": FlowEventType.RESPONSE,
            "message": "Use the other file",
        }
        assert invocation.context is None

    @pytest.mark.asyncio
    async def test_the_state_update_of_a_stop_recovery_rides_along_with_a_resume(
        self, flow_instance: Flow
    ):
        graph = await _paused_at_its_gate()
        discarded = [
            UiChatLog(
                message_type=MessageTypeEnum.AGENT,
                message_sub_type=None,
                content="Work the stop discarded",
                timestamp="2026-01-01T00:00:00+00:00",
                status=ToolStatus.SUCCESS,
                correlation_id=None,
                tool_info=None,
                additional_context=None,
                message_id=None,
            )
        ]
        flow_instance._discarded_ui_chat_log = discarded

        invocation = await self._resume(flow_instance, graph, "Use the other file")
        state = await self._run(graph, invocation)

        assert isinstance(invocation.graph_input, Command)
        assert invocation.graph_input.resume is None
        assert invocation.graph_input.update == {
            "context": {"inputs": {CANCELLED_TURN_CATEGORY: discarded}}
        }
        assert state["context"] == {"inputs": {CANCELLED_TURN_CATEGORY: discarded}}
        assert [answer.in_reply_to for answer in state["answered"]] == ["question-1"]

    @pytest.mark.asyncio
    async def test_a_resume_through_the_inbox_saves_the_bound_catalog_items(
        self, flow_instance: Flow
    ):
        graph = await _paused_at_its_gate()
        flow_instance._catalog_items = (
            flow_instance._catalog_items.with_workspace_agents([])
        )

        invocation = await self._resume(flow_instance, graph, "Use the other file")

        assert invocation.graph_input.update == {"ai_catalog": {"workspace_agents": []}}

    @pytest.mark.asyncio
    @pytest.mark.usefixtures("mock_fetch_workflow_and_container_data")
    async def test_graph_input_chat_environment(
        self,
        mock_flow_metadata,
        user,
        sample_flow_config_metadata,
        mock_checkpointer,
        mock_tools_registry,  # pylint: disable=unused-argument
        mock_state_graph,
        flow_type: GLReportingEventContext,
    ):
        """Test get_workflow_state uses USER message type and raw goal content for chat environment."""
        chat_config = FlowConfig(
            flow=sample_flow_config_metadata,
            components=[
                {
                    "name": "agent",
                    "type": "AgentComponent",
                    "inputs": ["context:goal"],
                    "prompt_id": "test/prompt",
                    "toolset": ["read_file"],
                },
            ],
            routers=[{"from": "agent", "to": "end"}],
            environment="chat",
            version="v1",
        )

        goal = "test chat goal"
        with (
            self.mock_components(["AgentComponent"]),
            patch("duo_workflow_service.agent_platform.v1.flows.graph_builder.Router"),
        ):
            flow = Flow(
                workflow_id="test-workflow-chat",
                workflow_metadata=mock_flow_metadata,
                workflow_type=flow_type,
                user=user,
                config=chat_config,
            )

            mock_checkpointer.initial_status_event = WorkflowStatusEventEnum.START
            await flow.run(goal)

        kwargs = mock_state_graph.compile.return_value.astream.call_args[1]
        input_data = kwargs.get("input")

        assert isinstance(input_data, dict)
        assert len(input_data["ui_chat_log"]) == 1
        log_entry = input_data["ui_chat_log"][0]
        assert log_entry["message_type"] == MessageTypeEnum.USER
        assert log_entry["content"] == goal

    @pytest.mark.asyncio
    @pytest.mark.usefixtures("mock_fetch_workflow_and_container_data")
    async def test_graph_input_namespace_level(
        self,
        mock_flow_metadata,
        user,
        sample_flow_config,
        mock_checkpointer,
        mock_tools_registry,  # pylint: disable=unused-argument
        mock_state_graph,
        flow_type: GLReportingEventContext,
    ):
        """Test get_workflow_state includes namespace and handles missing project at namespace level."""
        namespace = Namespace(
            id=42,
            description="Test namespace",
            name="test-group",
            web_url="https://gitlab.com/groups/test-group",
        )

        with (
            self.mock_components(["AgentComponent"]),
            patch("duo_workflow_service.agent_platform.v1.flows.graph_builder.Router"),
            patch(
                "duo_workflow_service.workflows.abstract_workflow.fetch_workflow_and_container_data",
                return_value=(None, namespace, mock_state_graph.compile.return_value),
            ),
        ):
            flow = Flow(
                workflow_id="test-workflow-namespace",
                workflow_metadata=mock_flow_metadata,
                workflow_type=flow_type,
                user=user,
                config=sample_flow_config,
            )

            mock_checkpointer.initial_status_event = WorkflowStatusEventEnum.START
            goal = "namespace-level goal"
            await flow.run(goal)

            kwargs = mock_state_graph.compile.return_value.astream.call_args[1]
            input_data = kwargs.get("input")

            assert isinstance(input_data, dict)
            assert input_data["context"]["goal"] == goal
            assert input_data["context"]["project_id"] is None
            assert input_data["context"]["project_http_url_to_repo"] is None
            assert input_data["context"]["project_default_branch"] is None
            assert input_data["context"]["namespace"] == namespace

    def test_support_namespace_level_workflow(self, flow_instance):
        """Test that Flow supports namespace-level workflows."""
        assert flow_instance._support_namespace_level_workflow() is True

    @pytest.mark.asyncio
    @pytest.mark.usefixtures("mock_fetch_workflow_and_container_data")
    async def test_get_workflow_state_injects_gitlab_service_context(
        self,
        flow_instance: Flow,
        mock_checkpointer,
        mock_state_graph,
    ):
        """Test that get_workflow_state injects GitLabServiceContext variables into context."""
        mock_instance_info = GitLabInstanceInfo(
            instance_type="GitLab.com (SaaS)",
            instance_url="https://gitlab.com",
            instance_version="17.0.0",
        )

        mock_checkpointer.initial_status_event = WorkflowStatusEventEnum.START
        with patch(
            "duo_workflow_service.agent_platform.v1.flows.base.GitLabServiceContext.get_current_instance_info",
            return_value=mock_instance_info,
        ):
            await flow_instance.run("test goal")

        kwargs = mock_state_graph.compile.return_value.astream.call_args[1]
        context = kwargs["input"]["context"]

        assert context["gitlab_instance_type"] == "GitLab.com (SaaS)"
        assert context["gitlab_instance_url"] == "https://gitlab.com"
        assert context["gitlab_instance_version"] == "17.0.0"

    @pytest.mark.asyncio
    @pytest.mark.usefixtures("mock_fetch_workflow_and_container_data")
    async def test_get_workflow_state_falls_back_to_unknown_when_no_context(
        self,
        flow_instance: Flow,
        mock_checkpointer,
        mock_state_graph,
    ):
        """Test that get_workflow_state falls back to 'Unknown' when GitLabServiceContext is unavailable."""
        mock_checkpointer.initial_status_event = WorkflowStatusEventEnum.START
        with patch(
            "duo_workflow_service.agent_platform.v1.flows.base.GitLabServiceContext.get_current_instance_info",
            return_value=None,
        ):
            await flow_instance.run("test goal")

        kwargs = mock_state_graph.compile.return_value.astream.call_args[1]
        context = kwargs["input"]["context"]

        assert context["gitlab_instance_type"] == "Unknown"
        assert context["gitlab_instance_url"] == "Unknown"
        assert context["gitlab_instance_version"] == "Unknown"

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "approval_decision,expected_event_type,expected_message",
        [
            (UserDecision.APPROVE, FlowEventType.APPROVE, None),
            (UserDecision.REJECT, FlowEventType.MODIFY, "test goal for rejection"),
            (UserDecision.REJECT, FlowEventType.REJECT, None),
            (None, FlowEventType.RESPONSE, "test goal for response"),
        ],
        ids=[
            "approve_decision",
            "reject_decision_with_message",
            "reject_decision_without_message",
            "user_response",
        ],
    )
    @pytest.mark.usefixtures("mock_tools_registry")
    async def test_resume_command_with_approval_decision(
        self,
        mock_flow_metadata,
        user,
        sample_flow_config,
        mock_state_graph,
        mock_checkpointer,
        approval_decision,
        expected_event_type,
        expected_message,
        flow_type: GLReportingEventContext,
    ):
        """Test _resume_command returns correct FlowEvent based on approval decision."""
        # Create approval if decision is provided
        approval = None
        if approval_decision == UserDecision.APPROVE:
            approval = contract_pb2.Approval(approval=contract_pb2.Approval.Approved())
        elif approval_decision == UserDecision.REJECT:
            approval = contract_pb2.Approval(
                rejection=contract_pb2.Approval.Rejected(message=expected_message)
            )

        with (
            self.mock_components(["AgentComponent"]),
            patch("duo_workflow_service.agent_platform.v1.flows.graph_builder.Router"),
        ):
            flow = Flow(
                workflow_id=f"test-workflow-{approval_decision or 'no-approval'}",
                workflow_metadata=mock_flow_metadata,
                workflow_type=flow_type,
                user=user,
                config=sample_flow_config,
                approval=approval,
            )

            mock_checkpointer.initial_status_event = WorkflowStatusEventEnum.RESUME
            goal = expected_message or "test goal"
            await flow.run(goal)

            kwargs = mock_state_graph.compile.return_value.astream.call_args[1]
            input = kwargs.get("input")

            assert isinstance(input, Command)
            assert input.resume["event_type"] == expected_event_type  # type: ignore[index]

            if expected_message:
                assert input.resume["message"] == expected_message  # type: ignore[index]
            else:
                # For APPROVE events, message should not be present
                assert (
                    "message" not in input.resume  # type: ignore[operator]
                    or input.resume.get("message") is None  # type: ignore[union-attr]
                )

            if expected_event_type == FlowEventType.APPROVE:
                # A human approve with no client-sent source defaults to
                # user_explicit so the executed calls stay attributed.
                assert input.resume["approval_source"] == "user_explicit"  # type: ignore[index]

    @pytest.mark.asyncio
    async def test_resume_command_carries_client_approval_source_and_policy_ref(
        self,
        mock_flow_metadata,
        user,
        sample_flow_config,
        mock_state_graph,
        mock_checkpointer,
        flow_type: GLReportingEventContext,
    ):
        """An APPROVE that carries a client-sent source and policy_ref forwards both on the resume FlowEvent, so the
        approved calls' audit events are attributed with the client's provenance rather than the user_explicit
        default."""
        approval = contract_pb2.Approval(
            approval=contract_pb2.Approval.Approved(
                approval_source=contract_pb2.Approval.APPROVAL_SOURCE_PRETOOLUSE_HOOK,
                policy_ref=contract_pb2.Approval.PolicyRef(
                    origin="gitlab_default",
                    file=".gitlab/duo/pretooluse.rego",
                ),
            )
        )

        with (
            self.mock_components(["AgentComponent"]),
            patch("duo_workflow_service.agent_platform.v1.flows.graph_builder.Router"),
        ):
            flow = Flow(
                workflow_id="test-workflow-client-source",
                workflow_metadata=mock_flow_metadata,
                workflow_type=flow_type,
                user=user,
                config=sample_flow_config,
                approval=approval,
            )

            mock_checkpointer.initial_status_event = WorkflowStatusEventEnum.RESUME
            await flow.run("test goal")

            kwargs = mock_state_graph.compile.return_value.astream.call_args[1]
            input = kwargs.get("input")

            assert isinstance(input, Command)
            assert input.resume["event_type"] == FlowEventType.APPROVE  # type: ignore[index]
            assert input.resume["approval_source"] == "pretooluse_hook"  # type: ignore[index]
            assert input.resume["policy_ref"] == {  # type: ignore[index]
                "origin": "gitlab_default",
                "file": ".gitlab/duo/pretooluse.rego",
            }

    @pytest.mark.asyncio
    @pytest.mark.usefixtures("mock_fetch_workflow_and_container_data")
    async def test_graph_input_resume_empty_goal_passes_empty_command_to_graph(
        self,
        flow_instance: Flow,
        mock_checkpointer,
        mock_state_graph,
    ):
        """Regression test for https://gitlab.com/gitlab-org/gitlab/-/work_items/602799.

        When the websocket drops while a turn is paused at INPUT_REQUIRED, the Duo CLI
        auto-retries by RESUMING the workflow with an empty goal (no approval). The
        flow layer must forward this as a ``Command(resume=FlowEvent(RESPONSE,
        message=""))`` to the graph — it is the recipient component (``FetchNode``)
        that detects the missing message and raises ``InvalidRequestException``.

        This test verifies that:
        - The graph IS invoked (the flow layer does not short-circuit).
        - The graph receives a ``Command`` with an empty-message RESPONSE event.
        - The ``InvalidRequestException`` raised by ``FetchNode`` propagates correctly
            so the server layer can map it to ``INVALID_ARGUMENT``.
        """
        mock_checkpointer.initial_status_event = WorkflowStatusEventEnum.RESUME

        # Make the mocked graph raise InvalidRequestException to simulate FetchNode behaviour.
        bad_request_error = InvalidRequestException(
            "RESPONSE event must include a non-empty message. "
            "The workflow remains paused; please provide real user input to continue."
        )

        async def _raising_gen():
            """Async generator that immediately raises InvalidRequestException."""
            if True:  # pylint: disable=using-constant-test
                raise bad_request_error
            yield  # pragma: no cover — makes this an async generator

        mock_state_graph.compile.return_value.astream = Mock(
            return_value=_raising_gen()
        )

        await flow_instance.run("")

        # The graph MUST have been invoked — the flow layer passes the empty-message
        # command through to the graph rather than short-circuiting.
        mock_state_graph.compile.return_value.astream.assert_called_once()

        # The Command passed to the graph must carry an empty-message RESPONSE event.
        kwargs = mock_state_graph.compile.return_value.astream.call_args[1]
        graph_input = kwargs.get("input")
        assert isinstance(graph_input, Command)
        assert graph_input.resume["event_type"] == FlowEventType.RESPONSE  # type: ignore[index]
        assert graph_input.resume.get("message") == ""  # type: ignore[union-attr]

        # The workflow's last_error must be a InvalidRequestException so the server layer
        # can map it to INVALID_ARGUMENT.
        assert isinstance(flow_instance.last_error, InvalidRequestException)

    @pytest.mark.asyncio
    @pytest.mark.usefixtures("mock_tools_registry")
    async def test_resume_command_refreshes_inputs_from_additional_context(
        self,
        mock_flow_metadata,
        user,
        sample_flow_config,
        mock_state_graph,
        mock_checkpointer,
        flow_type: GLReportingEventContext,
    ):
        """Inputs are re-resolved on resume so per-turn additional context refreshes state.

        `context.inputs` is otherwise populated only once, at workflow START, so
        without this the resume Command would carry no input update and a flow
        input changed between turns (e.g. an operating mode toggle) would never
        reach the running graph.
        """
        additional_context = AdditionalContext(
            category="agent_user_environment",
            content='{"shell_name": "fish"}',
        )

        with (
            self.mock_components(["AgentComponent"]),
            patch("duo_workflow_service.agent_platform.v1.flows.graph_builder.Router"),
        ):
            flow = Flow(
                workflow_id="test-workflow-resume-inputs",
                workflow_metadata=mock_flow_metadata,
                workflow_type=flow_type,
                user=user,
                config=sample_flow_config,
                additional_context=[additional_context],
            )

            mock_checkpointer.initial_status_event = WorkflowStatusEventEnum.RESUME
            await flow.run("test goal")

            kwargs = mock_state_graph.compile.return_value.astream.call_args[1]
            input = kwargs.get("input")

            assert isinstance(input, Command)
            assert input.update is not None
            assert input.update["context"]["inputs"]["agent_user_environment"] == (
                '{"shell_name": "fish"}'
            )

    @pytest.mark.asyncio
    @pytest.mark.usefixtures("mock_tools_registry")
    @pytest.mark.parametrize(
        ("turn", "expected_rules"),
        [
            (
                [
                    _AGENTS_MD_ITEM,
                    _memory_item("new"),
                    _memory_item("new project", "project_memory"),
                ],
                {
                    "agents_md": ["# AGENTS.md content"],
                    "user_memory": ["new"],
                    "project_memory": ["new project"],
                },
            ),
            (
                [_memory_item("new")],
                {
                    "agents_md": ["old rules"],
                    "user_memory": ["new"],
                    "project_memory": [],
                },
            ),
            (
                [_AGENTS_MD_ITEM],
                {"agents_md": ["# AGENTS.md content"], **_NO_MEMORY},
            ),
            (
                [AdditionalContext(category="os_information", content="{}")],
                {"agents_md": ["old rules"], **_NO_MEMORY},
            ),
        ],
        ids=[
            "a turn with rules and both kinds of memory",
            "a tool approval, where only user memory arrives",
            "a turn after the memory was cleared",
            "a turn with other context only",
        ],
    )
    async def test_resume_command_refreshes_each_kind_of_rule(
        self,
        mock_flow_metadata,
        user,
        sample_flow_config,
        mock_state_graph,
        mock_checkpointer,
        flow_type: GLReportingEventContext,
        turn,
        expected_rules,
    ):
        """A kind that arrives replaces its entry, AGENTS.md that doesn't arrive stays, and memory is always current."""
        with (
            self.mock_components(["AgentComponent"]),
            patch("duo_workflow_service.agent_platform.v1.flows.graph_builder.Router"),
        ):
            flow = Flow(
                workflow_id="test-workflow-resume-rules",
                workflow_metadata=mock_flow_metadata,
                workflow_type=flow_type,
                user=user,
                config=sample_flow_config,
                additional_context=turn,
            )

            mock_checkpointer.initial_status_event = WorkflowStatusEventEnum.RESUME
            await flow.run("test goal")

            kwargs = mock_state_graph.compile.return_value.astream.call_args[1]
            update = kwargs["input"].update

        stored = {
            "inputs": {
                "user_rule": "old rules",
                "rules": {
                    "agents_md": ["old rules"],
                    "user_memory": ["old"],
                    "project_memory": ["old project"],
                },
            }
        }
        merged = merge_nested_dict(stored, update["context"])
        assert merged["inputs"]["rules"] == expected_rules
        assert merged["inputs"]["user_rule"] == (
            "# AGENTS.md content" if _AGENTS_MD_ITEM in turn else "old rules"
        )

    @pytest.mark.asyncio
    @pytest.mark.usefixtures("mock_tools_registry")
    async def test_resume_command_without_additional_context_sends_no_update(
        self,
        mock_flow_metadata,
        user,
        sample_flow_config,
        mock_state_graph,
        mock_checkpointer,
        flow_type: GLReportingEventContext,
    ):
        """With no additional context the resume Command carries no state update."""
        with (
            self.mock_components(["AgentComponent"]),
            patch("duo_workflow_service.agent_platform.v1.flows.graph_builder.Router"),
        ):
            flow = Flow(
                workflow_id="test-workflow-resume-no-inputs",
                workflow_metadata=mock_flow_metadata,
                workflow_type=flow_type,
                user=user,
                config=sample_flow_config,
            )

            mock_checkpointer.initial_status_event = WorkflowStatusEventEnum.RESUME
            await flow.run("test goal")

            kwargs = mock_state_graph.compile.return_value.astream.call_args[1]
            input = kwargs.get("input")

            assert isinstance(input, Command)
            assert input.update is None

    @pytest.mark.asyncio
    @pytest.mark.usefixtures("mock_tools_registry")
    async def test_resume_command_omits_context_when_seam_returns_none(
        self,
        mock_flow_metadata,
        user,
        sample_flow_config,
        mock_state_graph,
        mock_checkpointer,
        flow_type: GLReportingEventContext,
    ):
        """A variant that returns no resume context update yields a Command with no update.

        Additional context is present, so the parent seam would have refreshed
        `context.inputs`; the override alone decides that nothing crosses on resume.
        """

        class NoResumeContextFlow(Flow):
            def _resume_context_update(
                self,
                discarded_ui_chat_log: Optional[list[UiChatLog]] = None,
            ) -> Optional[dict[str, Any]]:
                return None

        additional_context = AdditionalContext(
            category="agent_user_environment",
            content='{"shell_name": "fish"}',
        )

        with (
            self.mock_components(["AgentComponent"]),
            patch("duo_workflow_service.agent_platform.v1.flows.graph_builder.Router"),
        ):
            flow = NoResumeContextFlow(
                workflow_id="test-workflow-resume-seam-override",
                workflow_metadata=mock_flow_metadata,
                workflow_type=flow_type,
                user=user,
                config=sample_flow_config,
                additional_context=[additional_context],
            )

            mock_checkpointer.initial_status_event = WorkflowStatusEventEnum.RESUME
            await flow.run("test goal")

            kwargs = mock_state_graph.compile.return_value.astream.call_args[1]
            input = kwargs.get("input")

            assert isinstance(input, Command)
            assert input.update is None

    @pytest.mark.asyncio
    @pytest.mark.usefixtures("mock_tools_registry")
    async def test_resume_command_refreshes_inputs_without_emitting_rejection_log(
        self,
        mock_flow_metadata,
        user,
        sample_flow_config,
        mock_state_graph,
        mock_checkpointer,
        flow_type: GLReportingEventContext,
    ):
        """Refreshed inputs survive, and the rejection message is not logged here.

        When additional context is sent alongside a rejection approval that
        carries a message, the resume Command must still carry `context.inputs`
        (refreshed per-turn inputs) in its `update`. It must *not* carry a
        `ui_chat_log` entry for the feedback: the component that owns the
        interrupt writes that, and emitting it here too would duplicate the
        user's message in the session view.
        """
        additional_context = AdditionalContext(
            category="agent_user_environment",
            content='{"shell_name": "fish"}',
        )
        rejection_message = "please redo this"
        approval = contract_pb2.Approval(
            rejection=contract_pb2.Approval.Rejected(message=rejection_message)
        )

        with (
            self.mock_components(["AgentComponent"]),
            patch("duo_workflow_service.agent_platform.v1.flows.graph_builder.Router"),
        ):
            flow = Flow(
                workflow_id="test-workflow-resume-inputs-and-rejection",
                workflow_metadata=mock_flow_metadata,
                workflow_type=flow_type,
                user=user,
                config=sample_flow_config,
                approval=approval,
                additional_context=[additional_context],
            )

            mock_checkpointer.initial_status_event = WorkflowStatusEventEnum.RESUME
            await flow.run(rejection_message)

            kwargs = mock_state_graph.compile.return_value.astream.call_args[1]
            input = kwargs.get("input")

            assert isinstance(input, Command)
            assert input.update is not None
            assert input.update["context"]["inputs"]["agent_user_environment"] == (
                '{"shell_name": "fish"}'
            )
            assert "ui_chat_log" not in input.update
            assert input.resume["event_type"] == FlowEventType.MODIFY  # type: ignore[index]

    @pytest.mark.asyncio
    @pytest.mark.usefixtures("mock_checkpointer", "mock_tools_registry")
    async def test_graph_input_with_additional_context(
        self,
        goal,
        mock_flow_metadata,
        user,
        sample_flow_config,
        mock_state_graph,
        flow_type: GLReportingEventContext,
    ):
        """Test get_graph_input returns appropriate input based on status event."""
        with (
            self.mock_components(["AgentComponent", "EndComponent"]),
            patch("duo_workflow_service.agent_platform.v1.flows.graph_builder.Router"),
        ):
            additional_context = AdditionalContext(
                category="file",
                content='{"contents": "hello", "file_name": "test.txt"}',
            )

            flow = Flow(
                workflow_id="test-workflow-123",
                workflow_metadata=mock_flow_metadata,
                workflow_type=flow_type,
                user=user,
                config=sample_flow_config,
                additional_context=[additional_context],
            )

            await flow.run(goal)

            kwargs = mock_state_graph.compile.return_value.astream.call_args[1]

            input = kwargs.get("input")

            assert "context" in input
            assert "inputs" in input["context"]
            assert input["context"]["inputs"][additional_context.category] == {
                "contents": "hello",
                "file_name": "test.txt",
            }

    @pytest.mark.asyncio
    @pytest.mark.usefixtures("mock_tools_registry", "mock_checkpointer")
    async def test_flow_config_validation_duplicate_component_names(
        self,
        mock_flow_metadata,
        user,
        mock_state_graph,
        flow_type: GLReportingEventContext,
    ):
        """Test that duplicate component names are detected during compilation."""
        # Create config with duplicate component names
        duplicate_config = FlowConfig(
            flow={"entry_point": "agent"},  # type: ignore[arg-type]
            components=[
                {"name": "agent", "type": "AgentComponent"},
                {"name": "agent", "type": "AnotherComponent"},  # Duplicate name
            ],
            routers=[{"from": "agent", "to": "end"}],
            environment="ambient",
            version="v1",
        )

        with (
            self.mock_components(["AgentComponent", "AnotherComponent"]),
            patch("duo_workflow_service.agent_platform.v1.flows.graph_builder.Router"),
            patch(
                "duo_workflow_service.agent_platform.v1.flows.base.log_workflow_failure"
            ) as mock_log_exception,
        ):
            # Create flow instance
            flow_instance = Flow(
                workflow_id="duplicated-workflow-123",
                workflow_metadata=mock_flow_metadata,
                workflow_type=flow_type,
                user=user,
                config=duplicate_config,
            )

            await flow_instance.run("test goal")

            mock_state_graph.compile.assert_not_called()
            mock_log_exception.assert_called_once()
            mock_log_exception_call = mock_log_exception.call_args
            assert isinstance(mock_log_exception_call[0][0], ValueError)
            assert "Duplicate component name: 'agent'" in str(
                mock_log_exception_call[0][0]
            )
            assert mock_log_exception_call[1]["extra"] == {
                "workflow_id": "duplicated-workflow-123",
                "source": "duo_workflow_service.agent_platform.v1.flows.base",
            }

    @pytest.mark.asyncio
    async def test_flow_orchestration_with_complex_config(
        self,
        mock_flow_metadata,
        user,
        mock_state_graph,
        mock_tools_registry,
        mock_checkpointer,
        flow_type: GLReportingEventContext,
    ):
        """Test Flow with complex configuration via run method to trigger _compile."""
        complex_config = FlowConfig(
            version="v1",
            environment="chat",
            components=[
                {
                    "name": "agent",
                    "type": "AgentComponent",
                    "prompt_id": "agents/awesome",
                    "inputs": ["context:goal"],
                    "toolset": ["read_file", "edit_file"],
                },
                {
                    "name": "human_input",
                    "type": "HiltChatBackComponent",
                    "inputs": [{"from": "conversation_history:agent", "as": "history"}],
                },
            ],
            routers=[
                {"from": "agent", "to": "human_input"},
                {
                    "from": "human_input",
                    "condition": {
                        "input": "status",
                        "routes": {"Execution": "agent", "default_route": "end"},
                    },
                },
            ],
            flow={"entry_point": "agent"},  # type: ignore[arg-type]
        )

        # Create mock component instances
        mock_agent_component = self.mock_component("agent_entry")
        mock_human_input_component = self.mock_component("human_input_entry")
        mock_end_component = Mock(spec=EndComponent)
        mock_end_component.name = "end"

        # Create mock component classes
        mock_agent_class = Mock(return_value=mock_agent_component)
        mock_human_input_class = Mock(return_value=mock_human_input_component)

        # Create mock router instances. The builder reads the two ends of each.
        mock_simple_router = Mock(
            spec=Router,
            from_component=mock_agent_component,
            to_component=mock_human_input_component,
        )
        mock_conditional_router = Mock(
            spec=Router,
            from_component=mock_human_input_component,
            to_component={"done": mock_end_component},
        )

        # Setup tools registry mocks
        mock_tools_registry.toolset.return_value = ["read_file", "edit_file"]

        with (
            patch(
                "duo_workflow_service.agent_platform.v1.flows.graph_builder.load_component_class"
            ) as mock_load_class,
            patch(
                "duo_workflow_service.agent_platform.v1.flows.graph_builder.StateGraph",
                return_value=mock_state_graph,
            ),
            patch(
                "duo_workflow_service.agent_platform.v1.flows.graph_builder.Router"
            ) as mock_router_class,
            patch(
                "duo_workflow_service.agent_platform.v1.flows.graph_builder.EndComponent",
                return_value=mock_end_component,
            ) as mock_end_component_class,
        ):
            # Setup component loading mocks
            mock_load_class.side_effect = [
                mock_agent_class,  # For "AgentComponent"
                mock_human_input_class,  # For "HiltChatBackComponent"
            ]

            # Setup router creation mocks
            mock_router_class.side_effect = [
                mock_simple_router,
                mock_conditional_router,
            ]

            # Create flow instance
            flow = Flow(
                workflow_id="complex-workflow-123",
                workflow_metadata=mock_flow_metadata,
                workflow_type=flow_type,
                user=user,
                config=complex_config,
            )

            # Run the workflow to trigger _compile
            goal = "Complex workflow test"
            goal = "test goal with additional context"
            await flow.run(goal)

            # Assert all component classes were loaded (excluding EndComponent which is built-in)
            assert mock_load_class.call_count == 2
            mock_load_class.assert_any_call("AgentComponent")
            mock_load_class.assert_any_call("HiltChatBackComponent")

            # Assert all component instances were created with correct parameters
            # Agent component
            mock_tools_registry.toolset.assert_called_once_with(
                ["read_file", "edit_file"], tool_options={}
            )
            mock_agent_class.assert_called_once()
            agent_call_args = mock_agent_class.call_args[1]
            assert agent_call_args["name"] == "agent"
            assert agent_call_args["flow_id"] == "complex-workflow-123"
            assert agent_call_args["flow_type"] == flow_type
            assert agent_call_args["prompt_id"] == "agents/awesome"
            assert agent_call_args["inputs"] == ["context:goal"]
            assert agent_call_args["toolset"] == [
                "read_file",
                "edit_file",
            ]  # From tools_registry.toolset()

            # Human input component
            mock_human_input_class.assert_called_once()
            human_input_call_args = mock_human_input_class.call_args[1]
            assert human_input_call_args["name"] == "human_input"
            assert human_input_call_args["inputs"] == [
                {"from": "conversation_history:agent", "as": "history"}
            ]
            assert human_input_call_args["flow_id"] == "complex-workflow-123"
            assert human_input_call_args["flow_type"] == flow_type

            # EndComponent component
            mock_end_component_class.assert_called_once()
            end_component_call_args = mock_end_component_class.call_args[1]
            assert end_component_call_args["name"] == "end"
            assert end_component_call_args["flow_id"] == "complex-workflow-123"
            assert end_component_call_args["flow_type"] == flow_type
            mock_end_component.attach.assert_called_once_with(mock_state_graph)

            # Assert routers were created and attached
            assert mock_router_class.call_count == 2

            # Simple router (agent -> human_input)
            simple_router_call = mock_router_class.call_args_list[0]
            assert simple_router_call[1]["from_component"] == mock_agent_component
            assert simple_router_call[1]["to_component"] == mock_human_input_component

            # Conditional router (human_input -> agent/end based on condition)
            conditional_router_call = mock_router_class.call_args_list[1]
            assert (
                conditional_router_call[1]["from_component"]
                == mock_human_input_component
            )
            assert conditional_router_call[1]["input"] == "status"
            # Note: The "end" component in routes refers to the auto-created EndComponent
            assert "Execution" in conditional_router_call[1]["to_component"]
            assert "default_route" in conditional_router_call[1]["to_component"]
            assert (
                conditional_router_call[1]["to_component"]["default_route"]
                == mock_end_component
            )

            # Assert routers were attached to the graph
            mock_simple_router.attach.assert_called_once_with(mock_state_graph)
            mock_conditional_router.attach.assert_called_once_with(mock_state_graph)

            # Assert correct entry point was set
            mock_state_graph.set_entry_point.assert_called_once_with(
                "agent_entry_entry_node"
            )
            mock_agent_component.__entry_hook__.assert_called_once()

            # Assert graph was compiled with checkpointer
            mock_state_graph.compile.assert_called_once_with(
                checkpointer=mock_checkpointer
            )

            # Assert workflow completed
            assert flow.is_done

    @pytest.mark.asyncio
    @pytest.mark.usefixtures("mock_state_graph", "mock_tools_registry")
    async def test_resume_command_with_invalid_approval_decision(
        self,
        mock_flow_metadata,
        user,
        sample_flow_config,
        flow_type: GLReportingEventContext,
        mock_checkpointer,
    ):
        """Test _resume_command raises ValueError for invalid approval decision."""
        # Create approval mock with invalid decision (impossible with a real
        # proto, whose oneof only yields "approval"/"rejection"/None)
        approval = Mock(spec=contract_pb2.Approval)
        approval.HasField.return_value = False
        approval.WhichOneof.return_value = "invalid_decision"

        with (
            self.mock_components(["AgentComponent"]),
            patch("duo_workflow_service.agent_platform.v1.flows.graph_builder.Router"),
            patch(
                "duo_workflow_service.agent_platform.v1.flows.base.log_workflow_failure"
            ) as mock_log_exception,
        ):
            flow = Flow(
                workflow_id="test-workflow-invalid-approval",
                workflow_metadata=mock_flow_metadata,
                workflow_type=flow_type,
                user=user,
                config=sample_flow_config,
                approval=approval,
            )

            mock_checkpointer.initial_status_event = WorkflowStatusEventEnum.RESUME
            goal = "test goal"

            # The error should be logged via _handle_workflow_failure
            await flow.run(goal)

            # Verify that log_exception was called with the ValueError
            mock_log_exception.assert_called_once()
            mock_log_exception_call = mock_log_exception.call_args
            assert isinstance(mock_log_exception_call[0][0], ValueError)
            assert "Unexpected approval decision: invalid_decision" in str(
                mock_log_exception_call[0][0]
            )
            assert mock_log_exception_call[1]["extra"] == {
                "workflow_id": "test-workflow-invalid-approval",
                "source": "duo_workflow_service.agent_platform.v1.flows.base",
            }

    def test_flow_hands_the_builder_every_dependency_it_holds(
        self,
        mock_flow_metadata,
        user,
        sample_flow_config,
        flow_type: GLReportingEventContext,
    ):
        """Pin the ``Flow`` to ``FlowGraphBuilder`` seam, which no builder test can reach.

        Asserted as an exact kwarg set rather than key by key, so dropping any single
        dependency from the wiring fails here rather than silently disabling it. Losing
        ``internal_event_client`` would switch off router telemetry in production while
        every other test still passed.
        """
        with (
            self.mock_components(["AgentComponent"]),
            patch("duo_workflow_service.agent_platform.v1.flows.graph_builder.Router"),
        ):
            flow = Flow(
                workflow_id="test-workflow-seam",
                workflow_metadata=mock_flow_metadata,
                workflow_type=flow_type,
                user=user,
                config=sample_flow_config,
            )

        tools_registry = Mock()
        flow._workflow_config["web_search_denied_domains"] = ["evil.com"]

        with patch(
            "duo_workflow_service.agent_platform.v1.flows.base.FlowGraphBuilder"
        ) as mock_builder_class:
            builder = flow._graph_builder(tools_registry)

        assert builder is mock_builder_class.return_value
        assert mock_builder_class.call_args.kwargs == {
            "tools_registry": tools_registry,
            "prompt_registry": flow._flow_prompt_registry,
            "schema_registry": flow._flow_schema_registry,
            "workflow_id": "test-workflow-seam",
            "workflow_type": flow_type,
            "user": user,
            "internal_event_client": flow._internal_event_client,
            "catalog_items": flow._catalog_items,
            "allow_agent_to_request_user": flow._workflow_config.get(
                "allow_agent_to_request_user", False
            ),
            "web_search_blocked_domains": ["evil.com"],
        }

    def test_inline_response_schemas_are_registered_with_the_flow(
        self,
        mock_flow_metadata,
        user,
        sample_flow_config,
        flow_type: GLReportingEventContext,
    ):
        config = sample_flow_config.model_copy(
            update={
                "response_schemas": [
                    InlineResponseSchemaConfig(
                        schema_id="verdict",
                        definition={
                            "type": "object",
                            "properties": {"approved": {"type": "boolean"}},
                            "required": ["approved"],
                        },
                    )
                ]
            }
        )

        with (
            self.mock_components(["AgentComponent"]),
            patch("duo_workflow_service.agent_platform.v1.flows.graph_builder.Router"),
        ):
            flow = Flow(
                workflow_id="test-workflow-schemas",
                workflow_metadata=mock_flow_metadata,
                workflow_type=flow_type,
                user=user,
                config=config,
            )

        schema = flow._flow_schema_registry.get("verdict", "")
        assert "approved" in schema.model_fields

    @pytest.mark.parametrize("wrap_registry_in_billing_support", [False, True])
    def test_use_config_registers_inline_prompts_and_schemas(
        self,
        mock_flow_metadata,
        user,
        sample_flow_config,
        flow_type: GLReportingEventContext,
        wrap_registry_in_billing_support,
    ):
        """Cover the deferred-config path a fetched flow takes.

        A flow that fetches its config is built with ``config=None`` and calls
        ``_use_config`` later. Self-hosted billing may wrap the prompt registry
        before that call, so this also pins that the wrapper forwards
        ``register_prompt`` to the wrapped in-memory registry through
        ``__getattr__``.
        """
        config = sample_flow_config.model_copy(
            update={
                "prompts": [
                    InMemoryPromptConfig(
                        prompt_id="test/prompt",
                        name="test/prompt",
                        unit_primitives=["duo_agent_platform"],
                        prompt_template={"system": "You help with {{goal}}"},
                    )
                ],
                "response_schemas": [
                    InlineResponseSchemaConfig(
                        schema_id="verdict",
                        definition={
                            "type": "object",
                            "properties": {"approved": {"type": "boolean"}},
                            "required": ["approved"],
                        },
                    )
                ],
            }
        )

        with (
            self.mock_components(["AgentComponent"]),
            patch("duo_workflow_service.agent_platform.v1.flows.graph_builder.Router"),
        ):
            flow = Flow(
                workflow_id="test-workflow-deferred-config",
                workflow_metadata=mock_flow_metadata,
                workflow_type=flow_type,
                user=user,
                config=None,
            )

        in_memory_registry = flow._flow_prompt_registry
        assert isinstance(in_memory_registry, InMemoryPromptRegistry)
        if wrap_registry_in_billing_support:
            flow._flow_prompt_registry = PromptRegistrySelfHostedBillingSupport(
                instance=in_memory_registry,
                workflow_id="test-workflow-deferred-config",
                gl_feat_context=flow_type,
                outbox=AsyncMock(),
            )

        flow._use_config(config)

        # The wrapper has no storage of its own; it forwards register_prompt to the
        # in-memory registry, so the inline prompt must land in its raw store.
        assert "test/prompt" in in_memory_registry._raw_prompt_data
        schema = flow._flow_schema_registry.get("verdict", "")
        assert "approved" in schema.model_fields

    def test_an_old_format_flow_registers_item_prompts_that_render_the_goal(
        self, flow_instance
    ):
        """A flow on the old format gets no inbox, so the prompts shipped for its items still render `goal`."""
        registered = flow_instance._flow_prompt_registry._raw_prompt_data

        assert {
            registered[prompt_id]["prompt_template"]["user"]
            for prompt_id in (
                "workspace_agent_template_prompt",
                "ai-catalog_agent_prompt",
            )
        } == {"{{ goal }}"}

    def test_registry_flow_id_comes_from_the_registry_load(
        self, flow_instance, sample_flow_config
    ):
        assert flow_instance._registry_flow_id() is None
        assert flow_instance._is_metadata_only() is False

        # pylint: disable-next=protected-access
        sample_flow_config._config_id = "bl_security"

        assert flow_instance._registry_flow_id() == "bl_security"
        assert flow_instance._is_metadata_only() is True

    def test_process_additional_context_empty_list(self, flow_instance):
        """Test _process_additional_context with empty list."""
        result = flow_instance._process_additional_context([])
        assert result == {}

    def test_process_additional_context(self, flow_instance):
        """Test _process_additional_context."""
        additional_context = [
            AdditionalContext(
                category="file",
                content='{"contents": "file content", "file_name": "test.txt"}',
            ),
            AdditionalContext(
                category="snippet", content='{"snippet_str": "code snippet"}'
            ),
        ]

        result = flow_instance._process_additional_context(additional_context)

        expected = {
            "file": {"contents": "file content", "file_name": "test.txt"},
            "snippet": {"snippet_str": "code snippet"},
        }
        assert result == {
            **expected,
            "rules": _NO_MEMORY,
        }

    def test_process_additional_context_missing_required_field(self, flow_instance):
        """Test _process_additional_context with a missing schema field."""
        additional_context = [
            AdditionalContext(category="file", content='{"contents": "file content"}'),
        ]

        with pytest.raises(
            ValueError,
            match="input 'file' does not match specified schema: 'file_name' is a required property.*",
        ):
            flow_instance._process_additional_context(additional_context)

    def test_process_additional_context_no_schema(self, flow_instance):
        """Test _process_additional_context logs warning and skips unknown category."""
        additional_context = [
            AdditionalContext(category="unknown_category", content='{"os": "linux"}')
        ]

        # Unknown categories should be skipped with a warning, not raise an error
        result = flow_instance._process_additional_context(additional_context)

        # Should return empty dict since the unknown category was skipped
        assert result == {"rules": _NO_MEMORY}

    def test_process_additional_context_invalid_json(self, flow_instance):
        """Test _process_additional_context raises error for invalid JSON."""
        additional_context = [
            AdditionalContext(
                category="file",
                content='{"invalid": json}',
            )
        ]

        with pytest.raises(ValueError, match="Invalid JSON in input item.*"):
            flow_instance._process_additional_context(additional_context)

    def test_process_additional_context_extra_property_is_tolerated(
        self,
        flow_instance,
    ):
        """Test _process_additional_context ignores unknown properties instead of raising.

        Adding a new field to an envelope (e.g. service_account_name) must not break custom flows that have not yet
        declared the field in their input_schema.
        """
        additional_context = [
            AdditionalContext(
                category="file",
                content='{"contents": "hello", "file_name": "test.txt", "file_type": "text"}',
            )
        ]

        result = flow_instance._process_additional_context(additional_context)

        # The extra field is accepted; the declared fields are present
        assert result["file"]["contents"] == "hello"
        assert result["file"]["file_name"] == "test.txt"
        assert result["file"]["file_type"] == "text"

    def test_process_additional_context_executor_context_categories(
        self, flow_instance
    ):
        """Test _process_additional_context with executor context categories."""
        additional_context = [
            AdditionalContext(category="os_information", content="Linux Ubuntu 20.04"),
            AdditionalContext(category="shell_information", content="bash 5.0"),
            AdditionalContext(
                category="agent_user_environment",
                content='{"user": "testuser", "home": "/home/testuser"}',
            ),
        ]

        result = flow_instance._process_additional_context(additional_context)

        expected = {
            "os_information": "Linux Ubuntu 20.04",
            "shell_information": "bash 5.0",
            "agent_user_environment": '{"user": "testuser", "home": "/home/testuser"}',
        }
        assert result == {
            **expected,
            "rules": _NO_MEMORY,
        }

    def test_process_additional_context_agent_skills_routing(self, flow_instance):
        """Test that user_rule with agent-skills-instructions id routes to workspace_agent_skills."""
        additional_context = [
            AdditionalContext(
                category="user_rule",
                id="agents-md-user-instructions",
                content="# AGENTS.md content",
            ),
            AdditionalContext(
                category="user_rule",
                id="agent-skills-instructions",
                content="<available_skills>...</available_skills>",
            ),
        ]

        result = flow_instance._process_additional_context(additional_context)

        assert result["user_rule"] == "# AGENTS.md content"
        assert (
            result["workspace_agent_skills"]
            == "<available_skills>...</available_skills>"
        )
        assert "agent-skills-instructions" not in result

    @pytest.mark.parametrize(
        "items,expected",
        [
            (
                [
                    AdditionalContext(
                        category="user_rule",
                        id="chat-rules-user",
                        content="# User chat-rules.md",
                    ),
                    AdditionalContext(
                        category="user_rule",
                        id="agents-md-user-instructions",
                        content="# AGENTS.md content",
                    ),
                ],
                "# User chat-rules.md\n# AGENTS.md content",
            ),
            (
                [
                    AdditionalContext(
                        category="user_rule",
                        id="chat-rules-user",
                        content="# User chat-rules.md",
                    ),
                    AdditionalContext(
                        category="user_rule",
                        id="agents-md-user-instructions",
                        content="# AGENTS.md content",
                    ),
                    AdditionalContext(
                        category="user_rule",
                        id="chat-rules-workspace",
                        content="# Workspace chat-rules.md",
                    ),
                ],
                "# User chat-rules.md\n# AGENTS.md content\n# Workspace chat-rules.md",
            ),
        ],
        ids=["two_items", "three_items"],
    )
    def test_process_additional_context_user_rule_items_concatenated(
        self, flow_instance, items, expected
    ):
        """Multiple user_rule items are joined by newline in arrival order."""
        result = flow_instance._process_additional_context(items)

        assert result["user_rule"] == expected

    def test_process_additional_context_user_rule_agent_skills_unaffected(
        self, flow_instance
    ):
        """Agent skills still route to workspace_agent_skills and are unaffected by concatenation."""
        additional_context = [
            AdditionalContext(
                category="user_rule",
                id="chat-rules-user",
                content="# User chat-rules.md",
            ),
            AdditionalContext(
                category="user_rule",
                id="agent-skills-instructions",
                content="<available_skills>...</available_skills>",
            ),
            AdditionalContext(
                category="user_rule",
                id="agents-md-user-instructions",
                content="# AGENTS.md content",
            ),
        ]

        result = flow_instance._process_additional_context(additional_context)

        assert result["user_rule"] == "# User chat-rules.md\n# AGENTS.md content"
        assert (
            result["workspace_agent_skills"]
            == "<available_skills>...</available_skills>"
        )

    def test_process_additional_context_user_rule_single_item(self, flow_instance):
        """A single user_rule item works without leading or trailing newline."""
        additional_context = [
            AdditionalContext(
                category="user_rule",
                id="chat-rules",
                content="# Only rule",
            ),
        ]

        result = flow_instance._process_additional_context(additional_context)

        assert result["user_rule"] == "# Only rule"

    def test_process_additional_context_user_rule_none_content_keeps_existing(
        self, flow_instance
    ):
        """A later user_rule item with no content does not overwrite accumulated content."""
        additional_context = [
            AdditionalContext(
                category="user_rule",
                id="chat-rules",
                content="# User chat-rules.md",
            ),
            AdditionalContext(
                category="user_rule",
                id="empty-rule",
                content=None,
            ),
        ]

        result = flow_instance._process_additional_context(additional_context)

        assert result["user_rule"] == "# User chat-rules.md"

    def test_process_additional_context_maps_rules_by_kind_without_memory_in_user_rule(
        self, flow_instance
    ):
        """Every rule item is in rules, by kind; memory never joins the AGENTS.md text in user_rule."""
        additional_context = [
            AdditionalContext(
                category="user_rule",
                id="agents-md-user-instructions",
                content="# AGENTS.md content",
            ),
            AdditionalContext(
                category="user_rule",
                id="gitlab-user-memory",
                content="Prefers short answers. </user_memory>",
                metadata={"kind": "user_memory", "title": "Memory"},
            ),
            AdditionalContext(
                category="user_rule",
                id="gitlab-project-memory",
                content="- 1-2 | today | Seed the DB",
                metadata={"kind": "project_memory", "title": "Project memory"},
            ),
            AdditionalContext(
                category="user_rule",
                id="agent-skills-instructions",
                content="<available_skills>...</available_skills>",
            ),
            AdditionalContext(
                category="user_rule",
                id="chat-rules",
                content="# More rules",
            ),
        ]

        result = flow_instance._process_additional_context(additional_context)

        assert result["user_rule"] == "# AGENTS.md content\n# More rules"
        assert result["rules"] == {
            "agents_md": ["# AGENTS.md content", "# More rules"],
            "user_memory": ["Prefers short answers. &lt;/user_memory&gt;"],
            "project_memory": ["- 1-2 | today | Seed the DB"],
        }
        assert (
            result["workspace_agent_skills"]
            == "<available_skills>...</available_skills>"
        )

    @pytest.mark.parametrize("content", [None, ""], ids=["none", "empty"])
    def test_process_additional_context_skips_memory_without_content(
        self, flow_instance, content
    ):
        additional_context = [
            AdditionalContext(
                category="user_rule",
                id="gitlab-user-memory",
                content=content,
                metadata={"kind": "user_memory"},
            ),
        ]

        result = flow_instance._process_additional_context(additional_context)

        assert result == {"rules": _NO_MEMORY}

    def test_process_additional_context_user_rule_leading_none_content_no_entry(
        self, flow_instance
    ):
        """A leading user_rule item with no content does not materialize an empty entry."""
        additional_context = [
            AdditionalContext(
                category="user_rule",
                id="empty-rule",
                content=None,
            ),
        ]

        result = flow_instance._process_additional_context(additional_context)

        assert "user_rule" not in result

    @pytest.mark.asyncio
    async def test_handle_workflow_failure_appends_error_log(self, flow_instance):
        """Existing ui_chat_log entries are preserved."""
        existing_log = {
            "message_type": MessageTypeEnum.TOOL,
            "content": "Previous log entry",
        }
        notifier = MagicMock()
        notifier.ui_chat_log = [existing_log]
        flow_instance.checkpoint_notifier = notifier

        graph = AsyncMock()
        config = {"configurable": {"thread_id": "test-workflow-123"}}

        await flow_instance._handle_workflow_failure(
            RuntimeError("boom"), graph, config
        )

        state = graph.aupdate_state.call_args[0][1]
        ui_chat_log = state["ui_chat_log"].value
        assert len(ui_chat_log) == 2
        assert ui_chat_log[0] == existing_log

        error_entry = ui_chat_log[1]
        assert error_entry["message_type"] == MessageTypeEnum.AGENT
        assert error_entry["status"] == ToolStatus.FAILURE
        assert error_entry["message_id"].startswith("error-")

    @pytest.mark.asyncio
    async def test_handle_workflow_failure_fails_pending_tool_cards(
        self, flow_instance
    ):
        pending = {
            "message_type": MessageTypeEnum.TOOL,
            "message_id": "call-1",
            "status": ToolStatus.PENDING,
        }
        done = {
            "message_type": MessageTypeEnum.TOOL,
            "message_id": "call-2",
            "status": ToolStatus.SUCCESS,
        }
        notifier = MagicMock()
        notifier.ui_chat_log = [pending, done]
        flow_instance.checkpoint_notifier = notifier

        graph = AsyncMock()

        await flow_instance._handle_workflow_failure(RuntimeError("boom"), graph, {})

        ui_chat_log = graph.aupdate_state.call_args[0][1]["ui_chat_log"].value
        assert ui_chat_log[0] == {**pending, "status": ToolStatus.FAILURE}
        assert ui_chat_log[1] == done
        assert pending["status"] == ToolStatus.PENDING

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "error",
        [RuntimeError("boom"), NotifiableAgentException("Safe message for user")],
        ids=["generic_message", "notifiable_agent_exception"],
    )
    async def test_handle_workflow_failure_marks_fixed_text_as_notice(
        self, flow_instance, error
    ):
        """Fixed failure text is marked as a notice that metadata-only sessions still show."""
        notifier = MagicMock()
        notifier.ui_chat_log = []
        flow_instance.checkpoint_notifier = notifier
        graph = AsyncMock()

        await flow_instance._handle_workflow_failure(error, graph, {})

        error_entry = graph.aupdate_state.call_args[0][1]["ui_chat_log"].value[0]
        assert error_entry["message_id"].startswith(ERROR_NOTICE_ID_PREFIX)
        reduced = reduce_ui_chat_log_entry(error_entry)
        assert reduced["content"] == error_entry["content"]

    @pytest.mark.asyncio
    async def test_handle_workflow_failure_saves_a_model_boundary_refusal(
        self, flow_instance
    ):
        """A refusal mid-run is saved with its own sentence, as a notice, not as the generic error."""
        notifier = MagicMock()
        notifier.ui_chat_log = []
        flow_instance.checkpoint_notifier = notifier
        graph = AsyncMock()
        refusal = ModelBoundaryRefusal(
            rule="boundary.model",
            set_by="acme",
            policy_version=7,
            requested_model="claude_opus_5",
            message="acme doesn't allow Claude Opus 5.",
        )
        try:
            raise RuntimeError("model call failed") from refusal
        except RuntimeError as error:
            await flow_instance._handle_workflow_failure(error, graph, {})

        error_entry = graph.aupdate_state.call_args[0][1]["ui_chat_log"].value[0]
        assert error_entry["content"] == "acme doesn't allow Claude Opus 5."
        assert error_entry["message_id"].startswith(ERROR_NOTICE_ID_PREFIX)
        assert GENERIC_WORKFLOW_ERROR_MESSAGE not in error_entry["content"]

    @pytest.mark.asyncio
    async def test_handle_workflow_failure_run_text_is_not_marked_as_notice(
        self, flow_instance
    ):
        """Text that comes from the run keeps the plain id prefix and is blanked."""
        notifier = MagicMock()
        notifier.ui_chat_log = []
        flow_instance.checkpoint_notifier = notifier
        graph = AsyncMock()

        await flow_instance._handle_workflow_failure(
            ValueError("text from the run"), graph, {}
        )

        error_entry = graph.aupdate_state.call_args[0][1]["ui_chat_log"].value[0]
        assert error_entry["message_id"].startswith("error-")
        assert not error_entry["message_id"].startswith(ERROR_NOTICE_ID_PREFIX)
        assert reduce_ui_chat_log_entry(error_entry)["content"] == ""

    @pytest.mark.asyncio
    async def test_handle_workflow_failure_does_not_leak_details(self, flow_instance):
        """Internal exception text must not appear in the UI log."""
        notifier = MagicMock()
        notifier.ui_chat_log = []
        flow_instance.checkpoint_notifier = notifier

        graph = AsyncMock()

        await flow_instance._handle_workflow_failure(
            RuntimeError("secret internal detail"), graph, {}
        )

        state = graph.aupdate_state.call_args[0][1]
        content = state["ui_chat_log"].value[0]["content"]
        assert "secret internal detail" not in content
        assert "error" in content.lower()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("pinned", "saved_a_checkpoint", "checkpointer_is_gitlab", "expected_pin"),
        [
            ("cp-pinned", True, True, None),
            ("cp-pinned", False, True, "cp-pinned"),
            ("cp-pinned", True, False, "cp-pinned"),
            (None, True, True, None),
        ],
        ids=[
            "pinned run that saved: builds on what it saved",
            "pinned run that saved nothing: stays on the pin",
            "not a GitLab saver: config unchanged",
            "unpinned run: config unchanged",
        ],
    )
    async def test_handle_workflow_failure_unpins_a_run_that_saved(
        self,
        flow_instance,
        pinned,
        saved_a_checkpoint,
        checkpointer_is_gitlab,
        expected_pin,
    ):
        """A pinned run that saved a checkpoint stores its error entry on the newest one, not on the pin."""
        notifier = MagicMock()
        notifier.ui_chat_log = []
        flow_instance.checkpoint_notifier = notifier

        graph = AsyncMock()
        graph.checkpointer = MagicMock(
            spec=GitLabWorkflow if checkpointer_is_gitlab else None
        )
        graph.checkpointer.saved_a_checkpoint = saved_a_checkpoint
        configurable = {"thread_id": "test-workflow-123", "checkpoint_ns": ""}
        if pinned:
            configurable["checkpoint_id"] = pinned
        config = {"configurable": configurable, "recursion_limit": 50}

        await flow_instance._handle_workflow_failure(
            RuntimeError("boom"), graph, config
        )

        used = graph.aupdate_state.call_args[0][0]
        assert used["configurable"].get("checkpoint_id") == expected_pin
        assert used["configurable"]["thread_id"] == "test-workflow-123"
        assert used["recursion_limit"] == 50
        # The run's own config is left as it was.
        assert config["configurable"].get("checkpoint_id") == pinned

    @pytest.mark.asyncio
    async def test_handle_workflow_failure_no_compiled_graph(self, flow_instance):
        """When compiled_graph is None, only log_exception runs."""
        await flow_instance._handle_workflow_failure(
            RuntimeError("early failure"), None, {}
        )

    @pytest.mark.asyncio
    async def test_handle_workflow_failure_aupdate_state_fails(self, flow_instance):
        """If aupdate_state raises, the error is caught and a warning is logged."""
        notifier = MagicMock()
        notifier.ui_chat_log = []
        flow_instance.checkpoint_notifier = notifier

        graph = AsyncMock()
        graph.aupdate_state.side_effect = Exception("closed")

        flow_instance.log = MagicMock()

        await flow_instance._handle_workflow_failure(RuntimeError("boom"), graph, {})

        flow_instance.log.warning.assert_called_once_with(
            "Failed to persist error ui_chat_log to checkpoint",
            workflow_id="test-workflow-123",
            exc_info=graph.aupdate_state.side_effect,
        )

    @pytest.mark.asyncio
    async def test_handle_workflow_failure_of_a_run_that_was_never_admitted_logs_no_warning(
        self, flow_instance
    ):
        """The checkpointer refuses the write of a run that was never admitted, which is expected, not a failed save."""
        notifier = MagicMock()
        notifier.ui_chat_log = []
        flow_instance.checkpoint_notifier = notifier

        graph = AsyncMock()
        graph.aupdate_state.side_effect = RunNotAdmittedError("never admitted")

        flow_instance.log = MagicMock()

        await flow_instance._handle_workflow_failure(RuntimeError("boom"), graph, {})

        flow_instance.log.warning.assert_not_called()
        flow_instance.log.info.assert_called_once_with(
            "Error not persisted to ui_chat_log: the run was never admitted",
            workflow_id="test-workflow-123",
        )

    @pytest.mark.asyncio
    async def test_handle_workflow_failure_notifiable_agent_exception_surfaces_ui_message(
        self, flow_instance
    ):
        """NotifiableAgentException surfaces ui_message in the UI chat log."""
        notifier = MagicMock()
        notifier.ui_chat_log = []
        flow_instance.checkpoint_notifier = notifier

        graph = AsyncMock()
        secret = "internal-token-shh"
        error = NotifiableAgentException(
            "Safe user-facing message", internal_detail=secret
        )

        with patch(
            "duo_workflow_service.agent_platform.v1.flows.base.log_workflow_failure"
        ) as mock_log_exception:
            await flow_instance._handle_workflow_failure(error, graph, {})

        mock_log_exception.assert_called_once()
        log_extra = mock_log_exception.call_args.kwargs["extra"]
        assert log_extra["workflow_id"] == "test-workflow-123"
        assert log_extra["internal_detail"] == secret

        state = graph.aupdate_state.call_args[0][1]
        ui_chat_log = state["ui_chat_log"].value
        assert len(ui_chat_log) == 1
        assert ui_chat_log[0]["content"] == "Safe user-facing message"
        assert secret not in ui_chat_log[0]["content"]
        assert ui_chat_log[0]["status"] == ToolStatus.FAILURE

    @pytest.mark.asyncio
    async def test_handle_workflow_failure_notifiable_agent_exception_no_internal_detail(
        self, flow_instance
    ):
        """NotifiableAgentException without internal_detail is logged without that key."""
        notifier = MagicMock()
        notifier.ui_chat_log = []
        flow_instance.checkpoint_notifier = notifier

        graph = AsyncMock()
        error = NotifiableAgentException("Safe message only")

        with patch(
            "duo_workflow_service.agent_platform.v1.flows.base.log_workflow_failure"
        ) as mock_log_exception:
            await flow_instance._handle_workflow_failure(error, graph, {})

        log_extra = mock_log_exception.call_args.kwargs["extra"]
        assert "internal_detail" not in log_extra

        state = graph.aupdate_state.call_args[0][1]
        assert state["ui_chat_log"].value[0]["content"] == "Safe message only"

    def test_recursion_limit_comes_from_the_graph_the_builder_built(
        self, flow_instance
    ):
        """The limit is the flat constant until compile, then the one the builder derives from the graph."""
        builder = MagicMock()
        builder.derived_recursion_limit.return_value = 1234
        assert flow_instance._recursion_limit() == RECURSION_LIMIT

        with patch.object(flow_instance, "_graph_builder", return_value=builder):
            flow_instance._compile("goal", MagicMock(), MagicMock())

        assert flow_instance._recursion_limit() == 1234

    @pytest.mark.asyncio
    async def test_handle_compile_and_run_exception_converts_graph_recursion_error(
        self, flow_instance
    ):
        """GraphRecursionError is converted to NotifiableAgentException before propagating."""
        notifier = MagicMock(spec=UserInterface)
        notifier.ui_chat_log = []
        flow_instance.checkpoint_notifier = notifier

        compiled_graph = AsyncMock()

        with (
            patch(
                "duo_workflow_service.agent_platform.v1.flows.base.log_workflow_failure"
            ),
            pytest.raises(TraceableException) as exc_info,
        ):
            await flow_instance._handle_compile_and_run_exception(
                GraphRecursionError(f"Recursion limit of {RECURSION_LIMIT} reached"),
                compiled_graph,
                {},
            )

        wrapped = exc_info.value.original_exception
        assert isinstance(wrapped, NotifiableAgentException)
        assert str(flow_instance._recursion_limit()) in wrapped.internal_detail
        assert (
            wrapped.ui_message
            == "The workflow reached its maximum step limit and could not complete. "
            "Please try again with a more focused goal, or break the task into smaller steps."
        )

    @pytest.mark.asyncio
    @pytest.mark.usefixtures(
        "mock_checkpointer",
        "mock_tools_registry",
        "mock_fetch_workflow_and_container_data",
    )
    async def test_run_tells_the_client_when_an_administrator_blocked_a_steps_tool(
        self, mock_flow_metadata, user, flow_type
    ):
        """The flow fails while it is built, so the notice reaches the client in the failure event only."""
        abstract_workflow.ToolsRegistry.configure.return_value = ToolsRegistry(
            enabled_tools=list(_AGENT_PRIVILEGES),
            preapproved_tools=[],
            tool_metadata={},
            denied_tools=["read_file"],
        )
        flow = Flow(
            workflow_id="test-workflow-123",
            workflow_metadata=mock_flow_metadata,
            workflow_type=flow_type,
            user=user,
            config=FlowConfig(
                flow={"entry_point": "step"},
                components=[
                    {
                        "name": "step",
                        "type": "DeterministicStepComponent",
                        "tool_name": "read_file",
                        "inputs": [{"from": "context:goal", "as": "file_path"}],
                    }
                ],
                routers=[{"from": "step", "to": "end"}],
                environment="ambient",
                version="v1",
            ),
        )

        with patch(
            "duo_workflow_service.workflows.abstract_workflow.UserInterface",
            return_value=MagicMock(spec=UserInterface, ui_chat_log=[]),
        ) as user_interface:
            await flow.run("test goal")

        assert isinstance(flow.last_error, RequiredToolBlockedByAdministratorError)
        state = user_interface.return_value.send_event.call_args.kwargs["state"]
        assert state["status"] == WorkflowStatusEnum.ERROR
        (notice,) = state["ui_chat_log"]
        assert (
            notice["content"]
            == "This flow stopped because an administrator blocked a tool it needs."
        )
        assert notice["message_id"].startswith(ERROR_NOTICE_ID_PREFIX)

    # ---------------------------------------------------------------------------
    # Envelope version validation tests
    # ---------------------------------------------------------------------------

    @pytest.fixture(name="versioned_flow_config")
    def versioned_flow_config_fixture(self):
        """Flow config with a version_constraint on agent_platform_standard_context."""
        return FlowConfig(
            flow=FlowConfigMetadata(
                entry_point="agent",
                inputs=[
                    FlowConfigInput(
                        category="agent_platform_standard_context",
                        version_constraint="^1.0.0",
                        input_schema={
                            "primary_branch": {"type": "string"},
                        },
                    ),
                ],
            ),
            components=[
                {
                    "name": "agent",
                    "type": "AgentComponent",
                    "inputs": ["context:goal"],
                    "prompt_id": "test/prompt",
                    "toolset": ["read_file"],
                },
            ],
            routers=[{"from": "agent", "to": "end"}],
            environment="ambient",
            version="v1",
        )

    @pytest.fixture(name="versioned_flow_instance")
    def versioned_flow_instance_fixture(
        self,
        mock_flow_metadata,
        user,
        versioned_flow_config,
        mock_checkpointer,  # pylint: disable=unused-argument
        mock_tools_registry,  # pylint: disable=unused-argument
        mock_state_graph,  # pylint: disable=unused-argument
        flow_type: GLReportingEventContext,
    ):
        """Flow instance using the versioned config."""
        with (
            self.mock_components(["AgentComponent"]),
            patch("duo_workflow_service.agent_platform.v1.flows.graph_builder.Router"),
        ):
            flow = Flow(
                workflow_id="test-versioned-workflow",
                workflow_metadata=mock_flow_metadata,
                workflow_type=flow_type,
                user=user,
                config=versioned_flow_config,
            )
            yield flow

    @pytest.fixture(name="higher_constraint_flow_config")
    def higher_constraint_flow_config_fixture(self):
        """Flow config with a ^1.1.0 constraint — implicit 1.0.0 envelopes must fail."""
        return FlowConfig(
            flow=FlowConfigMetadata(
                entry_point="agent",
                inputs=[
                    FlowConfigInput(
                        category="agent_platform_standard_context",
                        version_constraint="^1.1.0",
                        input_schema={
                            "primary_branch": {"type": "string"},
                        },
                    ),
                ],
            ),
            components=[
                {
                    "name": "agent",
                    "type": "AgentComponent",
                    "inputs": ["context:goal"],
                    "prompt_id": "test/prompt",
                    "toolset": ["read_file"],
                },
            ],
            routers=[{"from": "agent", "to": "end"}],
            environment="ambient",
            version="v1",
        )

    @pytest.fixture(name="higher_constraint_flow_instance")
    def higher_constraint_flow_instance_fixture(
        self,
        mock_flow_metadata,
        user,
        higher_constraint_flow_config,
        mock_checkpointer,  # pylint: disable=unused-argument
        mock_tools_registry,  # pylint: disable=unused-argument
        mock_state_graph,  # pylint: disable=unused-argument
        flow_type: GLReportingEventContext,
    ):
        """Flow instance with ^1.1.0 version constraint."""
        with (
            self.mock_components(["AgentComponent"]),
            patch("duo_workflow_service.agent_platform.v1.flows.graph_builder.Router"),
        ):
            flow = Flow(
                workflow_id="test-higher-constraint-workflow",
                workflow_metadata=mock_flow_metadata,
                workflow_type=flow_type,
                user=user,
                config=higher_constraint_flow_config,
            )
            yield flow

    def test_process_additional_context_version_satisfied(
        self, versioned_flow_instance
    ):
        """Envelope with a version that satisfies the constraint is accepted."""
        additional_context = [
            AdditionalContext(
                category="agent_platform_standard_context",
                content='{"primary_branch": "main"}',
                metadata={"version": "1.1.0"},
            )
        ]
        result = versioned_flow_instance._process_additional_context(additional_context)
        assert result["agent_platform_standard_context"]["primary_branch"] == "main"

    def test_process_additional_context_version_not_satisfied_single_envelope(
        self, versioned_flow_instance
    ):
        """A single envelope whose version does NOT satisfy the constraint raises NotifiableAgentException.

        The user-facing ``NotifiableAgentException`` carries a safe ``ui_message`` and
        chains an ``EnvelopeVersionMismatchException`` as its ``__cause__`` so the server
        can still map it to a ``FAILED_PRECONDITION`` gRPC status.
        """
        additional_context = [
            AdditionalContext(
                category="agent_platform_standard_context",
                content='{"primary_branch": "main"}',
                metadata={"version": "2.0.0"},
            )
        ]
        with pytest.raises(NotifiableAgentException) as exc_info:
            versioned_flow_instance._process_additional_context(additional_context)
        assert isinstance(exc_info.value.__cause__, EnvelopeVersionMismatchException)
        assert "2.0.0" in str(exc_info.value.__cause__)

    def test_process_additional_context_no_version_field_treated_as_1_0_0(
        self, versioned_flow_instance
    ):
        """Envelope without a version field is treated as 1.0.0 (backwards compat).

        CONTRACT — DO NOT BREAK. Older GitLab instances and Custom Flows send envelopes
        with no ``version`` field. We must keep treating those as ``1.0.0`` so existing
        senders continue to work. Changing this behaviour is a backward-incompatible
        break for any client that predates envelope versioning.
        """
        additional_context = [
            AdditionalContext(
                category="agent_platform_standard_context",
                content='{"primary_branch": "main"}',
            )
        ]
        # ^1.0.0 constraint should accept implicit 1.0.0
        result = versioned_flow_instance._process_additional_context(additional_context)
        assert result["agent_platform_standard_context"]["primary_branch"] == "main"

    def test_process_additional_context_no_constraint_uses_implicit_constraint(
        self, flow_instance
    ):
        """When no version_constraint is declared, implicit ^1.0.0 constraint is used.

        CONTRACT — DO NOT BREAK. Existing Custom Flows were authored before
        ``version_constraint`` existed and declare none. We must keep applying the
        implicit ``^1.0.0`` constraint for those flows so they continue to accept
        ``1.x.x`` envelopes. Changing this default is a backward-incompatible break for
        every flow that predates envelope versioning.
        """
        # flow_instance uses sample_flow_config which has no version_constraint
        additional_context = [
            AdditionalContext(
                category="file",
                content='{"contents": "data", "file_name": "test.txt"}',
            )
        ]
        # No version field → implicit 1.0.0, satisfies ^1.0.0, should not raise.
        result = flow_instance._process_additional_context(additional_context)
        assert result["file"]["contents"] == "data"

    def test_process_additional_context_incompatible_envelope_skipped_when_compatible_present(
        self, versioned_flow_instance
    ):
        """When multiple envelopes are present, the highest compatible version wins.

        With constraint ``^1.0.0``, version ``2.0.0`` is incompatible and ``1.1.0``
        is compatible.  ``resolve_version`` selects ``1.1.0`` as the best match, so
        the result comes from the ``1.1.0`` envelope (``primary_branch == "main"``).
        """
        additional_context = [
            AdditionalContext(
                category="agent_platform_standard_context",
                content='{"primary_branch": "feature"}',
                metadata={"version": "2.0.0"},
            ),
            AdditionalContext(
                category="agent_platform_standard_context",
                content='{"primary_branch": "main"}',
                metadata={"version": "1.1.0"},
            ),
        ]
        result = versioned_flow_instance._process_additional_context(additional_context)
        assert result["agent_platform_standard_context"]["primary_branch"] == "main"

    def test_process_additional_context_all_envelopes_incompatible_raises(
        self, versioned_flow_instance
    ):
        """When all envelopes are incompatible with the constraint, NotifiableAgentException is raised."""
        additional_context = [
            AdditionalContext(
                category="agent_platform_standard_context",
                content='{"primary_branch": "main"}',
                metadata={"version": "2.0.0"},
            ),
            AdditionalContext(
                category="agent_platform_standard_context",
                content='{"primary_branch": "main"}',
                metadata={"version": "3.0.0"},
            ),
        ]
        with pytest.raises(NotifiableAgentException) as exc_info:
            versioned_flow_instance._process_additional_context(additional_context)
        assert isinstance(exc_info.value.__cause__, EnvelopeVersionMismatchException)

    def test_process_additional_context_highest_compatible_version_selected(
        self, versioned_flow_instance
    ):
        """When multiple envelopes all satisfy the constraint, the highest version wins.

        Both ``1.0.0`` and ``1.1.0`` satisfy ``^1.0.0``.  ``resolve_version`` returns
        ``1.1.0`` as the best match, so the result comes from the ``1.1.0`` envelope.
        """
        additional_context = [
            AdditionalContext(
                category="agent_platform_standard_context",
                content='{"primary_branch": "old"}',
                metadata={"version": "1.0.0"},
            ),
            AdditionalContext(
                category="agent_platform_standard_context",
                content='{"primary_branch": "new"}',
                metadata={"version": "1.1.0"},
            ),
        ]
        result = versioned_flow_instance._process_additional_context(additional_context)
        assert result["agent_platform_standard_context"]["primary_branch"] == "new"

    def test_process_additional_context_implicit_version_fails_higher_constraint(
        self, higher_constraint_flow_instance
    ):
        """An envelope without a version field is treated as 1.0.0, which fails ^1.1.0.

        The implicit baseline "1.0.0" must appear in the ``__cause__`` detail so
        operators can diagnose the mismatch without inspecting the envelope payload.
        """
        additional_context = [
            AdditionalContext(
                category="agent_platform_standard_context",
                content='{"primary_branch": "main"}',
            )
        ]
        with pytest.raises(NotifiableAgentException) as exc_info:
            higher_constraint_flow_instance._process_additional_context(
                additional_context
            )
        assert isinstance(exc_info.value.__cause__, EnvelopeVersionMismatchException)
        assert "1.0.0" in str(exc_info.value.__cause__)

    @pytest.mark.parametrize(
        "bad_version",
        ["not_a_version", "abc.def.ghi", "!!invalid!!"],
    )
    def test_process_additional_context_malformed_envelope_version_raises(
        self, versioned_flow_instance, bad_version
    ):
        """A malformed string version field is passed to resolve_version which skips it.

        With no parseable candidates, ``resolve_version`` raises ``ValueError`` and
        the method surfaces a ``NotifiableAgentException`` chained from
        ``EnvelopeVersionMismatchException``.
        """
        additional_context = [
            AdditionalContext(
                category="agent_platform_standard_context",
                content='{"primary_branch": "main"}',
                metadata={"version": bad_version},
            )
        ]
        with pytest.raises(NotifiableAgentException) as exc_info:
            versioned_flow_instance._process_additional_context(additional_context)
        assert isinstance(exc_info.value.__cause__, EnvelopeVersionMismatchException)

    def test_process_additional_context_non_string_version_treated_as_implicit(
        self, versioned_flow_instance
    ):
        """A non-string JSON version field (e.g. a number) falls back to implicit 1.0.0.

        ``str(1.0)`` produces ``"1.0"`` which semver cannot parse; the fix treats
        non-string values as absent so they default to ``"1.0.0"`` instead of
        triggering a spurious version-mismatch error.
        """
        additional_context = [
            AdditionalContext(
                category="agent_platform_standard_context",
                content='{"primary_branch": "main"}',
                # Integer in metadata — not a string version; should be treated as 1.0.0
                metadata={"version": 1},
            )
        ]
        result = versioned_flow_instance._process_additional_context(additional_context)
        assert result["agent_platform_standard_context"]["primary_branch"] == "main"

    def test_resolve_envelope_content_raises_when_no_constraint_and_empty_content(
        self, flow_instance
    ):
        """Envelope with None content raises ValueError in the unconstrained branch."""
        additional_context = [AdditionalContext(category="file", content=None)]
        with pytest.raises(
            ValueError, match="content must be specified for input 'file'"
        ):
            flow_instance._process_additional_context(additional_context)

    def test_resolve_envelope_content_raises_when_constraint_and_empty_content(
        self, versioned_flow_instance
    ):
        """Envelope with None content raises ValueError in the versioned branch."""
        additional_context = [
            AdditionalContext(category="agent_platform_standard_context", content=None)
        ]
        with pytest.raises(
            ValueError,
            match="content must be specified for input 'agent_platform_standard_context'",
        ):
            versioned_flow_instance._process_additional_context(additional_context)

    # ---------------------------------------------------------------------------
    # Default-fallback consistency contract
    # ---------------------------------------------------------------------------

    def test_default_version_satisfies_default_constraint(self):
        """The default version must satisfy the default constraint.

        CONTRACT — DO NOT BREAK. Unversioned envelopes fall back to
        ``_ENVELOPE_DEFAULT_VERSION`` and flows without a declared constraint fall back
        to ``_ENVELOPE_DEFAULT_CONSTRAINT``. Both defaults are applied independently, so
        if someone bumps the default version (e.g. to ``2.0.0``) without also updating
        the default constraint, every older Custom Flow relying on the implicit
        constraint would suddenly reject the implicit envelope version. This test guards
        that invariant: the default version must always be resolvable against the default
        constraint.
        """
        resolved = resolve_version(
            [_ENVELOPE_DEFAULT_VERSION], _ENVELOPE_DEFAULT_CONSTRAINT
        )
        assert resolved == _ENVELOPE_DEFAULT_VERSION

    # ---------------------------------------------------------------------------
    # Warning-log tests for default fallbacks
    # ---------------------------------------------------------------------------

    def test_warning_emitted_when_default_constraint_used(self, flow_instance):
        """A warning is logged when no version_constraint is declared for an input category.

        ``flow_instance`` uses ``sample_flow_config`` which has no ``version_constraint``
        on its inputs, so ``_ENVELOPE_DEFAULT_CONSTRAINT`` is substituted and a warning
        must be emitted.
        """
        additional_context = [
            AdditionalContext(
                category="file",
                content='{"contents": "data", "file_name": "test.txt"}',
                metadata={"version": "1.0.0"},
            )
        ]
        with capture_logs() as cap_logs:
            flow_instance._process_additional_context(additional_context)

        warning_events = [
            log
            for log in cap_logs
            if log.get("log_level") == "warning"
            and "version_constraint" in log.get("event", "")
        ]
        assert warning_events, (
            f"Expected a warning about missing version_constraint, got: {cap_logs}"
        )
        assert warning_events[0]["category"] == "file"
        assert "default_constraint" in warning_events[0]

    def test_no_warning_when_explicit_constraint_provided(
        self, versioned_flow_instance
    ):
        """No default-constraint warning is emitted when version_constraint is explicitly set.

        ``versioned_flow_instance`` uses a config with ``version_constraint="^1.0.0"``,
        so the fallback path must NOT be taken.
        """
        additional_context = [
            AdditionalContext(
                category="agent_platform_standard_context",
                content='{"primary_branch": "main"}',
                metadata={"version": "1.0.0"},
            )
        ]
        with capture_logs() as cap_logs:
            versioned_flow_instance._process_additional_context(additional_context)

        constraint_warnings = [
            log
            for log in cap_logs
            if log.get("log_level") == "warning"
            and "version_constraint" in log.get("event", "")
        ]
        assert constraint_warnings == [], (
            f"Unexpected default-constraint warning(s): {constraint_warnings}"
        )

    def test_warning_emitted_when_default_version_used(self, flow_instance):
        """A warning is logged when an envelope payload does not declare a version field.

        The envelope has no ``metadata`` (and therefore no ``version``), so
        ``_ENVELOPE_DEFAULT_VERSION`` is substituted and a warning must be emitted.
        """
        additional_context = [
            AdditionalContext(
                category="file",
                content='{"contents": "data", "file_name": "test.txt"}',
                # No metadata / version field → default version substituted
            )
        ]
        with capture_logs() as cap_logs:
            flow_instance._process_additional_context(additional_context)

        version_warnings = [
            log
            for log in cap_logs
            if log.get("log_level") == "warning"
            and "default version" in log.get("event", "")
        ]
        assert version_warnings, (
            f"Expected a warning about missing envelope version, got: {cap_logs}"
        )
        assert version_warnings[0]["category"] == "file"
        assert "default_version" in version_warnings[0]

    def test_no_warning_when_explicit_version_provided(self, flow_instance):
        """No default-version warning is emitted when the envelope declares an explicit version.

        The envelope carries ``metadata={"version": "1.0.0"}``, so the fallback
        path must NOT be taken.
        """
        additional_context = [
            AdditionalContext(
                category="file",
                content='{"contents": "data", "file_name": "test.txt"}',
                metadata={"version": "1.0.0"},
            )
        ]
        with capture_logs() as cap_logs:
            flow_instance._process_additional_context(additional_context)

        version_warnings = [
            log
            for log in cap_logs
            if log.get("log_level") == "warning"
            and "default version" in log.get("event", "")
        ]
        assert version_warnings == [], (
            f"Unexpected default-version warning(s): {version_warnings}"
        )

    @staticmethod
    def _checkpoint_tuple_with_status(checkpoint_id, status, checkpoint_ns=""):
        # Deliberately unannotated: langgraph's Checkpoint TypedDict requires
        # many keys irrelevant to these tests, and existing checkpoint-building
        # test fixtures follow the same partial-dict convention.
        return CheckpointTuple(
            config={
                "configurable": {
                    "thread_id": "test-workflow-123",
                    "checkpoint_id": checkpoint_id,
                    "checkpoint_ns": checkpoint_ns,
                }
            },
            checkpoint={
                "id": checkpoint_id,
                "channel_values": {"status": status},
            },
            metadata={},
            parent_config=None,
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "statuses_newest_first,expected_boundary_id,expected_input_type",
        [
            (
                [
                    ("cp-2", WorkflowStatusEnum.EXECUTION),
                    ("cp-1", WorkflowStatusEnum.INPUT_REQUIRED),
                    ("cp-0", WorkflowStatusEnum.NOT_STARTED),
                ],
                "cp-1",
                Command,
            ),
            (
                # The chat engine's turn boundary is a rest point too.
                [
                    ("cp-2", WorkflowStatusEnum.EXECUTION),
                    ("cp-1", WorkflowStatusEnum.IDLE),
                    ("cp-0", WorkflowStatusEnum.NOT_STARTED),
                ],
                "cp-1",
                Command,
            ),
            (
                [
                    ("cp-1", WorkflowStatusEnum.EXECUTION),
                    ("cp-0", WorkflowStatusEnum.PLANNING),
                ],
                "cp-0",
                dict,
            ),
            (
                [
                    ("cp-1", WorkflowStatusEnum.EXECUTION),
                    ("cp-0", WorkflowStatusEnum.NOT_STARTED),
                ],
                "cp-0",
                dict,
            ),
            (
                # First-turn stop: components never wrote EXECUTION, so every
                # checkpoint still carries NOT_STARTED. The walk must fall
                # through to the OLDEST checkpoint (session start), not stop at
                # the newest mid-turn one.
                [
                    ("cp-2", WorkflowStatusEnum.NOT_STARTED),
                    ("cp-1", WorkflowStatusEnum.NOT_STARTED),
                    ("cp-0", WorkflowStatusEnum.NOT_STARTED),
                ],
                "cp-0",
                dict,
            ),
            (
                # Empty chain: no checkpoints at all → no boundary to pin.
                [],
                None,
                dict,
            ),
        ],
        ids=[
            "input_required_boundary_resolves_to_resume",
            "idle_boundary_resolves_to_resume",
            "no_pause_falls_back_to_oldest_checkpoint",
            "not_started_chain_resolves_to_session_start",
            "mid_turn_not_started_does_not_short_circuit",
            "empty_chain_resolves_to_start_without_pinning",
        ],
    )
    @pytest.mark.usefixtures("mock_fetch_workflow_and_container_data")
    async def test_flow_resolve_stop_recovery(
        self,
        flow_instance: Flow,
        mock_checkpointer,
        mock_state_graph,
        statuses_newest_first,
        expected_boundary_id,
        expected_input_type,
    ):
        """Flow._resolve_stop_recovery walks the checkpoint chain newest-first and resolves the correct boundary.

        Each case drives the workflow through the public ``run()`` entry point with
        ``STOP_RECOVERY`` as the initial status event, then inspects the ``input`` and
        ``config`` kwargs forwarded to the compiled graph's ``astream`` call:

        - ``input`` reflects the resolved event: ``Command`` for an INPUT_REQUIRED boundary
            (RESUME), ``dict`` otherwise (START).
        - ``config["configurable"]["checkpoint_id"]`` is pinned to the boundary checkpoint —
            the newest INPUT_REQUIRED pause, or the oldest checkpoint (session start) when no
            pause exists — and absent only when the chain is empty.
        - ``cancelled_turn_context`` receives the boundary as the delta baseline on RESUME,
            and an empty baseline (``None``) on START — the whole visible exchange, including
            the cancelled instruction in the session-start checkpoint, is the cancelled turn.
            Its return value is forwarded into ``context.inputs[_CANCELLED_TURN_CATEGORY]``.
        """
        goal = "test goal"
        mock_checkpointer.initial_status_event = WorkflowStatusEventEnum.STOP_RECOVERY

        checkpoint_tuples = [
            self._checkpoint_tuple_with_status(
                checkpoint_id,
                # raw strings, mirroring what checkpoint decompression yields
                status.value,
            )
            for checkpoint_id, status in statuses_newest_first
        ]

        async def fake_checkpoints_reversed(*, matches=lambda _: True, **_kwargs):
            for ct in checkpoint_tuples:
                if matches(ct.checkpoint.get("channel_values", {})):
                    yield ct

        mock_checkpointer.checkpoints_reversed = fake_checkpoints_reversed
        fake_cancelled_turn = [
            {"message_type": MessageTypeEnum.USER, "content": "do it"}
        ]

        with patch(
            "duo_workflow_service.agent_platform.v1.flows.base.cancelled_turn_context",
            return_value=fake_cancelled_turn,
        ) as mock_cancelled_turn_context:
            await flow_instance.run(goal)

        call_kwargs = mock_state_graph.compile.return_value.astream.call_args[1]
        graph_input = call_kwargs.get("input")
        graph_config = call_kwargs.get("config", {})

        assert isinstance(graph_input, expected_input_type)
        if expected_boundary_id is None:
            assert "checkpoint_id" not in graph_config.get("configurable", {})
        else:
            assert graph_config["configurable"]["checkpoint_id"] == expected_boundary_id

        # cancelled_turn_context is called once and its return value is forwarded
        # into context.inputs — the content of the latest arg is the
        # responsibility of _decode_tip_checkpoint, tested separately. The
        # boundary arg (delta baseline) is this method's decision: the boundary
        # checkpoint on RESUME, an empty baseline on START (rollback anchor and
        # delta baseline are two different questions).
        mock_cancelled_turn_context.assert_called_once()
        delta_boundary = mock_cancelled_turn_context.call_args.kwargs["boundary"]
        if expected_input_type is Command:
            assert delta_boundary is not None
            assert (
                delta_boundary.config["configurable"]["checkpoint_id"]
                == expected_boundary_id
            )
        else:
            assert delta_boundary is None

        if isinstance(graph_input, Command):
            assert graph_input.update is not None
            inputs = graph_input.update["context"]["inputs"]
        else:
            inputs = graph_input["context"]["inputs"]
        assert inputs[CANCELLED_TURN_CATEGORY] == fake_cancelled_turn

    @pytest.mark.asyncio
    @pytest.mark.usefixtures("mock_fetch_workflow_and_container_data")
    async def test_flow_resolve_stop_recovery_skips_nested_lineages(
        self,
        flow_instance: Flow,
        mock_checkpointer,
        mock_state_graph,
    ):
        """The boundary is pinned into the top-level graph's config, so only its own lineage can supply one.

        ``checkpoints_reversed`` returns every lineage mixed together, and a delegated subagent that paused on
        ``require_input`` writes INPUT_REQUIRED into the shared ``status`` channel — resuming the top-level graph from
        that checkpoint would restore a subagent's state.
        """
        goal = "test goal"
        mock_checkpointer.initial_status_event = WorkflowStatusEventEnum.STOP_RECOVERY

        checkpoint_tuples = [
            self._checkpoint_tuple_with_status(
                "cp-nested",
                WorkflowStatusEnum.INPUT_REQUIRED.value,
                checkpoint_ns="delegation:task-1",
            ),
            self._checkpoint_tuple_with_status(
                "cp-top", WorkflowStatusEnum.INPUT_REQUIRED.value
            ),
        ]

        async def fake_checkpoints_reversed(*, matches=lambda _: True, **_kwargs):
            for checkpoint_tuple in checkpoint_tuples:
                if matches(checkpoint_tuple.checkpoint.get("channel_values", {})):
                    yield checkpoint_tuple

        mock_checkpointer.checkpoints_reversed = fake_checkpoints_reversed

        with patch(
            "duo_workflow_service.agent_platform.v1.flows.base.cancelled_turn_context",
            return_value=[],
        ):
            await flow_instance.run(goal)

        call_kwargs = mock_state_graph.compile.return_value.astream.call_args[1]
        assert call_kwargs["config"]["configurable"]["checkpoint_id"] == "cp-top", (
            "the newer nested pause must not become the top-level graph's resume pin"
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "statuses_newest_first,expected_boundary_id,expected_input_type",
        [
            (
                [
                    ("cp-2", WorkflowStatusEnum.EXECUTION),
                    ("cp-1", WorkflowStatusEnum.INPUT_REQUIRED),
                    ("cp-0", WorkflowStatusEnum.NOT_STARTED),
                ],
                "cp-1",
                Command,
            ),
            (
                [
                    ("cp-1", WorkflowStatusEnum.NOT_STARTED),
                    ("cp-0", WorkflowStatusEnum.NOT_STARTED),
                ],
                "cp-0",
                dict,
            ),
        ],
        ids=["input_required_boundary", "oldest_checkpoint_boundary"],
    )
    async def test_flow_resolve_stop_recovery_pages_status_only_with_incremental_checkpoints(
        self,
        flow_instance: Flow,
        mock_checkpointer,
        mock_state_graph,
        mock_fetch_workflow_and_container_data,
        statuses_newest_first,
        expected_boundary_id,
        expected_input_type,
    ):
        """With incremental checkpoints, the walk pages only the status channel.

        A RESUME boundary is then fetched in full through by_thread_ts for the delta baseline; a START boundary needs
        only its id, so it is not fetched.
        """
        mock_checkpointer.initial_status_event = WorkflowStatusEventEnum.STOP_RECOVERY
        project, namespace, workflow_config = (
            mock_fetch_workflow_and_container_data.return_value
        )
        mock_fetch_workflow_and_container_data.return_value = (
            project,
            namespace,
            {**workflow_config, "incremental_checkpoints_enabled": True},
        )
        requested_channels = []

        async def fake_checkpoints_reversed(*, channels=None, **_kwargs):
            requested_channels.append(channels)
            for checkpoint_id, status in statuses_newest_first:
                yield self._checkpoint_tuple_with_status(checkpoint_id, status.value)

        mock_checkpointer.checkpoints_reversed = fake_checkpoints_reversed
        full_boundary = self._checkpoint_tuple_with_status(
            expected_boundary_id, WorkflowStatusEnum.INPUT_REQUIRED.value
        )
        full_boundary.checkpoint["channel_values"]["ui_chat_log"] = []
        mock_checkpointer.fetch_checkpoint = AsyncMock(return_value=full_boundary)

        with patch(
            "duo_workflow_service.agent_platform.v1.flows.base.cancelled_turn_context",
            return_value=[],
        ) as mock_cancelled_turn_context:
            await flow_instance.run("test goal")

        assert requested_channels == [["status"]]
        call_kwargs = mock_state_graph.compile.return_value.astream.call_args[1]
        assert isinstance(call_kwargs["input"], expected_input_type)
        assert (
            call_kwargs["config"]["configurable"]["checkpoint_id"]
            == expected_boundary_id
        )
        delta_boundary = mock_cancelled_turn_context.call_args.kwargs["boundary"]
        if expected_input_type is Command:
            mock_checkpointer.fetch_checkpoint.assert_awaited_once_with(
                expected_boundary_id
            )
            assert delta_boundary is full_boundary
        else:
            mock_checkpointer.fetch_checkpoint.assert_not_awaited()
            assert delta_boundary is None

    @pytest.mark.asyncio
    async def test_flow_resolve_stop_recovery_fails_when_the_boundary_is_missing(
        self,
        flow_instance: Flow,
        mock_checkpointer,
        mock_state_graph,
        mock_fetch_workflow_and_container_data,
    ):
        """A RESUME boundary that the walk listed but by_thread_ts cannot find fails the run, instead of resuming
        without the rollback pin."""
        mock_checkpointer.initial_status_event = WorkflowStatusEventEnum.STOP_RECOVERY
        project, namespace, workflow_config = (
            mock_fetch_workflow_and_container_data.return_value
        )
        mock_fetch_workflow_and_container_data.return_value = (
            project,
            namespace,
            {**workflow_config, "incremental_checkpoints_enabled": True},
        )

        async def fake_checkpoints_reversed(**_kwargs):
            yield self._checkpoint_tuple_with_status(
                "cp-0", WorkflowStatusEnum.INPUT_REQUIRED.value
            )

        mock_checkpointer.checkpoints_reversed = fake_checkpoints_reversed
        mock_checkpointer.fetch_checkpoint = AsyncMock(return_value=None)

        with patch(
            "duo_workflow_service.agent_platform.v1.flows.base.log_workflow_failure"
        ) as mock_log_exception:
            await flow_instance.run("test goal")

        mock_state_graph.compile.return_value.astream.assert_not_called()
        mock_log_exception.assert_called_once()
        error = mock_log_exception.call_args[0][0]
        assert isinstance(error, CheckpointFetchError)
        assert "cp-0" in str(error)

    @pytest.mark.asyncio
    @pytest.mark.usefixtures("mock_fetch_workflow_and_container_data")
    async def test_flow_resolve_stop_recovery_keeps_full_pages_without_incremental_checkpoints(
        self,
        flow_instance: Flow,
        mock_checkpointer,
        mock_state_graph,
    ):
        """Without incremental checkpoints Rails has no by_thread_ts read, so the walk pages full checkpoints and
        resumes from the walked boundary."""
        mock_checkpointer.initial_status_event = WorkflowStatusEventEnum.STOP_RECOVERY
        requested_channels = []

        async def fake_checkpoints_reversed(*, channels=None, **_kwargs):
            requested_channels.append(channels)
            yield self._checkpoint_tuple_with_status(
                "cp-0", WorkflowStatusEnum.INPUT_REQUIRED.value
            )

        mock_checkpointer.checkpoints_reversed = fake_checkpoints_reversed

        with patch(
            "duo_workflow_service.agent_platform.v1.flows.base.cancelled_turn_context",
            return_value=[],
        ):
            await flow_instance.run("test goal")

        assert requested_channels == [None]
        mock_checkpointer.fetch_checkpoint.assert_not_awaited()
        call_kwargs = mock_state_graph.compile.return_value.astream.call_args[1]
        assert call_kwargs["config"]["configurable"]["checkpoint_id"] == "cp-0"

    @pytest.mark.asyncio
    @pytest.mark.usefixtures("mock_fetch_workflow_and_container_data")
    async def test_flow_resolve_stop_recovery_without_checkpoints_reversed(
        self,
        flow_instance: Flow,
        mock_checkpointer,
        mock_state_graph,
    ):
        """When the checkpointer is not a GitLabWorkflow (e.g. offline MemorySaver mode), _resolve_stop_recovery falls
        back to RETRY so the run continues from the latest checkpoint without attempting the boundary walk."""
        goal = "test goal"
        mock_checkpointer.initial_status_event = WorkflowStatusEventEnum.STOP_RECOVERY
        # Swap in a plain Mock (no GitLabWorkflow spec) to simulate a non-GitLabWorkflow checkpointer.
        non_gitlab_checkpointer = Mock()
        non_gitlab_checkpointer.initial_status_event = (
            WorkflowStatusEventEnum.STOP_RECOVERY
        )
        non_gitlab_checkpointer.aget_tuple = AsyncMock(return_value=None)
        # Like `MemorySaver`, it has no entry status event to send once the run is admitted.
        del non_gitlab_checkpointer.admit
        mock_gitlab_workflow = AsyncMock()
        mock_gitlab_workflow.__aenter__ = AsyncMock(
            return_value=non_gitlab_checkpointer
        )
        mock_gitlab_workflow.__aexit__ = AsyncMock(return_value=None)
        with patch(
            "duo_workflow_service.workflows.abstract_workflow.GitLabWorkflow",
            return_value=mock_gitlab_workflow,
        ):
            await flow_instance.run(goal)

        call_kwargs = mock_state_graph.compile.return_value.astream.call_args[1]
        graph_input = call_kwargs.get("input")
        graph_config = call_kwargs.get("config", {})

        # RETRY with no checkpoint → falls through to get_workflow_state (a dict)
        assert isinstance(graph_input, dict)
        assert "checkpoint_id" not in graph_config.get("configurable", {})

    @pytest.mark.asyncio
    async def test_get_graph_input_unchanged_for_resume_and_start(
        self, flow_instance: Flow, checkpoint_tuple
    ):
        """Regression guard: get_graph_input's behavior for START/RESUME/RETRY is unchanged by the stop-recovery fix,
        and STOP_RECOVERY itself (resolved before get_graph_input ever runs) falls into the catch-all None branch."""
        flow_instance._project = None
        flow_instance._namespace = None

        start_input = await flow_instance.get_graph_input(
            "test goal", WorkflowStatusEventEnum.START, None
        )
        assert isinstance(start_input, dict)
        assert start_input["context"]["goal"] == "test goal"
        assert start_input["status"] == WorkflowStatusEnum.NOT_STARTED

        resume_input = await flow_instance.get_graph_input(
            "test goal", WorkflowStatusEventEnum.RESUME, None
        )
        assert isinstance(resume_input, Command)
        assert resume_input.resume["event_type"] == FlowEventType.RESPONSE  # type: ignore[index]
        assert resume_input.resume["message"] == "test goal"  # type: ignore[index]

        retry_with_checkpoint = await flow_instance.get_graph_input(
            "test goal", WorkflowStatusEventEnum.RETRY, checkpoint_tuple
        )
        assert retry_with_checkpoint is None

        retry_without_checkpoint = await flow_instance.get_graph_input(
            "test goal", WorkflowStatusEventEnum.RETRY, None
        )
        assert isinstance(retry_without_checkpoint, dict)

        stop_recovery_input = await flow_instance.get_graph_input(
            "test goal", WorkflowStatusEventEnum.STOP_RECOVERY, checkpoint_tuple
        )
        assert stop_recovery_input is None

    @pytest.mark.asyncio
    async def test_flow_resolve_stop_recovery_decode_failure_degrades_gracefully(
        self,
        flow_instance: Flow,
        mock_checkpointer,
        mock_state_graph,
        mock_fetch_workflow_and_container_data,
    ):
        """When decode_graphql_checkpoint raises, _decode_tip_checkpoint logs a warning and the run continues without a
        cancelled_turn envelope — no crash, no silent data loss."""
        mock_checkpointer.initial_status_event = WorkflowStatusEventEnum.STOP_RECOVERY
        boundary_tuple = self._checkpoint_tuple_with_status(
            "cp-0", WorkflowStatusEnum.INPUT_REQUIRED.value
        )

        async def fake_checkpoints_reversed(*, matches=lambda _: True, **_kwargs):
            if matches(boundary_tuple.checkpoint.get("channel_values", {})):
                yield boundary_tuple

        mock_checkpointer.checkpoints_reversed = fake_checkpoints_reversed
        mock_checkpointer.decode_graphql_checkpoint = Mock(
            side_effect=RuntimeError("simulated decode failure")
        )
        # Inject a truthy latest_checkpoint so _decode_tip_checkpoint reaches the decode call.
        project, namespace, workflow_config = (
            mock_fetch_workflow_and_container_data.return_value
        )
        mock_fetch_workflow_and_container_data.return_value = (
            project,
            namespace,
            {**workflow_config, "latest_checkpoint": {"raw": "sentinel"}},
        )

        with capture_logs() as cap_logs:
            await flow_instance.run("test goal")

        warning_events = [
            log
            for log in cap_logs
            if log.get("log_level") == "warning"
            and "cancelled_turn" in log.get("event", "")
        ]
        assert warning_events, "Expected a warning about decode failure"

        call_kwargs = mock_state_graph.compile.return_value.astream.call_args[1]
        graph_input = call_kwargs.get("input")
        # Boundary was INPUT_REQUIRED → RESUME → Command; run completed despite decode failure.
        assert isinstance(graph_input, Command)
        assert CANCELLED_TURN_CATEGORY not in (graph_input.update or {}).get(
            "context", {}
        ).get("inputs", {})

    def test_decode_tip_checkpoint_returns_none_for_non_gitlab_workflow_checkpointer(
        self,
        flow_instance: Flow,
    ):
        """_decode_tip_checkpoint returns None without attempting a decode when the checkpointer is not a GitLabWorkflow
        (e.g. a MemorySaver used in offline mode)."""
        non_gitlab_checkpointer = Mock()

        result = flow_instance._decode_tip_checkpoint(non_gitlab_checkpointer)

        assert result is None


@pytest.mark.usefixtures("mock_duo_workflow_service_container")
class TestSetTrackingContextFromAdditionalContext:
    """Tests for _set_tracking_context_from_additional_context called during Flow.__init__."""

    def _create_flow(self, user, additional_context=None):
        config = FlowConfig(
            flow=FlowConfigMetadata(
                entry_point="agent",
                inputs=[],
            ),
            components=[
                {
                    "name": "agent",
                    "type": "AgentComponent",
                    "inputs": ["context:goal"],
                    "prompt_id": "test/prompt",
                    "prompt_version": "v1",
                    "toolset": ["read_file"],
                },
            ],
            routers=[{"from": "agent", "to": "end"}],
            environment="ambient",
            version="v1",
        )
        flow_type = GLReportingEventContext.from_workflow_definition("chat")
        with (
            patch(
                "duo_workflow_service.agent_platform.v1.flows.graph_builder.load_component_class"
            ) as mock_load_class,
            patch("duo_workflow_service.agent_platform.v1.flows.graph_builder.Router"),
        ):
            mock_component = MagicMock(spec=BaseComponent)
            mock_component.__entry_hook__.return_value = "agent_entry_node"
            mock_load_class.return_value = MagicMock(return_value=mock_component)
            return Flow(
                workflow_id="test-id",
                workflow_metadata={
                    "git_url": "https://gitlab.com/test/project",
                    "git_sha": "abc123",
                    "extended_logging": False,
                },
                workflow_type=flow_type,
                user=user,
                config=config,
                additional_context=additional_context,
            )

    def test_sets_merge_request_url_and_pipeline_source(self, user):
        mr_token = merge_request_url_context.set(None)
        ps_token = pipeline_source_context.set(None)
        try:
            self._create_flow(
                user,
                additional_context=[
                    AdditionalContext(
                        category="merge_request",
                        content='{"url": "https://gitlab.com/project/-/merge_requests/1"}',
                    ),
                    AdditionalContext(
                        category="pipeline",
                        content='{"source_branch": "main", "source": "merge_request_event"}',
                    ),
                ],
            )
            assert (
                merge_request_url_context.get()
                == "https://gitlab.com/project/-/merge_requests/1"
            )
            assert pipeline_source_context.get() == "merge_request_event"
        finally:
            merge_request_url_context.reset(mr_token)
            pipeline_source_context.reset(ps_token)

    def test_handles_invalid_merge_request_json(self, user):
        mr_token = merge_request_url_context.set(None)
        try:
            self._create_flow(
                user,
                additional_context=[
                    AdditionalContext(
                        category="merge_request",
                        content="not valid json",
                    ),
                ],
            )
            assert merge_request_url_context.get() is None
        finally:
            merge_request_url_context.reset(mr_token)

    def test_handles_invalid_pipeline_json(self, user):
        ps_token = pipeline_source_context.set(None)
        try:
            self._create_flow(
                user,
                additional_context=[
                    AdditionalContext(
                        category="pipeline",
                        content="not valid json",
                    ),
                ],
            )
            assert pipeline_source_context.get() is None
        finally:
            pipeline_source_context.reset(ps_token)

    def test_no_context_set_without_additional_context(self, user):
        mr_token = merge_request_url_context.set(None)
        ps_token = pipeline_source_context.set(None)
        try:
            self._create_flow(user)
            assert merge_request_url_context.get() is None
            assert pipeline_source_context.get() is None
        finally:
            merge_request_url_context.reset(mr_token)
            pipeline_source_context.reset(ps_token)


AI_CATALOG_REF = {
    "source": "ai-catalog",
    "item_type": "agent",
    "item_id": "53",
    "version": "1.0.0",
}
WORKSPACE_REF = {"source": "workspace", "item_type": "agent_template", "item_id": "*"}
_WORKSPACE_AGENT = {
    "name": "tester",
    "description": "Runs tests.",
    "prompt": "Run tests.",
}


@pytest.mark.usefixtures("mock_duo_workflow_service_container")
class TestPrepareCompileFetchesCatalogAgents:
    """``Flow._prepare_compile`` fetches AI Catalog agents before the graph is built."""

    @staticmethod
    def _agent() -> AiCatalogAgent:
        return AiCatalogAgent.model_validate(
            {
                "item_id": "53",
                "version": "1.0.0",
                "name": "Code Reviewer",
                "description": "Reviews code.",
                "prompt": "You review code.",
            }
        )

    @staticmethod
    def _flow(include, user, subagents=None) -> Flow:
        component = {
            "name": "agent",
            "type": "AgentComponent",
            "inputs": ["context:goal"],
            "prompt_id": "test/prompt",
            "prompt_version": "v1",
            "toolset": [],
        }
        if subagents is not None:
            component["subagents"] = subagents

        config = FlowConfig(
            flow=FlowConfigMetadata(entry_point="agent"),
            components=[component],
            routers=[{"from": "agent", "to": "end"}],
            environment="ambient",
            version="v1",
            include=include,
        )
        return Flow(
            workflow_id="44",
            workflow_metadata={},
            workflow_type=GLReportingEventContext.from_workflow_definition("chat"),
            user=user,
            config=config,
        )

    @pytest.fixture(name="fetch")
    def fetch_fixture(self):
        with patch(
            "duo_workflow_service.agent_platform.v1.catalog.loader.fetch_catalog_agents",
            new=AsyncMock(return_value=FetchedCatalogAgents(agents=[self._agent()])),
        ) as fetch:
            yield fetch

    @pytest.mark.asyncio
    async def test_a_flow_that_references_the_catalog_fetches_its_agents(
        self, fetch, user
    ):
        flow = self._flow([AI_CATALOG_REF], user)

        await flow._prepare_compile()

        fetch.assert_awaited_once_with(flow._http_client, "44")
        assert [a.item_id for a in flow._catalog_items.ai_catalog_agents] == ["53"]

    @pytest.mark.asyncio
    async def test_the_fetched_agents_keep_the_request_workspace_agents(
        self, fetch, user
    ):
        flow = self._flow([AI_CATALOG_REF], user)
        flow._catalog_items = CatalogItems(
            workspace_agents=[
                {
                    "name": "tester",
                    "description": "Runs tests.",
                    "prompt": "You run tests.",
                }
            ]
        )

        await flow._prepare_compile()

        assert [a.name for a in flow._catalog_items.workspace_agents] == [
            "workspace/agents/tester"
        ]
        assert len(flow._catalog_items.ai_catalog_agents) == 1

    @pytest.mark.asyncio
    @pytest.mark.parametrize("include", [None, [], [WORKSPACE_REF]])
    async def test_a_flow_without_catalog_references_makes_no_request(
        self, fetch, user, include
    ):
        flow = self._flow(include, user)

        await flow._prepare_compile()

        fetch.assert_not_awaited()
        assert flow._catalog_items.ai_catalog_agents == []

    @pytest.mark.asyncio
    async def test_a_skip_reason_is_recorded_for_the_binding(self, fetch, user):
        fetch.return_value = FetchedCatalogAgents(
            skipped_reason="custom_agents_disabled"
        )
        flow = self._flow(
            [AI_CATALOG_REF, WORKSPACE_REF], user, subagents=[AI_CATALOG_REF]
        )

        await flow._prepare_compile()

        assert flow._catalog_items.ai_catalog_agents == []
        assert flow._catalog_items.ai_catalog_skipped_reason == "custom_agents_disabled"
        assert [ref.source for ref in flow._config.include] == [
            "ai-catalog",
            "workspace",
        ]


@pytest.mark.usefixtures("mock_duo_workflow_service_container")
class TestCatalogItems:
    """``Flow`` loads its catalog items before the graph is built, and every entry saves the ones a session keeps."""

    @staticmethod
    def _flow(user, include=None, catalog_items=None) -> Flow:
        config = FlowConfig(
            flow=FlowConfigMetadata(entry_point="agent"),
            components=[
                {
                    "name": "agent",
                    "type": "AgentComponent",
                    "inputs": ["context:goal"],
                    "prompt_id": "test/prompt",
                    "prompt_version": "v1",
                    "toolset": [],
                }
            ],
            routers=[{"from": "agent", "to": "end"}],
            environment="ambient",
            version="v1",
            include=include,
        )
        flow = Flow(
            workflow_id="44",
            workflow_metadata={},
            workflow_type=GLReportingEventContext.from_workflow_definition("chat"),
            user=user,
            config=config,
            catalog_items=catalog_items,
        )
        # Set by fetch_workflow_and_container_data, which these tests do not run.
        flow._project = None
        flow._namespace = None
        return flow

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("include", "config_id", "latest_checkpoint"),
        [
            (None, None, None),
            ([AI_CATALOG_REF, WORKSPACE_REF], "developer", {"checkpoint": "{}"}),
        ],
        ids=["no include", "a registry flow on a later turn"],
    )
    async def test_prepare_compile_loads_the_catalog_items_the_flow_binds(
        self, user, include, config_id, latest_checkpoint
    ):
        request_items = CatalogItems(workspace_agents=[_WORKSPACE_AGENT])
        flow = self._flow(user, include, request_items)
        # Set by the registry loader only; inline and saved catalog flows have none.
        flow._config._config_id = config_id
        flow._workflow_config["latest_checkpoint"] = latest_checkpoint
        loaded = CatalogItems(ai_catalog_skipped_reason="custom_agents_disabled")

        with patch(
            "duo_workflow_service.agent_platform.v1.flows.base.load_catalog_items",
            autospec=True,
            return_value=loaded,
        ) as load:
            await flow._prepare_compile()

        load.assert_awaited_once_with(
            request_items,
            outbox=flow._outbox,
            http_client=flow._http_client,
            workflow_id="44",
            include=[CatalogItemRef.model_validate(ref) for ref in include or []],
            registry_flow=config_id is not None,
            latest_checkpoint=latest_checkpoint,
        )
        assert flow._catalog_items is loaded

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "status_event", [WorkflowStatusEventEnum.START, WorkflowStatusEventEnum.RESUME]
    )
    @pytest.mark.parametrize(
        "bound",
        [None, {"workspace_agents": [_WORKSPACE_AGENT]}],
        ids=["nothing bound", "bound"],
    )
    async def test_every_entry_saves_the_catalog_items_it_bound(
        self, user, status_event, bound
    ):
        """A branch forked from a checkpoint without the agents keeps them.

        A failed pull binds nothing, so nothing is saved and the next turn pulls again.
        """
        items = CatalogItems()
        if bound is not None:
            items = items.with_workspace_agents(bound["workspace_agents"])
        flow = self._flow(user, catalog_items=items)

        graph_input = await flow.get_graph_input("goal", status_event, None)
        update = (
            graph_input.update or {}
            if isinstance(graph_input, Command)
            else graph_input
        )

        assert ("ai_catalog" in update) is (bound is not None)
        assert update.get("ai_catalog") == bound


def _prompt_config(**declared: Any) -> InMemoryPromptConfig:
    return InMemoryPromptConfig(
        prompt_id="agent_prompt",
        name="agent_prompt",
        unit_primitives=["duo_agent_platform"],
        **declared,
    )


_TEMPLATE_PROMPTS = [_prompt_config(template={"system": "instructions"})]
_OLD_FORMAT_PROMPTS = [
    _prompt_config(prompt_template={"system": "a", "user": "{{ goal }}"})
]


def _flow_with_prompts(prompts: list[InMemoryPromptConfig] | None) -> Flow:
    flow = Flow.__new__(Flow)
    # A chat-partial version from this repository: what may opt into the chat engine.
    flow._config = Mock(
        spec=FlowConfig,
        prompts=prompts,
        environment="chat-partial",
        config_id="developer",
        components_with_repository_prompt=[],
    )

    return flow


class TestTheRunGetsAnInbox:
    """A run on the `template` format gets an inbox.

    No other run gets one.
    """

    @staticmethod
    async def _invocation(prompts):
        base = GraphInvocation(graph_input={"status": "x"}, graph_config={})
        with patch.object(
            AbstractWorkflow, "_resolve_graph_invocation", AsyncMock(return_value=base)
        ):
            return await _flow_with_prompts(prompts)._resolve_graph_invocation(
                compiled_graph=Mock(),
                graph_config={},
                goal="fix the pipeline",
                status_event="START",
                checkpoint_tuple=None,
            )

    @pytest.mark.asyncio
    async def test_a_run_on_the_template_format_gets_an_inbox(self):
        invocation = await self._invocation(_TEMPLATE_PROMPTS)

        assert isinstance(invocation.context, RunInbox)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("prompts", [_OLD_FORMAT_PROMPTS, [], None])
    async def test_a_run_on_the_old_format_gets_no_inbox(self, prompts):
        # A node that asks whether its run has an inbox gets "no", so it takes its input as it did before.
        invocation = await self._invocation(prompts)

        assert invocation.context is None

    @pytest.mark.asyncio
    async def test_a_run_on_the_old_format_never_lists_the_mailbox(self):
        # GitLab declares the mailbox for the session, and the flow has no inbox to take a row.
        capabilities = client_capabilities.set({MAILBOX_CAPABILITY})
        version = gitlab_version.set("19.7.0")
        try:
            with patch(
                "duo_workflow_service.agent_platform.v1.flows.base.queued_mailbox_messages"
            ) as list_call:
                invocation = await self._invocation(_OLD_FORMAT_PROMPTS)
        finally:
            client_capabilities.reset(capabilities)
            gitlab_version.reset(version)

        assert invocation.context is None
        list_call.assert_not_called()

    @pytest.mark.asyncio
    async def test_a_run_takes_the_mailbox_rows_or_the_requests_message_and_never_both(
        self,
    ):
        flow = _flow_with_prompts(_TEMPLATE_PROMPTS)
        message = inbound_message(
            id="turn-1", content=[{"type": "text", "text": "hello"}], sender=User()
        )
        assert not isinstance(message, InvalidInput)
        rows = MailboxRows(messages=[message], report_consumed=Mock())

        with pytest.raises(ValueError, match="can't take a message from the request"):
            flow._with_inbox(
                GraphInvocation(graph_input={}, graph_config={}), [message], rows=rows
            )

        rows.report_consumed.assert_not_called()
