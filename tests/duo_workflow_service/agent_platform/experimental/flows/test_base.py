# pylint: disable=too-many-lines
from contextlib import contextmanager
from unittest.mock import AsyncMock, MagicMock, Mock, patch
from uuid import uuid4

import pytest
from google.protobuf import struct_pb2
from langgraph.checkpoint.base import CheckpointTuple
from langgraph.errors import GraphRecursionError
from langgraph.graph import StateGraph
from langgraph.types import Command
from pydantic import Field

from contract import contract_pb2
from duo_workflow_service.agent_platform.constants import RECURSION_LIMIT
from duo_workflow_service.agent_platform.experimental.components.base import (
    BaseComponent,
    EndComponent,
)
from duo_workflow_service.agent_platform.experimental.components.for_each import (
    ForEachComponent,
)
from duo_workflow_service.agent_platform.experimental.flows.base import (
    Flow,
    UserDecision,
)
from duo_workflow_service.agent_platform.experimental.flows.flow_config import (
    FlowConfig,
    FlowConfigInput,
    FlowConfigMetadata,
)
from duo_workflow_service.agent_platform.experimental.routers.router import Router
from duo_workflow_service.agent_platform.experimental.state.base import FlowEventType
from duo_workflow_service.agent_platform.utils.exceptions import (
    NotifiableAgentException,
)
from duo_workflow_service.checkpointer.gitlab_workflow import WorkflowStatusEventEnum
from duo_workflow_service.checkpointer.notifier import UserInterface
from duo_workflow_service.components.tools_registry import (
    _AGENT_PRIVILEGES,
    ToolSelector,
    ToolsRegistry,
)
from duo_workflow_service.entities.state import (
    MessageTypeEnum,
    ToolStatus,
    WorkflowStatusEnum,
)
from duo_workflow_service.errors.typing import RequiredToolBlockedByAdministratorError
from duo_workflow_service.flow_request import RegistryFlowRequest
from duo_workflow_service.tools import Toolset
from duo_workflow_service.workflows import abstract_workflow
from duo_workflow_service.workflows.abstract_workflow import TraceableException
from duo_workflow_service.workflows.registry import (
    _convert_struct_to_flow_config,
    _load_flow_from_inline_config,
    resolve_flow,
)
from duo_workflow_service.workflows.type_definitions import AdditionalContext
from lib.events import GLReportingEventContext
from lib.feature_flags.context import FeatureFlag, current_feature_flag_context
from lib.internal_events.client import InternalEventsClient
from lib.internal_events.event_enum import EventEnum

_NO_MEMORY: dict[str, list[str]] = {"user_memory": [], "project_memory": []}


@pytest.mark.usefixtures("mock_duo_workflow_service_container")
class TestFlow:  # pylint: disable=too-many-public-methods
    """Test Flow class functionality."""

    def mock_component(self, name: str):
        mock_component = MagicMock(spec=BaseComponent)
        mock_component.__entry_hook__.return_value = f"{name}_entry_node"
        return mock_component

    @contextmanager
    def mock_components(self, names: list[str]):
        mock_components = [self.mock_component(name) for name in names]

        with patch(
            "duo_workflow_service.agent_platform.experimental.flows.base.load_component_class"
        ) as mock_load_class:
            mock_load_class.side_effect = [
                MagicMock(return_value=mock_comp) for mock_comp in mock_components
            ]
            yield mock_components

    @pytest.fixture(name="flow_type")
    def flow_type_fixture(self) -> GLReportingEventContext:
        return GLReportingEventContext.from_workflow_definition("chat")

    @pytest.fixture(name="mock_state_graph")
    def mock_state_graph_fixture(
        self,
        mock_fetch_workflow_and_container_data,  # pylint: disable=unused-argument  # fixture-on-fixture ordering dep
    ):
        # Create mock StateGraph and compiled graph
        mock_state_graph = Mock(spec=StateGraph)
        mock_compiled_graph = Mock()

        # Mock the compiled graph's astream method
        async def mock_astream(*_args, **_kwargs):
            yield ("values", {"status": "running"})
            yield ("updates", [{"step": "agent_processing"}])

        # mock_compiled_graph.astream = AsyncMock(side_effect=mock_astream)
        mock_compiled_graph.astream = Mock(return_value=mock_astream())
        mock_state_graph.compile.return_value = mock_compiled_graph
        ui_notifier = MagicMock(spec=UserInterface)
        ui_notifier.ui_chat_log = []

        with (
            patch(
                "duo_workflow_service.workflows.abstract_workflow.empty_workflow_config",
                return_value={
                    "agent_privileges_names": [],
                    "pre_approved_agent_privileges_names": [],
                    "allow_agent_to_request_user": False,
                    "mcp_enabled": False,
                    "first_checkpoint": None,
                    "workflow_status": "",
                    "gitlab_host": "",
                },
            ),
            patch(
                "duo_workflow_service.workflows.abstract_workflow.UserInterface",
                return_value=ui_notifier,
            ),
            patch(
                "duo_workflow_service.gitlab.gitlab_api.GitLabUrlParser"
            ) as mock_parser,
            patch(
                "duo_workflow_service.agent_platform.experimental.flows.base.StateGraph",
                return_value=mock_state_graph,
            ),
        ):
            mock_parser.extract_host_from_url.return_value = "gitlab.com"

            yield mock_state_graph

    @pytest.fixture(name="mock_checkpointer")
    def mock_checkpointer_fixture(self):
        mock_checkpointer = Mock()
        mock_checkpointer.initial_status_event = WorkflowStatusEventEnum.START
        mock_checkpointer.aget_tuple = AsyncMock(return_value=None)
        mock_checkpointer.admit = AsyncMock()
        mock_gitlab_workflow = AsyncMock()
        mock_gitlab_workflow.__aenter__ = AsyncMock(return_value=mock_checkpointer)
        mock_gitlab_workflow.__aexit__ = AsyncMock(return_value=None)
        with patch(
            "duo_workflow_service.workflows.abstract_workflow.GitLabWorkflow",
            return_value=mock_gitlab_workflow,
        ):
            yield mock_checkpointer

    @pytest.fixture(name="mock_tools_registry")
    def mock_tools_registry_fixture(self):
        with patch(
            "duo_workflow_service.workflows.abstract_workflow.ToolsRegistry"
        ) as mock_tools_registry_class:
            mock_tools_registry = Mock()
            mock_tools_registry.toolset.return_value = Toolset(
                pre_approved=set(), all_tools={}
            )
            mock_tools_registry.mcp_tool_names.return_value = []
            mock_tools_registry.pre_approvals_allowed_by_policy.side_effect = set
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
            environment="local",
            version="experimental",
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
            patch("duo_workflow_service.agent_platform.experimental.flows.base.Router"),
        ):
            flow = Flow(
                workflow_id="test-workflow-123",
                workflow_metadata=mock_flow_metadata,
                workflow_type=flow_type,
                user=user,
                config=sample_flow_config,
            )
            yield flow

    def test_prepare_component_params_strips_ask_listed_pre_approvals(
        self, flow_instance, mock_tools_registry
    ):
        mock_tools_registry.ask_listed_tool_names.return_value = {"run_command"}

        params = flow_instance._prepare_component_params(
            {
                "name": "agent",
                "type": "AgentComponent",
                "pre_approved_tools": ["run_command", "notify_me_when"],
            },
            mock_tools_registry,
        )

        assert params["pre_approved_tools"] == ["notify_me_when"]

    def test_prepare_component_params_caps_pre_approvals_by_the_ceiling(
        self, flow_instance, mock_tools_registry
    ):
        mock_tools_registry.ask_listed_tool_names.return_value = set()
        mock_tools_registry.pre_approvals_allowed_by_policy.side_effect = lambda names: (
            {"notify_me_when"} & set(names)
        )

        params = flow_instance._prepare_component_params(
            {
                "name": "agent",
                "type": "AgentComponent",
                "pre_approved_tools": ["run_command", "notify_me_when"],
            },
            mock_tools_registry,
        )

        assert params["pre_approved_tools"] == ["notify_me_when"]

    def test_prepare_component_params_passes_the_flow_environment(
        self, flow_instance, mock_tools_registry
    ):
        params = flow_instance._prepare_component_params(
            {"name": "agent", "type": "AgentComponent"}, mock_tools_registry
        )

        assert params["environment"] == "local"

    def test_support_namespace_level_workflow(self, flow_instance):
        assert flow_instance._support_namespace_level_workflow() is True

    def test_get_workflow_state_without_a_project(self, flow_instance):
        flow_instance._project = None

        context = flow_instance.get_workflow_state("goal")["context"]

        assert context["project_id"] is None
        assert context["project_http_url_to_repo"] is None
        assert context["project_default_branch"] is None

    def test_prepare_component_params_keeps_pre_approvals_without_ask_rules(
        self, flow_instance, mock_tools_registry
    ):
        mock_tools_registry.ask_listed_tool_names.return_value = set()

        params = flow_instance._prepare_component_params(
            {
                "name": "agent",
                "type": "AgentComponent",
                "pre_approved_tools": ["notify_me_when"],
            },
            mock_tools_registry,
        )

        assert params["pre_approved_tools"] == ["notify_me_when"]

    @pytest.mark.parametrize(
        ("enable_web_search", "expected"),
        [(True, ["evil.com"]), (False, None)],
        ids=["web_search_on", "web_search_off"],
    )
    def test_prepare_component_params_passes_the_web_search_denylist(
        self, flow_instance, mock_tools_registry, enable_web_search, expected
    ):
        flow_instance._workflow_config["web_search_denied_domains"] = ["evil.com"]

        params = flow_instance._prepare_component_params(
            {
                "name": "agent",
                "type": "AgentComponent",
                "enable_web_search": enable_web_search,
            },
            mock_tools_registry,
        )

        assert params.get("web_search_blocked_domains") == expected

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
        flow_instance,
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
            patch("duo_workflow_service.agent_platform.experimental.flows.base.Router"),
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
    @pytest.mark.usefixtures("mock_tools_registry")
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
            patch("duo_workflow_service.agent_platform.experimental.flows.base.Router"),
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
    @pytest.mark.usefixtures("mock_checkpointer", "mock_tools_registry")
    async def test_graph_input_with_additional_context(
        self,
        goal,
        mock_flow_metadata,
        user,
        sample_flow_config,
        mock_state_graph,
        flow_type,
    ):
        """Test get_graph_input returns appropriate input based on status event."""
        with (
            self.mock_components(["AgentComponent", "EndComponent"]),
            patch("duo_workflow_service.agent_platform.experimental.flows.base.Router"),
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
        flow_type,
    ):
        """Test that duplicate component names are detected during compilation."""
        # Create config with duplicate component names
        duplicate_config = FlowConfig(
            flow={"entry_point": "agent"},
            components=[
                {"name": "agent", "type": "AgentComponent"},
                {"name": "agent", "type": "AnotherComponent"},  # Duplicate name
            ],
            routers=[{"from": "agent", "to": "end"}],
            environment="local",
            version="experimental",
        )

        with (
            self.mock_components(["AgentComponent", "AnotherComponent"]),
            patch("duo_workflow_service.agent_platform.experimental.flows.base.Router"),
            patch(
                "duo_workflow_service.agent_platform.experimental.flows.base.log_workflow_failure"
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
                "source": "duo_workflow_service.agent_platform.experimental.flows.base",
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
            version="experimental",
            environment="remote",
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

        # Create mock component classes
        mock_agent_class = Mock(return_value=mock_agent_component)
        mock_human_input_class = Mock(return_value=mock_human_input_component)

        # Create mock router instances
        mock_simple_router = Mock(spec=Router)
        mock_conditional_router = Mock(spec=Router)

        # Setup tools registry mocks
        mock_tools_registry.toolset.return_value = ["read_file", "edit_file"]

        with (
            patch(
                "duo_workflow_service.agent_platform.experimental.flows.base.load_component_class"
            ) as mock_load_class,
            patch(
                "duo_workflow_service.agent_platform.experimental.flows.base.StateGraph",
                return_value=mock_state_graph,
            ),
            patch(
                "duo_workflow_service.agent_platform.experimental.flows.base.Router"
            ) as mock_router_class,
            patch(
                "duo_workflow_service.agent_platform.experimental.flows.base.EndComponent",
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
            patch("duo_workflow_service.agent_platform.experimental.flows.base.Router"),
            patch(
                "duo_workflow_service.agent_platform.experimental.flows.base.log_workflow_failure"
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
                "source": "duo_workflow_service.agent_platform.experimental.flows.base",
            }

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "toolset,tool_name,want_toolset",
        [
            (None, "read_file", ["read_file"]),
            (["create_file_with_contents"], "read_file", ["create_file_with_contents"]),
            (["create_file_with_contents"], None, ["create_file_with_contents"]),
            (None, None, None),
        ],
        ids=[
            "tool_name_without_toolset",
            "tool_name_with_toolset",
            "toolset_without_tool_name",
            "no_toolset_or_tool_name",
        ],
    )
    @pytest.mark.usefixtures("mock_checkpointer", "mock_state_graph")
    async def test_flow_config_tool_name(
        self,
        toolset,
        tool_name,
        want_toolset,
        mock_flow_metadata,
        user,
        mock_tools_registry,
        flow_type: GLReportingEventContext,
    ):
        """Test that tool_names can be used without explicit toolsets."""

        # Build component config based on parameters
        component_config = {
            "name": "tool_call",
            "type": "DeterministicStepComponent",
            "inputs": ["context:goal"],
        }

        if toolset is not None:
            component_config["toolset"] = toolset
        if tool_name is not None:
            component_config["tool_name"] = tool_name

        config = FlowConfig(
            flow={"entry_point": "tool_call"},  # type: ignore[arg-type]
            components=[component_config],
            routers=[{"from": "tool_call", "to": "end"}],
            environment="local",
            version="experimental",
        )

        with (
            self.mock_components(["DeterministicStepComponent"]),
            patch("duo_workflow_service.agent_platform.experimental.flows.base.Router"),
        ):
            flow = Flow(
                workflow_id="test-workflow-123",
                workflow_metadata=mock_flow_metadata,
                workflow_type=flow_type,
                user=user,
                config=config,
            )

            await flow.run("test goal")

            # Verify tools_registry.toolset was called with the expected arguments
            if want_toolset is not None:
                if toolset is not None:
                    # When toolset is specified in config, _parse_toolset is used which passes tool_options
                    mock_tools_registry.toolset.assert_called_once_with(
                        want_toolset, tool_options={}
                    )
                else:
                    # When only tool_name is specified, toolset is called directly without tool_options
                    mock_tools_registry.toolset.assert_called_once_with(want_toolset)
            else:
                # When neither toolset nor tool_name is specified, toolset shouldn't be called
                mock_tools_registry.toolset.assert_not_called()

    @pytest.mark.parametrize(
        "declared",
        [
            {},
            {"tools": [{"server": "gitlab", "name": ["read_file"]}]},
            {"toolset": ["read_file"]},
        ],
        ids=["tool_name_only", "tools_selectors", "toolset"],
    )
    def test_a_step_whose_tool_an_administrator_blocked_stops_the_build(
        self, flow_instance, declared
    ):
        flow_instance._internal_event_client = Mock(spec=InternalEventsClient)
        registry = ToolsRegistry(
            enabled_tools=list(_AGENT_PRIVILEGES),
            preapproved_tools=[],
            tool_metadata={},
            denied_tools=["read_file"],
        )

        with pytest.raises(RequiredToolBlockedByAdministratorError) as exc_info:
            flow_instance._prepare_component_params(
                {
                    "name": "step",
                    "type": "DeterministicStepComponent",
                    "tool_name": "read_file",
                    **declared,
                },
                registry,
            )

        assert exc_info.value.tool_names == ["read_file"]
        flow_instance._internal_event_client.track_event.assert_called_once()
        tracked = flow_instance._internal_event_client.track_event.call_args.kwargs
        assert tracked["event_name"] == EventEnum.WORKFLOW_TOOL_BLOCKED.value
        assert tracked["additional_properties"].value == "test-workflow-123"

    @pytest.mark.parametrize("denied_tools", [[], ["read_file"]])
    def test_a_step_without_the_privilege_for_its_tool_is_not_reported_as_blocked(
        self, flow_instance, denied_tools
    ):
        """A deny rule on a tool the session never had is not what stops the step."""
        flow_instance._internal_event_client = Mock(spec=InternalEventsClient)
        registry = ToolsRegistry(
            enabled_tools=[],
            preapproved_tools=[],
            tool_metadata={},
            denied_tools=denied_tools,
        )

        params = flow_instance._prepare_component_params(
            {
                "name": "step",
                "type": "DeterministicStepComponent",
                "tool_name": "read_file",
            },
            registry,
        )

        assert not params["toolset"]
        flow_instance._internal_event_client.track_event.assert_not_called()

    @pytest.mark.parametrize(
        "environment", ["chat", "chat-partial", "ide", "ambient", "local"]
    )
    def test_tools_key_adds_no_automatic_mcp_tools(
        self, flow_instance, mock_tools_registry, environment
    ):
        flow_instance._config = flow_instance._config.model_copy(
            update={"environment": environment}
        )
        mock_tools_registry.mcp_tool_names.return_value = ["gitlab_get_issue"]
        mock_tools_registry.select_tools.return_value = [
            "read_file",
            "gitlab_get_merge_request",
        ]

        params = flow_instance._prepare_component_params(
            {
                "name": "agent",
                "type": "AgentComponent",
                "tools": [
                    {"server": "gitlab", "name": ["read_file"]},
                    {"server": "orbit", "name": ["list_commands"]},
                ],
            },
            mock_tools_registry,
        )

        mock_tools_registry.mcp_tool_names.assert_not_called()
        mock_tools_registry.select_tools.assert_called_once_with(
            [
                ToolSelector("gitlab", ["read_file"]),
                ToolSelector("orbit", ["list_commands"]),
            ]
        )
        mock_tools_registry.toolset.assert_called_once_with(
            ["read_file", "gitlab_get_merge_request"]
        )
        assert params["toolset"] is mock_tools_registry.toolset.return_value
        assert "tools" not in params

    def test_empty_tools_list_means_no_tools_in_a_chat_flow(
        self, flow_instance, mock_tools_registry
    ):
        flow_instance._config = flow_instance._config.model_copy(
            update={"environment": "chat"}
        )
        mock_tools_registry.mcp_tool_names.return_value = ["gitlab_get_issue"]
        mock_tools_registry.select_tools.return_value = []

        flow_instance._prepare_component_params(
            {"name": "agent", "type": "AgentComponent", "tools": []},
            mock_tools_registry,
        )

        mock_tools_registry.toolset.assert_called_once_with([])

    @pytest.mark.parametrize(
        "environment, expected_names",
        [
            ("chat", ["read_file", "mcp_search"]),
            ("chat-partial", ["read_file", "mcp_search"]),
            ("ide", ["read_file", "mcp_search"]),
            ("ambient", ["read_file"]),
        ],
    )
    def test_toolset_key_keeps_its_automatic_mcp_tools(
        self, flow_instance, mock_tools_registry, environment, expected_names
    ):
        flow_instance._config = flow_instance._config.model_copy(
            update={"environment": environment}
        )
        mock_tools_registry.mcp_tool_names.return_value = ["mcp_search"]

        flow_instance._prepare_component_params(
            {"name": "agent", "type": "AgentComponent", "toolset": ["read_file"]},
            mock_tools_registry,
        )

        mock_tools_registry.toolset.assert_called_once_with(
            expected_names, tool_options={}
        )
        mock_tools_registry.select_tools.assert_not_called()

    @pytest.mark.asyncio
    @pytest.mark.usefixtures("mock_checkpointer", "mock_state_graph")
    async def test_parse_toolset_injects_mcp_tools_for_chat_environment(
        self,
        mock_flow_metadata,
        user,
        mock_tools_registry,
        flow_type: GLReportingEventContext,
    ):
        """_parse_toolset appends MCP tool names when environment is 'chat'."""
        mcp_tool_name = "mcp_search"
        mock_tools_registry.mcp_tool_names.return_value = [mcp_tool_name]
        mock_tools_registry.toolset.return_value = ["read_file", mcp_tool_name]

        config = FlowConfig(
            flow=FlowConfigMetadata(entry_point="agent"),
            components=[
                {
                    "name": "agent",
                    "type": "AgentComponent",
                    "inputs": ["context:goal"],
                    "toolset": ["read_file"],
                }
            ],
            routers=[{"from": "agent", "to": "end"}],
            environment="chat",
            version="experimental",
        )

        with (
            self.mock_components(["AgentComponent"]),
            patch("duo_workflow_service.agent_platform.experimental.flows.base.Router"),
        ):
            flow = Flow(
                workflow_id="test-workflow-mcp",
                workflow_metadata=mock_flow_metadata,
                workflow_type=flow_type,
                user=user,
                config=config,
            )
            await flow.run("test goal")

        mock_tools_registry.mcp_tool_names.assert_called_once()
        mock_tools_registry.toolset.assert_called_once_with(
            ["read_file", mcp_tool_name], tool_options={}
        )

    @contextmanager
    def _run_patches(self):
        prefix = "duo_workflow_service.workflows.abstract_workflow"
        checkpointer = Mock(initial_status_event=WorkflowStatusEventEnum.START)
        checkpointer.aget_tuple = AsyncMock(return_value=None)
        checkpointer.admit = AsyncMock()
        with (
            patch(
                "duo_workflow_service.agent_platform.experimental.flows.base.load_component_class",
                return_value=MagicMock(return_value=self.mock_component("c")),
            ),
            patch("duo_workflow_service.agent_platform.experimental.flows.base.Router"),
            patch(f"{prefix}.GitLabWorkflow") as gitlab_workflow,
            patch(
                f"{prefix}.UserInterface",
                return_value=MagicMock(spec=UserInterface, ui_chat_log=[]),
            ) as user_interface,
            patch(f"{prefix}.AuditEventCollector") as audit_collector,
        ):
            gitlab_workflow.return_value.__aenter__.return_value = checkpointer
            audit_collector.return_value.start = AsyncMock()
            audit_collector.return_value.close = AsyncMock()
            yield gitlab_workflow, user_interface, audit_collector

    @pytest.mark.asyncio
    @pytest.mark.usefixtures("mock_state_graph", "mock_tools_registry")
    async def test_bl_security_from_the_registry_runs_metadata_only(
        self, mock_flow_metadata, user, flow_type
    ):
        """bl_security resolved as the service resolves it is metadata-only; checkpoints stay complete."""
        resolved = resolve_flow(
            RegistryFlowRequest(
                config_id="bl_security", schema_version="experimental", version="1.0.0"
            )
        )
        with self._run_patches() as (gitlab_workflow, user_interface, audit_collector):
            flow = resolved.factory(
                workflow_id="wf-bl",
                workflow_metadata=mock_flow_metadata,
                workflow_type=flow_type,
                user=user,
                audit_event_enabled=True,
            )
            await flow.run("scan")

        assert flow._registry_flow_id() == "bl_security"
        assert flow._is_metadata_only() is True
        configure = abstract_workflow.ToolsRegistry.configure
        assert configure.call_args.kwargs["registry_flow_id"] == "bl_security"
        assert flow._checkpoint_durability() == "sync"
        for cls in (user_interface, audit_collector):
            assert cls.call_args.kwargs["metadata_only"] is True
        assert "metadata_only" not in gitlab_workflow.call_args.kwargs

    @pytest.mark.asyncio
    @pytest.mark.usefixtures("mock_state_graph", "mock_tools_registry")
    async def test_an_inline_copy_of_bl_security_is_not_metadata_only(
        self, mock_flow_metadata, user, flow_type
    ):
        """An inline config cannot claim a registry id, even when it names itself bl_security."""
        struct = struct_pb2.Struct()
        struct.update(
            {
                "version": "experimental",
                "environment": "ambient",
                "name": "bl_security",
                "config_id": "bl_security",
                "_config_id": "bl_security",
                "flow": {"entry_point": "c"},
                "components": [{"name": "c", "type": "AgentComponent"}],
                "routers": [{"from": "c", "to": "end"}],
            }
        )
        factory = _load_flow_from_inline_config(struct, "experimental").factory
        with self._run_patches() as (_, user_interface, audit_collector):
            flow = factory(
                workflow_id="wf-inline",
                workflow_metadata=mock_flow_metadata,
                workflow_type=flow_type,
                user=user,
                audit_event_enabled=True,
            )
            await flow.run("scan")

        assert flow._registry_flow_id() is None
        assert flow._is_metadata_only() is False
        configure = abstract_workflow.ToolsRegistry.configure
        assert configure.call_args.kwargs["registry_flow_id"] is None
        assert flow._checkpoint_durability() is None
        for cls in (user_interface, audit_collector):
            assert cls.call_args.kwargs["metadata_only"] is False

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

    @pytest.mark.usefixtures("mock_state_graph")
    def test_build_routers_always_passes_tracking_params_for_conditional_routers(
        self,
        mock_flow_metadata,
        user,
        flow_type: GLReportingEventContext,
    ):
        """Test _build_routers always passes instrumentation params for conditional routers."""
        config = FlowConfig(
            version="experimental",
            environment="ambient",
            components=[{"name": "agent", "type": "AgentComponent"}],
            routers=[
                {
                    "from": "agent",
                    "condition": {
                        "input": "status",
                        "routes": {"Execution": "end"},
                    },
                },
            ],
            flow=FlowConfigMetadata(entry_point="agent"),
        )

        components = {
            "agent": self.mock_component("agent"),
            "end": self.mock_component("end"),
        }

        with patch(
            "duo_workflow_service.agent_platform.experimental.flows.base.Router"
        ) as mock_router_class:
            mock_router_class.return_value = Mock(spec=Router)

            flow = Flow(
                workflow_id="test-workflow-123",
                workflow_metadata=mock_flow_metadata,
                workflow_type=flow_type,
                user=user,
                config=config,
            )

            flow._build_routers(components, Mock(spec=StateGraph))

            call_kwargs = mock_router_class.call_args[1]
            assert call_kwargs["flow_id"] == "test-workflow-123"
            assert call_kwargs["flow_type"] == flow_type
            assert "internal_event_client" in call_kwargs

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

        with patch(
            "duo_workflow_service.agent_platform.experimental.flows.base.log_workflow_failure"
        ):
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
    async def test_handle_workflow_failure_does_not_leak_details(self, flow_instance):
        """Internal exception text must not appear in the UI log."""
        notifier = MagicMock()
        notifier.ui_chat_log = []
        flow_instance.checkpoint_notifier = notifier

        graph = AsyncMock()

        with patch(
            "duo_workflow_service.agent_platform.experimental.flows.base.log_workflow_failure"
        ):
            await flow_instance._handle_workflow_failure(
                RuntimeError("secret internal detail"), graph, {}
            )

        state = graph.aupdate_state.call_args[0][1]
        content = state["ui_chat_log"].value[0]["content"]
        assert "secret internal detail" not in content
        assert "error" in content.lower()

    @pytest.mark.asyncio
    async def test_handle_workflow_failure_no_compiled_graph(self, flow_instance):
        """When compiled_graph is None, only log_exception runs."""
        with patch(
            "duo_workflow_service.agent_platform.experimental.flows.base.log_workflow_failure"
        ):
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

        with patch(
            "duo_workflow_service.agent_platform.experimental.flows.base.log_workflow_failure"
        ):
            await flow_instance._handle_workflow_failure(
                RuntimeError("boom"), graph, {}
            )

        flow_instance.log.warning.assert_called_once_with(
            "Failed to persist error ui_chat_log to checkpoint",
            workflow_id="test-workflow-123",
            exc_info=graph.aupdate_state.side_effect,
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
            "duo_workflow_service.agent_platform.experimental.flows.base.log_workflow_failure"
        ) as mock_log_exception:
            await flow_instance._handle_workflow_failure(error, graph, {})

        # internal_detail is included in the structured log extras (server-side only)
        mock_log_exception.assert_called_once()
        log_extra = mock_log_exception.call_args.kwargs["extra"]
        assert log_extra["workflow_id"] == "test-workflow-123"
        assert log_extra["internal_detail"] == secret

        # The safe ui_message is persisted to the UI chat log; internal_detail must not leak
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
            "duo_workflow_service.agent_platform.experimental.flows.base.log_workflow_failure"
        ) as mock_log_exception:
            await flow_instance._handle_workflow_failure(error, graph, {})

        log_extra = mock_log_exception.call_args.kwargs["extra"]
        assert "internal_detail" not in log_extra

        state = graph.aupdate_state.call_args[0][1]
        assert state["ui_chat_log"].value[0]["content"] == "Safe message only"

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
                "duo_workflow_service.agent_platform.experimental.flows.base.log_workflow_failure"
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
        assert str(RECURSION_LIMIT) in wrapped.internal_detail
        assert (
            wrapped.ui_message
            == "The workflow reached its maximum step limit and could not complete. "
            "Please try again with a more focused goal, or break the task into smaller steps."
        )

    class _SupervisorLike(EndComponent):
        """A component that consumed subagents while it was being built."""

        subagent_components: dict = Field(default_factory=dict)

    @pytest.fixture(name="dap_for_each_flag")
    def dap_for_each_flag_fixture(self):
        """Enable ``dap_for_each`` for one test, then restore the previous context.

        Additive, so a context an outer fixture already populated survives.
        """
        token = current_feature_flag_context.set(
            current_feature_flag_context.get() | {FeatureFlag.DAP_FOR_EACH.value}
        )
        yield
        current_feature_flag_context.reset(token)

    @pytest.fixture(name="fannable")
    def fannable_fixture(self, user, flow_type):
        return EndComponent(
            name="review_one", flow_id="flow-1", flow_type=flow_type, user=user
        )

    @staticmethod
    def instantiate(flow_instance, component, comp_params):
        """Build one component through ``Flow`` and return the dict it landed in."""
        components: dict[str, BaseComponent] = {}
        comp_class = MagicMock(return_value=component)
        with patch(
            "duo_workflow_service.agent_platform.experimental.flows.base.load_component_class",
            return_value=comp_class,
        ):
            flow_instance._instantiate_component(
                {"name": "review_one", "type": "SomeComponent"},
                {"name": "review_one", **comp_params},
                components,
            )
        return components, comp_class

    FOR_EACH = {"items": "context:discover.files", "as": "context:item"}

    @pytest.mark.usefixtures("dap_for_each_flag")
    def test_for_each_is_not_passed_to_the_component_it_wraps(
        self, flow_instance, fannable
    ):
        _, comp_class = self.instantiate(
            flow_instance, fannable, {"for_each": self.FOR_EACH}
        )

        assert "for_each" not in comp_class.call_args.kwargs

    @pytest.mark.usefixtures("dap_for_each_flag")
    def test_a_component_declaring_for_each_is_replaced_by_the_wrapper(
        self, flow_instance, fannable
    ):
        components, _ = self.instantiate(
            flow_instance, fannable, {"for_each": self.FOR_EACH}
        )

        wrapper = components["review_one"]
        assert isinstance(wrapper, ForEachComponent)
        assert wrapper.component is fannable
        assert wrapper.for_each.items == "context:discover.files"

    def test_for_each_is_ignored_while_the_feature_flag_is_off(
        self, flow_instance, fannable
    ):
        with patch.object(flow_instance, "log") as log:
            components, _ = self.instantiate(
                flow_instance, fannable, {"for_each": self.FOR_EACH}
            )

        assert components["review_one"] is fannable
        assert log.warning.call_args.kwargs == {
            "component": "review_one",
            "feature_flag": "dap_for_each",
        }

    def test_a_flow_requiring_for_each_fans_out_while_the_feature_flag_is_off(
        self, flow_instance, fannable
    ):
        flow_instance._config = flow_instance._config.model_copy(
            update={"requires_for_each": True}
        )
        flow_instance._config._config_id = "bl_security"

        components, _ = self.instantiate(
            flow_instance, fannable, {"for_each": self.FOR_EACH}
        )

        assert isinstance(components["review_one"], ForEachComponent)
        assert components["review_one"].component is fannable

    def test_an_inline_flow_requiring_for_each_still_obeys_the_feature_flag(
        self, flow_instance, fannable
    ):
        """Only a registry config can opt out of the flag, so a client cannot."""
        struct = struct_pb2.Struct()
        struct.update(
            {
                "version": "experimental",
                "environment": "ambient",
                "requires_for_each": True,
                "flow": {"entry_point": "review_one"},
                "components": [{"name": "review_one", "type": "AgentComponent"}],
                "routers": [{"from": "review_one", "to": "end"}],
            }
        )
        flow_instance._config = _convert_struct_to_flow_config(
            struct=struct,
            flow_config_schema_version="experimental",
        )

        components, _ = self.instantiate(
            flow_instance, fannable, {"for_each": self.FOR_EACH}
        )

        assert flow_instance._config.requires_for_each is True
        assert components["review_one"] is fannable

    @pytest.mark.usefixtures("dap_for_each_flag")
    def test_a_component_without_for_each_is_left_alone(self, flow_instance, fannable):
        components, _ = self.instantiate(flow_instance, fannable, {})

        assert components["review_one"] is fannable

    @pytest.mark.usefixtures("dap_for_each_flag")
    def test_wrapping_still_lets_flow_claim_the_subagents_the_component_consumed(
        self, flow_instance, user, flow_type
    ):
        """The wrapper hides ``subagent_components``, so it is read first."""
        supervisor = self._SupervisorLike(
            name="review_one",
            flow_id="flow-1",
            flow_type=flow_type,
            user=user,
            subagent_components={"developer": MagicMock(spec=BaseComponent)},
        )
        components: dict[str, BaseComponent] = {
            "developer": MagicMock(spec=BaseComponent)
        }
        comp_class = MagicMock(return_value=supervisor)
        with patch(
            "duo_workflow_service.agent_platform.experimental.flows.base.load_component_class",
            return_value=comp_class,
        ):
            flow_instance._instantiate_component(
                {"name": "review_one", "type": "SomeComponent"},
                {"name": "review_one", "for_each": self.FOR_EACH},
                components,
            )

        assert "developer" not in components
        assert isinstance(components["review_one"], ForEachComponent)
