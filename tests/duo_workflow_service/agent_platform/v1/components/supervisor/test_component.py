"""Test suite for v1 SupervisorAgentComponent."""

import inspect
from unittest.mock import Mock

import pytest
from langchain_core.messages import AIMessage
from langgraph.graph import END, StateGraph
from pydantic import ValidationError

from duo_workflow_service.agent_platform.constants import DEFAULT_ASSUMED_DELEGATIONS
from duo_workflow_service.agent_platform.core.inbox import Address, Claimant
from duo_workflow_service.agent_platform.experimental.components.agent.component import (
    AgentComponent as ExperimentalAgentComponent,
)
from duo_workflow_service.agent_platform.v1.components.agent.component import (
    AgentComponentBase,
    MaxCyclesConfig,
    RoutingError,
)
from duo_workflow_service.agent_platform.v1.components.agent.nodes._recovery import (
    InterruptedCallSettler,
)
from duo_workflow_service.agent_platform.v1.state import FlowState, FlowStateKeys
from duo_workflow_service.agent_platform.v1.state.base import RuntimeIOKey
from duo_workflow_service.entities.state import WorkflowStatusEnum
from duo_workflow_service.tracking.subagent_delegation import (
    DelegationRejectionReason,
    SubagentDelegationTracker,
)

from .conftest import MockSubagentComponent, RoutingMockSubagentComponent, _compile


class TestSupervisorAgentComponentInit:
    """Tests for SupervisorAgentComponent initialization."""

    @pytest.mark.parametrize(
        (
            "subagents_override",
            "max_delegations_override",
            "subagent_components_key",
            "match",
        ),
        [
            ([], 5, "empty", "at least one managed agent"),
            (None, 0, None, "max_delegations must be at least 1"),
            (None, -1, None, "max_delegations must be at least 1"),
            (None, 5, "empty", "not found in subagent_components"),
            (None, 5, "missing_tester", "Managed agent 'tester' not found"),
            (None, 5, "wrong_type", "does not have a bind_to_supervisor method"),
            (
                [{"name": "developer"}, "tester"],
                5,
                None,
                "must be a dict with a 'name' key",
            ),
            (
                [{"role": "developer"}],
                5,
                None,
                "must be a dict with a 'name' key",
            ),
            (
                [{"name": "developer"}, {"name": "developer"}],
                5,
                None,
                "Duplicate subagent name 'developer'",
            ),
        ],
        ids=[
            "empty_subagents",
            "zero_max_delegations",
            "negative_max_delegations",
            "empty_subagent_components",
            "missing_subagent",
            "wrong_type_subagent",
            "entry_is_plain_string",
            "entry_dict_missing_name_key",
            "duplicate_subagent_name",
        ],
    )
    def test_invalid_params_raise(
        self,
        make_supervisor,
        mock_sub_agents,
        developer_name,
        tester_name,
        subagent_names,
        subagents_override,
        max_delegations_override,
        subagent_components_key,
        match,
    ):
        """Test that invalid construction parameters raise ValueError."""

        # Create a non-bindable component (no bind_to_supervisor method)
        class NonBindableComponent:
            def __init__(self, name: str):
                self.name = name

        subagent_components_by_key = {
            None: mock_sub_agents,
            "empty": {},
            "missing_tester": {
                developer_name: MockSubagentComponent(name=developer_name)
            },
            "wrong_type": {
                developer_name: NonBindableComponent(name=developer_name),
                tester_name: MockSubagentComponent(name=tester_name),
            },
        }
        with pytest.raises(ValueError, match=match):
            make_supervisor(
                subagents=subagents_override
                if subagents_override is not None
                else subagent_names,
                max_delegations=max_delegations_override,
                subagent_components=subagent_components_by_key[subagent_components_key],
            )

    def test_none_subagents_raises(self, make_supervisor):
        """Test that passing subagents=None raises ValueError."""
        with pytest.raises(ValueError, match="at least one managed agent"):
            make_supervisor(subagents=None)

    def test_none_max_delegations_is_valid(self, make_supervisor):
        """Test that omitting max_delegations (None) is valid and imposes no delegation limit."""
        supervisor = make_supervisor(max_delegations=None)
        assert supervisor.max_delegations is None

    def test_ignores_delegation_batch_size_from_shared_config(self, make_supervisor):
        """Unknown ``delegation_batch_size`` config key is ignored, not rejected.

        The flow config is shared with ``SupervisorAgentComponentV2``, which
        declares ``delegation_batch_size``. When the ``dap_parallel_subagents``
        flag is off the factory builds this sequential component instead, which
        has no such field. ``BaseComponent`` must ignore the unknown key (pydantic
        ``extra="ignore"``) rather than reject it, otherwise every flag-off run
        would fail at flow validation.
        """
        supervisor = make_supervisor(delegation_batch_size=10)
        assert not hasattr(supervisor, "delegation_batch_size")


class TestSupervisorClaimant:
    """The supervisor is the flow's top-level component, so its agent takes what names nobody."""

    def test_the_supervisor_claims_as_a_top_level_component(
        self,
        all_node_mocks,
        mock_router,
        base_flow_state,
        supervisor_name,
        make_supervisor,
    ):
        _compile(make_supervisor(), mock_router)

        assert all_node_mocks["agent"].claimant(base_flow_state) == Claimant(
            recipient=Address.of(supervisor_name), accepts_unaddressed=True
        )


class TestSupervisorExecutionFlow:
    """Tests for SupervisorAgentComponent execution via a real compiled graph."""

    @pytest.mark.parametrize(
        ("response_schema_id", "response_schema_version", "final_tool_calls"),
        [
            (None, None, []),
            (
                "general/structured_response",
                "1.0.0",
                [
                    {
                        "id": "schema_call_789",
                        "name": "custom_response_tool",
                        "args": {"summary": "All done", "score": 10},
                    }
                ],
            ),
        ],
    )
    def test_agent_routes_directly_to_final_response(
        self,
        all_node_mocks,
        mock_router,
        base_flow_state,
        supervisor_name,
        mock_toolset,
        make_supervisor,
        response_schema_id,
        response_schema_version,
        final_tool_calls,
    ):
        """When the agent emits a text-only response (no tool calls), execution exits via the router."""
        nodes = all_node_mocks

        # Fix mock_toolset to not report collision with schema tool
        mock_toolset.__contains__.side_effect = lambda name: (
            name != "custom_response_tool"
        )

        # Create supervisor with schema params
        supervisor = make_supervisor(
            response_schema_id=response_schema_id,
            response_schema_version=response_schema_version,
        )

        nodes["agent"].run.return_value = {
            **base_flow_state,
            FlowStateKeys.CONVERSATION_HISTORY: {
                supervisor_name: [
                    AIMessage(content="All done.", tool_calls=final_tool_calls)
                ]
            },
        }
        nodes["final_response"].run.return_value = {**base_flow_state}
        mock_router.route.return_value = END

        compiled = _compile(supervisor, mock_router)
        compiled.invoke(base_flow_state)

        nodes["agent"].run.assert_called_once()
        nodes["final_response"].run.assert_called_once()
        nodes["tools"].run.assert_not_called()
        nodes["delegation"].run.assert_not_called()
        mock_router.route.assert_called_once()

    @pytest.mark.parametrize(
        ("response_schema_id", "response_schema_version", "final_tool_calls"),
        [
            (None, None, []),
            (
                "general/structured_response",
                "1.0.0",
                [
                    {
                        "id": "schema_call_789",
                        "name": "custom_response_tool",
                        "args": {"summary": "All done", "score": 10},
                    }
                ],
            ),
        ],
    )
    def test_agent_routes_to_tools_then_final_response(
        self,
        all_node_mocks,
        mock_router,
        base_flow_state,
        supervisor_name,
        regular_tool_call,
        mock_toolset,
        make_supervisor,
        response_schema_id,
        response_schema_version,
        final_tool_calls,
    ):
        """Agent → tools → agent → final_response → exit."""
        nodes = all_node_mocks

        # Fix mock_toolset to not report collision with schema tool
        mock_toolset.__contains__ = Mock(
            side_effect=lambda name: name != "custom_response_tool"
        )

        # Create supervisor with schema params
        supervisor = make_supervisor(
            response_schema_id=response_schema_id,
            response_schema_version=response_schema_version,
        )

        nodes["agent"].run.side_effect = [
            {
                **base_flow_state,
                FlowStateKeys.CONVERSATION_HISTORY: {
                    supervisor_name: [
                        AIMessage(content="", tool_calls=[regular_tool_call])
                    ]
                },
            },
            {
                **base_flow_state,
                FlowStateKeys.CONVERSATION_HISTORY: {
                    supervisor_name: [
                        AIMessage(content="All done.", tool_calls=final_tool_calls)
                    ]
                },
            },
        ]
        nodes["tools"].run.return_value = {**base_flow_state}
        nodes["final_response"].run.return_value = {**base_flow_state}
        mock_router.route.return_value = END

        compiled = _compile(supervisor, mock_router)
        compiled.invoke(base_flow_state)

        assert nodes["agent"].run.call_count == 2
        nodes["tools"].run.assert_called_once()
        nodes["final_response"].run.assert_called_once()
        nodes["delegation"].run.assert_not_called()
        mock_router.route.assert_called_once()

    @pytest.mark.parametrize(
        ("response_schema_id", "response_schema_version", "final_tool_calls"),
        [
            (None, None, []),
            (
                "general/structured_response",
                "1.0.0",
                [
                    {
                        "id": "schema_call_789",
                        "name": "custom_response_tool",
                        "args": {"summary": "All done", "score": 10},
                    }
                ],
            ),
        ],
    )
    def test_agent_routes_to_delegation_then_back_to_agent_then_final_response(
        self,
        all_node_mocks,
        mock_router,
        base_flow_state,
        supervisor_name,
        delegate_tool_call,
        mock_toolset,
        make_supervisor,
        response_schema_id,
        response_schema_version,
        final_tool_calls,
    ):
        """Agent → delegation → (no active subagent) → agent → final_response → exit.

        The delegation node returns state with active_subagent_name=None, so _delegation_router falls back to the
        supervisor agent node rather than routing into a subagent subgraph.
        """
        nodes = all_node_mocks

        # Fix mock_toolset to not report collision with schema tool
        mock_toolset.__contains__ = Mock(
            side_effect=lambda name: name != "custom_response_tool"
        )

        # Create supervisor with schema params
        supervisor = make_supervisor(
            response_schema_id=response_schema_id,
            response_schema_version=response_schema_version,
        )

        nodes["agent"].run.side_effect = [
            {
                **base_flow_state,
                FlowStateKeys.CONVERSATION_HISTORY: {
                    supervisor_name: [
                        AIMessage(content="", tool_calls=[delegate_tool_call])
                    ]
                },
            },
            {
                **base_flow_state,
                FlowStateKeys.CONVERSATION_HISTORY: {
                    supervisor_name: [
                        AIMessage(content="All done.", tool_calls=final_tool_calls)
                    ]
                },
            },
        ]
        # Delegation node returns no active subagent → _delegation_router falls back to supervisor#agent
        nodes["delegation"].run.return_value = {
            **base_flow_state,
            "context": {
                supervisor_name: {
                    "active_subagent_name": None,
                    "active_subsession": None,
                }
            },
        }
        nodes["final_response"].run.return_value = {**base_flow_state}
        mock_router.route.return_value = END

        compiled = _compile(supervisor, mock_router)
        compiled.invoke(base_flow_state)

        assert nodes["agent"].run.call_count == 2
        nodes["delegation"].run.assert_called_once()
        nodes["final_response"].run.assert_called_once()
        nodes["tools"].run.assert_not_called()
        nodes["subagent_return"].run.assert_not_called()
        mock_router.route.assert_called_once()

    def test_subagents_are_bound_and_attached(
        self,
        all_node_mocks,
        mock_router,
        mock_sub_agents,
        base_flow_state,
        supervisor_name,
        developer_name,
        tester_name,
        make_supervisor,
    ):
        """Attach() calls bind_to_supervisor then attach on every subagent component."""
        nodes = all_node_mocks

        supervisor = make_supervisor()

        nodes["agent"].run.return_value = {
            **base_flow_state,
            FlowStateKeys.CONVERSATION_HISTORY: {
                supervisor_name: [AIMessage(content="All done.", tool_calls=[])]
            },
        }
        nodes["final_response"].run.return_value = {**base_flow_state}
        mock_router.route.return_value = END

        _compile(supervisor, mock_router)

        mock_sub_agents[developer_name].bind_to_supervisor.assert_called_once()
        mock_sub_agents[tester_name].bind_to_supervisor.assert_called_once()
        mock_sub_agents[developer_name].attach.assert_called_once()
        mock_sub_agents[tester_name].attach.assert_called_once()

    def test_bind_to_supervisor_passes_subsession_scoped_tool_approval_decision_key(
        self,
        all_node_mocks,
        mock_router,
        mock_sub_agents,
        base_flow_state,
        supervisor_name,
        developer_name,
        make_supervisor,
    ):
        """Attach() passes a subsession-scoped tool_approval_decision_key to each subagent.

        The key must resolve to a path that includes the supervisor name, subagent name, and subsession ID — not just
        the component name — to prevent race conditions when the same subagent runs in multiple subsessions.
        """
        nodes = all_node_mocks

        supervisor = make_supervisor()

        nodes["agent"].run.return_value = {
            **base_flow_state,
            FlowStateKeys.CONVERSATION_HISTORY: {
                supervisor_name: [AIMessage(content="All done.", tool_calls=[])]
            },
        }
        nodes["final_response"].run.return_value = {**base_flow_state}
        mock_router.route.return_value = END

        _compile(supervisor, mock_router)

        # Verify that bind_to_supervisor was called with a tool_approval_decision_key
        # for the developer subagent
        dev_call_kwargs = mock_sub_agents[developer_name].bind_to_supervisor.call_args[
            1
        ]
        assert "tool_approval_decision_key" in dev_call_kwargs

        # The key should be a RuntimeIOKey that resolves to a subsession-scoped path
        tool_approval_key = dev_call_kwargs["tool_approval_decision_key"]
        assert isinstance(tool_approval_key, RuntimeIOKey)

        # Simulate a state with an active subsession to verify the resolved key path
        state_with_subsession = {
            **base_flow_state,
            "context": {
                supervisor_name: {
                    "active_subsession": 1,
                }
            },
        }
        resolved_key = tool_approval_key.to_iokey(state_with_subsession)
        assert resolved_key.target == "context"
        # Key should be namespaced with supervisor, subagent, and subsession ID as separate subkeys
        assert resolved_key.subkeys[0] == supervisor_name
        assert resolved_key.subkeys[1] == developer_name
        assert resolved_key.subkeys[2] == "1"
        assert resolved_key.subkeys[3] == "tool_approval_decision"

    def test_bind_to_supervisor_passes_subsession_scoped_cycle_count_key(
        self,
        all_node_mocks,
        mock_router,
        mock_sub_agents,
        base_flow_state,
        supervisor_name,
        developer_name,
        make_supervisor,
    ):
        """Attach() passes a subsession-scoped cycle_count_key to each subagent.

        The key must resolve to a path that includes the supervisor name, subagent name, and subsession ID — not just
        the component name — to prevent race conditions when the same subagent runs in multiple subsessions.
        """
        nodes = all_node_mocks

        supervisor = make_supervisor()

        nodes["agent"].run.return_value = {
            **base_flow_state,
            FlowStateKeys.CONVERSATION_HISTORY: {
                supervisor_name: [AIMessage(content="All done.", tool_calls=[])]
            },
        }
        nodes["final_response"].run.return_value = {**base_flow_state}
        mock_router.route.return_value = END

        _compile(supervisor, mock_router)

        # Verify that bind_to_supervisor was called with a cycle_count_key
        # for the developer subagent
        dev_call_kwargs = mock_sub_agents[developer_name].bind_to_supervisor.call_args[
            1
        ]
        assert "cycle_count_key" in dev_call_kwargs

        # The key should be a RuntimeIOKey that resolves to a subsession-scoped path
        cycle_count_key = dev_call_kwargs["cycle_count_key"]
        assert isinstance(cycle_count_key, RuntimeIOKey)

        # Simulate a state with an active subsession to verify the resolved key path
        state_with_subsession = {
            **base_flow_state,
            "context": {
                supervisor_name: {
                    "active_subsession": 1,
                }
            },
        }
        resolved_key = cycle_count_key.to_iokey(state_with_subsession)
        assert resolved_key.target == "context"
        # Key should be namespaced with supervisor, subagent, and subsession ID as separate subkeys
        assert resolved_key.subkeys[0] == supervisor_name
        assert resolved_key.subkeys[1] == developer_name
        assert resolved_key.subkeys[2] == "1"
        assert resolved_key.subkeys[3] == "cycle_count"

    def test_the_subagent_writes_its_outcome_where_the_return_node_reads_it(
        self,
        all_node_mocks,  # pylint: disable=unused-argument  # activates the node mocks
        mock_subagent_return_node_cls,
        mock_router,
        mock_sub_agents,
        base_flow_state,
        supervisor_name,
        developer_name,
        make_supervisor,
    ):
        """The outcome key the subagent writes through and the one ``SubagentReturnNode`` reads resolve to one path."""
        _compile(make_supervisor(), mock_router)
        written = mock_sub_agents[developer_name].bind_to_supervisor.call_args.kwargs[
            "outcome_key"
        ]
        read = mock_subagent_return_node_cls.call_args.kwargs["outcome_key"]
        state = {
            **base_flow_state,
            "context": {
                supervisor_name: {
                    "active_subsession": 1,
                    "active_subagent_name": developer_name,
                }
            },
        }

        assert written.to_iokey(state) == read.to_iokey(state)
        assert written.to_iokey(state).subkeys == [
            supervisor_name,
            developer_name,
            "1",
            "outcome",
        ]

    @pytest.mark.parametrize("renders_messages", [True, False])
    def test_the_delegation_node_asks_whether_a_subagent_renders_messages(
        self,
        all_node_mocks,  # pylint: disable=unused-argument  # activates the node mocks
        mock_delegation_node_cls,
        mock_router,
        mock_sub_agents,
        developer_name,
        make_supervisor,
        renders_messages,
    ):
        """It's asked when the node delegates and not here, because a prompt has no blocks to ask about until then."""
        mock_sub_agents[developer_name].renders_messages = Mock(
            return_value=renders_messages
        )

        _compile(make_supervisor(), mock_router)

        delivers_as_message = mock_delegation_node_cls.call_args.kwargs[
            "delivers_as_message"
        ]
        assert delivers_as_message(developer_name) is renders_messages

    def test_the_experimental_agent_takes_every_key_the_supervisor_binds_with(
        self,
        all_node_mocks,  # pylint: disable=unused-argument  # activates the node mocks
        mock_router,
        mock_sub_agents,
        developer_name,
        make_supervisor,
    ):
        """An experimental flow pairs this supervisor with its own agent component, whose ``bind_to_supervisor`` has to
        take whatever is passed here."""
        _compile(make_supervisor(), mock_router)
        bound_with = mock_sub_agents[developer_name].bind_to_supervisor.call_args.kwargs

        inspect.signature(ExperimentalAgentComponent.bind_to_supervisor).bind(
            Mock(), **bound_with
        )

    def test_subagent_router_routes_back_to_subagent_return(
        self,
        all_node_mocks,
        mock_router,
        mock_sub_agents,
        base_flow_state,
        supervisor_name,
        developer_name,
        make_supervisor,
    ):
        """The router passed to each subagent always routes back to #subagent_return."""
        nodes = all_node_mocks

        supervisor = make_supervisor()

        nodes["agent"].run.return_value = {
            **base_flow_state,
            FlowStateKeys.CONVERSATION_HISTORY: {
                supervisor_name: [AIMessage(content="All done.", tool_calls=[])]
            },
        }
        nodes["final_response"].run.return_value = {**base_flow_state}
        mock_router.route.return_value = END

        _compile(supervisor, mock_router)

        sub_router = mock_sub_agents[developer_name].attach.call_args[0][1]
        assert sub_router.route(base_flow_state) == f"{supervisor_name}#subagent_return"

    @pytest.mark.parametrize(
        ("response_schema_id", "response_schema_version", "final_tool_calls"),
        [
            (None, None, []),
            (
                "general/structured_response",
                "1.0.0",
                [
                    {
                        "id": "schema_call_789",
                        "name": "custom_response_tool",
                        "args": {"summary": "All done", "score": 10},
                    }
                ],
            ),
        ],
    )
    def test_full_subagent_delegation_loop(
        self,
        all_node_mocks,
        mock_router,
        base_flow_state,
        supervisor_name,
        developer_name,
        delegate_tool_call,
        mock_toolset,
        tester_name,
        make_supervisor,
        response_schema_id,
        response_schema_version,
        final_tool_calls,
    ):
        """Full loop: agent → delegation → subagent node → subagent_return → agent → final_response.

        Uses RoutingMockSubagentComponent for the developer subagent so the
        delegation path through the real graph can be exercised end-to-end
        without needing a fully wired SubagentComponent.
        """
        nodes = all_node_mocks

        # Fix mock_toolset to not report collision with schema tool
        mock_toolset.__contains__ = Mock(
            side_effect=lambda name: name != "custom_response_tool"
        )

        # Create routing supervisor with schema params
        routing_sub_agents = {
            developer_name: RoutingMockSubagentComponent(name=developer_name),
            tester_name: MockSubagentComponent(name=tester_name),
        }
        routing_supervisor = make_supervisor(
            subagent_components=routing_sub_agents,
            response_schema_id=response_schema_id,
            response_schema_version=response_schema_version,
        )

        nodes["agent"].run.side_effect = [
            # First call: delegate to developer subagent
            {
                **base_flow_state,
                FlowStateKeys.CONVERSATION_HISTORY: {
                    supervisor_name: [
                        AIMessage(content="", tool_calls=[delegate_tool_call])
                    ]
                },
            },
            # Second call: after subagent_return, emit final response
            {
                **base_flow_state,
                FlowStateKeys.CONVERSATION_HISTORY: {
                    supervisor_name: [
                        AIMessage(content="All done.", tool_calls=final_tool_calls)
                    ]
                },
            },
        ]
        # Delegation node routes to developer#agent via _delegation_router
        nodes["delegation"].run.return_value = {
            **base_flow_state,
            "context": {
                supervisor_name: {
                    "active_subagent_name": developer_name,
                    "active_subsession": 1,
                }
            },
        }
        # Subagent return clears active subagent → _delegation_router falls back to supervisor#agent
        nodes["subagent_return"].run.return_value = {
            **base_flow_state,
            "context": {
                supervisor_name: {
                    "active_subagent_name": None,
                    "active_subsession": None,
                }
            },
        }
        nodes["final_response"].run.return_value = {**base_flow_state}
        mock_router.route.return_value = END

        compiled = _compile(routing_supervisor, mock_router)
        compiled.invoke(base_flow_state)

        assert nodes["agent"].run.call_count == 2
        nodes["delegation"].run.assert_called_once()
        nodes["subagent_return"].run.assert_called_once()
        nodes["final_response"].run.assert_called_once()
        nodes["tools"].run.assert_not_called()
        mock_router.route.assert_called_once()

    @pytest.mark.parametrize(
        ("status", "expected_agent_runs"),
        [
            # Recovering: finishing would end the turn with the message that recovers it unread, so the turn goes back to
            # the agent, which reads the message and ends the recovery.
            (WorkflowStatusEnum.RECOVERY, 2),
            # Any other status: the turn finishes through the outgoing router, as before.
            (WorkflowStatusEnum.EXECUTION, 1),
        ],
        ids=["recovering", "not_recovering"],
    )
    def test_final_response_goes_back_to_the_agent_only_while_the_turn_is_being_recovered(
        self,
        all_node_mocks,
        mock_router,
        base_flow_state,
        supervisor_name,
        make_supervisor,
        status,
        expected_agent_runs,
    ):
        nodes = all_node_mocks
        supervisor = make_supervisor()
        answered = {
            **base_flow_state,
            FlowStateKeys.CONVERSATION_HISTORY: {
                supervisor_name: [AIMessage(content="All done.", tool_calls=[])]
            },
        }
        nodes["agent"].run.return_value = answered
        # The first pass through the final response is the one the stop interrupted. The agent that reads the message
        # ends the recovery, so the second pass is a normal one.
        nodes["final_response"].run.side_effect = [
            {**answered, FlowStateKeys.STATUS: status},
            {**answered, FlowStateKeys.STATUS: WorkflowStatusEnum.EXECUTION},
        ]
        mock_router.route.return_value = END

        _compile(supervisor, mock_router).invoke(base_flow_state)

        assert nodes["agent"].run.call_count == expected_agent_runs
        assert nodes["final_response"].run.call_count == expected_agent_runs
        mock_router.route.assert_called_once()

    def test_routing_errors_propagate(
        self,
        all_node_mocks,
        mock_router,
        base_flow_state,
        make_supervisor,
    ):
        """RoutingError from _agent_node_router propagates out of graph execution."""
        nodes = all_node_mocks

        supervisor = make_supervisor()

        # Agent returns state with no conversation history → router raises RoutingError
        nodes["agent"].run.return_value = {**base_flow_state}

        compiled = _compile(supervisor, mock_router)

        with pytest.raises(RoutingError, match="Conversation history not found"):
            compiled.invoke(base_flow_state)


class TestSupervisorMaxCycles:
    """Tests for max_cycles soft limit on SupervisorAgentComponent."""

    @pytest.mark.usefixtures(
        "mock_final_response_node_cls",
        "mock_delegation_node_cls",
        "mock_subagent_return_node_cls",
    )
    def test_the_agent_and_tool_nodes_share_one_interrupted_call_settler(
        self,
        mock_agent_node_cls,
        mock_router,
        make_supervisor,
        mock_state_graph,
        mock_tool_node_cls,
    ):
        """Both nodes settle the cards of the calls a stopped turn left open, so they settle them alike."""
        supervisor = make_supervisor()
        supervisor.attach(mock_state_graph, mock_router)

        settler = mock_agent_node_cls.call_args[1]["interrupted_call_settler"]
        assert isinstance(settler, InterruptedCallSettler)
        assert mock_tool_node_cls.call_args[1]["interrupted_call_settler"] is settler

    @pytest.mark.usefixtures(
        "mock_tool_node_cls",
        "mock_final_response_node_cls",
        "mock_delegation_node_cls",
        "mock_subagent_return_node_cls",
    )
    def test_max_cycles_passed_to_agent_node(
        self,
        mock_agent_node_cls,
        mock_router,
        make_supervisor,
        mock_state_graph,
        supervisor_name,
    ):
        """SupervisorAgentComponent.attach() passes max_cycles and cycle_count_key to AgentNode."""
        supervisor = make_supervisor(max_cycles=7)
        supervisor.attach(mock_state_graph, mock_router)

        call_kwargs = mock_agent_node_cls.call_args[1]
        assert call_kwargs["cycle_budget"].max_cycles == 7
        cycle_count_key = call_kwargs["cycle_budget"].cycle_count_key
        assert isinstance(cycle_count_key, RuntimeIOKey)
        # Resolve the RuntimeIOKey (state unused for supervisor's own standalone key)
        resolved = cycle_count_key.to_iokey({})
        assert resolved.target == "context"
        subkeys = list(resolved.subkeys or [])
        assert supervisor_name in subkeys
        assert "cycle_count" in subkeys

    @pytest.mark.usefixtures(
        "mock_tool_node_cls",
        "mock_final_response_node_cls",
        "mock_delegation_node_cls",
        "mock_subagent_return_node_cls",
    )
    def test_max_cycles_default_passed_to_agent_node_when_unset(
        self,
        mock_agent_node_cls,
        mock_router,
        make_supervisor,
        mock_state_graph,
    ):
        """When max_cycles is not overridden, the default is forwarded to AgentNode."""
        supervisor = make_supervisor()
        supervisor.attach(mock_state_graph, mock_router)

        call_kwargs = mock_agent_node_cls.call_args[1]
        assert (
            call_kwargs["cycle_budget"].max_cycles
            == AgentComponentBase._DEFAULT_MAX_CYCLES
        )

    @pytest.mark.parametrize("max_cycles", [0, -5])
    def test_max_cycles_validator_rejects_non_positive(
        self, make_supervisor, max_cycles
    ):
        """max_cycles must be >= 1; zero or negative values raise ValidationError."""
        with pytest.raises(ValidationError, match="max_cycles must be at least 1"):
            make_supervisor(max_cycles=max_cycles)

    @pytest.mark.usefixtures(
        "mock_tool_node_cls",
        "mock_final_response_node_cls",
        "mock_delegation_node_cls",
        "mock_subagent_return_node_cls",
    )
    def test_iteration_warning_offset_passed_to_agent_node(
        self,
        mock_agent_node_cls,
        mock_router,
        make_supervisor,
        mock_state_graph,
    ):
        """Attach() forwards the resolved iteration_warning_offset to AgentNode, same as max_cycles."""
        supervisor = make_supervisor(
            max_cycles=MaxCyclesConfig(threshold=7, iteration_warning_offset=2)
        )
        supervisor.attach(mock_state_graph, mock_router)

        call_kwargs = mock_agent_node_cls.call_args[1]
        assert call_kwargs["cycle_budget"].max_cycles == 7
        assert call_kwargs["cycle_budget"].iteration_warning_offset == 2

    @pytest.mark.usefixtures(
        "mock_tool_node_cls",
        "mock_final_response_node_cls",
        "mock_delegation_node_cls",
        "mock_subagent_return_node_cls",
    )
    def test_iteration_warning_offset_defaults_to_ten_when_max_cycles_is_plain_int(
        self,
        mock_agent_node_cls,
        mock_router,
        make_supervisor,
        mock_state_graph,
    ):
        """The legacy plain-int max_cycles form still forwards the default offset (10) when threshold is large
        enough."""
        supervisor = make_supervisor(max_cycles=50)
        supervisor.attach(mock_state_graph, mock_router)

        call_kwargs = mock_agent_node_cls.call_args[1]
        assert call_kwargs["cycle_budget"].iteration_warning_offset == 10

    @pytest.mark.usefixtures(
        "mock_tool_node_cls",
        "mock_final_response_node_cls",
        "mock_delegation_node_cls",
        "mock_subagent_return_node_cls",
    )
    def test_iteration_warning_offset_clamped_for_small_plain_int_max_cycles(
        self,
        mock_agent_node_cls,
        mock_router,
        make_supervisor,
        mock_state_graph,
    ):
        """The legacy plain-int max_cycles form defaults the offset to min(10, threshold // 2)."""
        supervisor = make_supervisor(max_cycles=7)
        supervisor.attach(mock_state_graph, mock_router)

        call_kwargs = mock_agent_node_cls.call_args[1]
        assert call_kwargs["cycle_budget"].iteration_warning_offset == 3


class TestSupervisorMaxWrapUpRetries:
    """Tests for max_wrap_up_retries on SupervisorAgentComponent."""

    def test_max_wrap_up_retries_default_is_three(self, make_supervisor):
        """max_wrap_up_retries defaults to 3."""
        supervisor = make_supervisor()
        assert supervisor.max_wrap_up_retries == 3

    @pytest.mark.parametrize("max_wrap_up_retries", [1, 3, 10])
    def test_max_wrap_up_retries_valid_values(
        self, make_supervisor, max_wrap_up_retries
    ):
        """max_wrap_up_retries accepts any positive integer."""
        supervisor = make_supervisor(max_wrap_up_retries=max_wrap_up_retries)
        assert supervisor.max_wrap_up_retries == max_wrap_up_retries

    @pytest.mark.parametrize("max_wrap_up_retries", [0, -1, -5])
    def test_max_wrap_up_retries_rejects_non_positive(
        self, make_supervisor, max_wrap_up_retries
    ):
        """max_wrap_up_retries must be at least 1; zero or negative raises ValidationError."""
        with pytest.raises(
            ValidationError, match="max_wrap_up_retries must be at least 1"
        ):
            make_supervisor(max_wrap_up_retries=max_wrap_up_retries)

    @pytest.mark.usefixtures(
        "mock_tool_node_cls",
        "mock_final_response_node_cls",
        "mock_delegation_node_cls",
        "mock_subagent_return_node_cls",
    )
    @pytest.mark.parametrize(
        "override, expected",
        [({"max_wrap_up_retries": 5}, 5), ({}, 3)],
    )
    def test_max_wrap_up_retries_forwarded_to_agent_node(
        self,
        mock_agent_node_cls,
        mock_router,
        make_supervisor,
        mock_state_graph,
        override,
        expected,
    ):
        """Attach() forwards max_wrap_up_retries to AgentNode (explicit value or default 3)."""
        supervisor = make_supervisor(**override)
        supervisor.attach(mock_state_graph, mock_router)

        call_kwargs = mock_agent_node_cls.call_args[1]
        assert call_kwargs["cycle_budget"].max_wrap_up_retries == expected


class TestSupervisorDelegationEventWiring:
    """Tests that attach() gives the delegation nodes what they need to emit internal events."""

    @pytest.mark.usefixtures(
        "mock_agent_node_cls",
        "mock_tool_node_cls",
        "mock_final_response_node_cls",
    )
    @pytest.mark.parametrize(
        "node_cls_fixture",
        ["mock_delegation_node_cls", "mock_subagent_return_node_cls"],
    )
    def test_event_tracking_args_passed_to_delegation_nodes(
        self,
        request,
        node_cls_fixture,
        mock_delegation_node_cls,
        mock_subagent_return_node_cls,
        mock_router,
        make_supervisor,
        mock_state_graph,
        flow_id,
        flow_type,
        mock_internal_event_client,
        supervisor_name,
    ):
        """Without these, delegations to sub-agents produce no analytics events."""
        node_cls = request.getfixturevalue(node_cls_fixture)
        supervisor = make_supervisor()

        supervisor.attach(mock_state_graph, mock_router)

        tracker = node_cls.call_args[1]["tracker"]
        assert isinstance(tracker, SubagentDelegationTracker)

        # Assert on what the tracker emits rather than its private fields: the
        # binding is only correct if the payload is.
        tracker.rejected(reason=DelegationRejectionReason.LIMIT_REACHED)
        call_kwargs = mock_internal_event_client.track_event.call_args.kwargs
        assert call_kwargs["category"] == flow_type.value
        assert call_kwargs["additional_properties"].label == supervisor_name
        assert call_kwargs["additional_properties"].value == flow_id
        assert call_kwargs["additional_properties"].extra["parallel"] is False


class TestSupervisorIdenticalToolCallLimit:
    """Tests for identical_tool_call_limit wiring on SupervisorAgentComponent.

    The field is inherited from AgentComponentBase, so a YAML config that sets it validates regardless of whether the
    factory promotes the component to a supervisor; this suite pins that the value actually reaches ToolNode.
    """

    @pytest.mark.usefixtures(
        "mock_agent_node_cls",
        "mock_final_response_node_cls",
        "mock_delegation_node_cls",
        "mock_subagent_return_node_cls",
    )
    @pytest.mark.parametrize("identical_tool_call_limit", [0, 3])
    def test_attach_passes_identical_tool_call_limit_to_tool_node(
        self,
        mock_tool_node_cls,
        mock_router,
        make_supervisor,
        mock_state_graph,
        identical_tool_call_limit,
    ):
        supervisor = make_supervisor(
            identical_tool_call_limit=identical_tool_call_limit
        )
        supervisor.attach(mock_state_graph, mock_router)

        call_kwargs = mock_tool_node_cls.call_args[1]
        assert call_kwargs["identical_call_limit"] == identical_tool_call_limit

    @pytest.mark.usefixtures(
        "mock_agent_node_cls",
        "mock_final_response_node_cls",
        "mock_delegation_node_cls",
        "mock_subagent_return_node_cls",
    )
    @pytest.mark.parametrize(
        "kwargs,expected",
        [({"max_wrap_up_retries": 5}, 5), ({}, 3)],
    )
    def test_attach_passes_max_wrap_up_retries_to_tool_node(
        self,
        mock_tool_node_cls,
        mock_router,
        make_supervisor,
        mock_state_graph,
        kwargs,
        expected,
    ):
        supervisor = make_supervisor(identical_tool_call_limit=3, **kwargs)
        supervisor.attach(mock_state_graph, mock_router)

        call_kwargs = mock_tool_node_cls.call_args[1]
        assert call_kwargs["identical_call_max_wrap_up_retries"] == expected


class _SizedSubagent:
    """Subagent stub whose ``attach`` adds ``nodes`` real nodes and whose cycle budget is ``cycles``."""

    def __init__(self, name: str, nodes: int, cycles: int):
        self.name = name
        self.description = "A test subagent."
        self._nodes = nodes
        self._cycles = cycles

    def bind_to_supervisor(self, **_kwargs):
        """No-op: the stub needs no key factories."""

    def max_iterations(self) -> int:
        return self._cycles

    def attach(self, graph: StateGraph, router) -> None:
        for i in range(self._nodes):
            graph.add_node(f"{self.name}_n{i}", lambda _state: {})


class TestSupervisorGraphSteps:
    """The step count adds ``max_delegations`` runs of the slowest subagent to the supervisor's own loop."""

    SLOWEST_PASS = (
        4 * 5
    )  # developer: 4 nodes x 5 cycles. The tester passes in 3 x 2 = 6.

    @pytest.fixture(name="subagents")
    def subagents_fixture(self, developer_name, tester_name):
        return {
            developer_name: _SizedSubagent(developer_name, nodes=4, cycles=5),
            tester_name: _SizedSubagent(tester_name, nodes=3, cycles=2),
        }

    @staticmethod
    def _attach(supervisor):
        graph = StateGraph(FlowState)
        supervisor.attach(graph, Mock())
        return len(graph.nodes)

    def _steps(self, make_supervisor, subagents, max_delegations):
        supervisor = make_supervisor(
            subagent_components=subagents, max_delegations=max_delegations
        )
        return supervisor.graph_steps(self._attach(supervisor))

    def test_each_delegation_adds_the_slowest_subagent_pass(
        self, make_supervisor, subagents
    ):
        one = self._steps(make_supervisor, subagents, 1)
        three = self._steps(make_supervisor, subagents, 3)

        assert three - one == 2 * self.SLOWEST_PASS

    def test_without_max_delegations_it_assumes_the_default(
        self, make_supervisor, subagents
    ):
        one = self._steps(make_supervisor, subagents, 1)
        unset = self._steps(make_supervisor, subagents, None)

        assert unset - one == (DEFAULT_ASSUMED_DELEGATIONS - 1) * self.SLOWEST_PASS

    @pytest.mark.parametrize("max_delegations", [5, None])
    def test_the_supervisors_own_cycles_cap_the_delegations(
        self, make_supervisor, subagents, max_delegations
    ):
        supervisor = make_supervisor(
            subagent_components=subagents, max_delegations=max_delegations, max_cycles=2
        )
        added = self._attach(supervisor)
        own_nodes = added - (4 + 3)

        assert supervisor.graph_steps(added) == own_nodes * 2 + 2 * self.SLOWEST_PASS

    def test_the_own_loop_counts_every_node_except_the_subagents(
        self, make_supervisor, subagents
    ):
        supervisor = make_supervisor(subagent_components=subagents, max_delegations=1)
        added = self._attach(supervisor)
        own_nodes = added - (4 + 3)

        assert (
            supervisor.graph_steps(added)
            == own_nodes * supervisor.max_iterations() + self.SLOWEST_PASS
        )
