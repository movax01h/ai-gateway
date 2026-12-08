# `compile_as_subagent` is a method of `AgentComponent` (agent/component.py), not its own
# module, so the file-naming-for-tests 1-source-to-1-test heuristic doesn't apply here.
# pylint: disable=file-naming-for-tests
"""Test suite for AgentComponent.compile_as_subagent (the SupervisorAgentComponentV2 dispatch path)."""

from unittest.mock import Mock, patch

import pytest
from langgraph.graph import END
from langgraph.graph.state import CompiledStateGraph

from duo_workflow_service.agent_platform.core.inbox import Address, Claimant
from duo_workflow_service.agent_platform.v1.components.agent.component import (
    SUBSESSION_ID_CONTEXT_KEY,
    AgentComponent,
)
from duo_workflow_service.agent_platform.v1.components.agent.nodes.agent_node import (
    AgentNode,
)
from duo_workflow_service.agent_platform.v1.components.agent.nodes.tool_approval_fetch_node import (
    ToolApprovalFetchNode,
)
from duo_workflow_service.agent_platform.v1.state.base import RuntimeIOKey
from duo_workflow_service.entities import WorkflowStatusEnum


def _run_address(state) -> Address:
    """The address of one dispatched run, as a supervisor would resolve it."""
    return Address.of("supervisor").child("subagent", state["context"]["call_id"])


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
            "prompt_id": "test_prompt_id",
            "toolset": mock_toolset,
            "prompt_registry": mock_prompt_registry,
            "internal_event_client": mock_internal_event_client,
        }
        kwargs.update(overrides)
        return AgentComponent(**kwargs)

    return _make


@pytest.fixture(name="subagent_component")
def subagent_component_fixture(make_agent_component):
    """Fixture for an AgentComponent with a description, ready to compile_as_subagent."""
    return make_agent_component(description="A test subagent.")


class TestCompileAsSubagentUiChatLog:
    def test_agent_node_keeps_appending_ui_chat_log(self, subagent_component):
        """The dispatch node appends the subagent's final ui_chat_log to the parent's, so a trim inside the subagent
        would drop entries (gitlab-org/gitlab#628017)."""
        with patch(
            "duo_workflow_service.agent_platform.v1.components.agent.component.AgentNode",
            wraps=AgentNode,
        ) as agent_node_cls:
            subagent_component.compile_as_subagent(address=_run_address)

        assert agent_node_cls.call_args.kwargs["trim_ui_chat_log"] is False


class TestCompileAsSubagentValidation:
    """Tests for compile_as_subagent's validation."""

    def test_requires_description(self, make_agent_component):
        component = make_agent_component()
        with pytest.raises(ValueError, match="must have a description"):
            component.compile_as_subagent(address=_run_address)

    def test_succeeds_with_description(self, subagent_component):
        # Should not raise.
        subagent_component.compile_as_subagent(address=_run_address)


class TestCompileAsSubagentGraphStructure:
    """Tests for the graph compile_as_subagent produces."""

    def test_returns_compiled_state_graph(self, subagent_component):
        compiled = subagent_component.compile_as_subagent(address=_run_address)
        assert isinstance(compiled, CompiledStateGraph)

    def test_entry_point_is_the_component_entry_hook(self, subagent_component):
        compiled = subagent_component.compile_as_subagent(address=_run_address)
        assert subagent_component.__entry_hook__() in compiled.nodes

    def test_graph_has_no_checkpointer(self, subagent_component):
        """No checkpointer of its own -- relies on config forwarding for nested-Pregel inheritance."""
        compiled = subagent_component.compile_as_subagent(address=_run_address)
        assert compiled.checkpointer is None

    def test_final_response_node_is_present(self, subagent_component):
        """The standard 3-node ReAct loop (agent/tools/final_response) is still fully wired."""
        compiled = subagent_component.compile_as_subagent(address=_run_address)
        assert f"{subagent_component.name}#final_response" in compiled.nodes
        assert f"{subagent_component.name}#tools" in compiled.nodes

    def test_graph_is_terminated_by_an_end_component(self, subagent_component):
        """The subagent graph ends the way a flow does, so a finished subsession says so in its own state.

        ``SubagentDispatchNode`` reads that status back rather than inferring completion from ``ainvoke`` having
        returned, so the node has to exist and has to be what ``final_response`` hands off to.
        """
        compiled = subagent_component.compile_as_subagent(address=_run_address)

        assert "terminate_flow" in compiled.nodes
        # `final_response`'s conditional edge carries no path map, so the target
        # isn't in the drawn graph -- ask the branch itself where it routes.
        branch = next(
            iter(
                compiled.builder.branches[
                    f"{subagent_component.name}#final_response"
                ].values()
            )
        )
        assert branch.path.invoke({}) == "terminate_flow"
        assert (END, "terminate_flow") not in compiled.builder.edges
        assert ("terminate_flow", END) in compiled.builder.edges

    @pytest.mark.asyncio
    async def test_reaching_the_terminal_node_marks_the_subsession_completed(
        self, subagent_component
    ):
        """The status write itself, exercised rather than inferred from the topology."""
        compiled = subagent_component.compile_as_subagent(address=_run_address)

        result = await compiled.nodes["terminate_flow"].ainvoke(
            {"status": WorkflowStatusEnum.EXECUTION}
        )

        assert result == {"status": WorkflowStatusEnum.COMPLETED}

    def test_does_not_mutate_bind_to_supervisor_state(self, subagent_component):
        """compile_as_subagent is a distinct mechanism from bind_to_supervisor -- it must not set that flag."""
        subagent_component.compile_as_subagent(address=_run_address)
        assert not subagent_component._is_bound_to_supervisor


class TestCompileAsSubagentSessionIdKey:
    """Tests for the per-invocation subsession ID plumbing."""

    def test_session_id_key_reads_from_subsession_id_context_key(
        self, subagent_component
    ):
        subagent_component.compile_as_subagent(address=_run_address)

        resolved = subagent_component._session_id_key.to_iokey({})
        assert resolved.target == "context"
        assert resolved.subkeys == [SUBSESSION_ID_CONTEXT_KEY]

    def test_session_id_key_is_optional(self, subagent_component):
        """Must not KeyError when a caller invokes without setting the subsession ID."""
        subagent_component.compile_as_subagent(address=_run_address)

        resolved = subagent_component._session_id_key.to_iokey({})
        state = {
            "status": None,
            "conversation_history": {},
            "ui_chat_log": [],
            "context": {},
            "agent_context_limits": {},
        }
        assert resolved.value_from_state(state) is None

    def test_session_id_key_resolves_value_set_by_caller(self, subagent_component):
        subagent_component.compile_as_subagent(address=_run_address)

        resolved = subagent_component._session_id_key.to_iokey({})
        state = {
            "status": None,
            "conversation_history": {},
            "ui_chat_log": [],
            "context": {SUBSESSION_ID_CONTEXT_KEY: 7},
            "agent_context_limits": {},
        }
        assert resolved.value_from_state(state) == 7


class TestCompileAsSubagentIndependenceFromBindToSupervisor:
    """compile_as_subagent and bind_to_supervisor are independent, purely-additive mechanisms."""

    def test_bind_to_supervisor_still_works_after_class_is_extended(
        self, make_agent_component
    ):
        """Adding compile_as_subagent must not have broken the existing bind_to_supervisor path."""
        component = make_agent_component(description="Test agent for supervisor")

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

        assert component._is_bound_to_supervisor


class TestCompileAsSubagentClaimant:
    """A dispatched run takes only what's addressed to it, never what names no recipient."""

    @staticmethod
    def _claimant(component, state, address) -> Claimant:
        with patch(
            "duo_workflow_service.agent_platform.v1.components.agent.component.AgentNode"
        ) as agent_node_cls:
            agent_node_cls.return_value.name = f"{component.name}#agent"
            component.compile_as_subagent(address=address)
        return agent_node_cls.return_value.claimant(state)

    def test_a_dispatched_run_takes_only_its_own_address(
        self, subagent_component, component_name
    ):
        def run_address(state):
            return Address.of("supervisor").child(
                component_name, state["context"]["call_id"]
            )

        claimant = self._claimant(
            subagent_component, {"context": {"call_id": "call-1"}}, address=run_address
        )

        assert claimant == Claimant(
            recipient=Address.of("supervisor").child(component_name, "call-1"),
            accepts_unaddressed=False,
        )

    def test_a_dispatched_run_tells_its_nodes_they_run_for_a_supervisor(
        self, subagent_component
    ):
        with (
            patch(
                "duo_workflow_service.agent_platform.v1.components.agent.component.AgentNode"
            ) as agent_node_cls,
            patch(
                "duo_workflow_service.agent_platform.v1.components.agent.component.FinalResponseNode"
            ) as final_response_node_cls,
        ):
            agent_node_cls.return_value.name = f"{subagent_component.name}#agent"
            final_response_node_cls.return_value.name = (
                f"{subagent_component.name}#final_response"
            )
            subagent_component.compile_as_subagent(
                address=lambda _state: Address.of("supervisor").child("x", "call-1")
            )

        assert agent_node_cls.return_value.is_subagent is True
        assert final_response_node_cls.return_value.is_subagent is True


class TestCompileAsSubagentOutcome:
    """A dispatched run that renders messages writes how its delegation ended, in its own state."""

    @staticmethod
    def _nodes(component, renders_messages: bool) -> tuple[Mock, Mock]:
        with (
            patch(
                "duo_workflow_service.agent_platform.v1.components.agent.component.AgentNode"
            ) as agent_node_cls,
            patch(
                "duo_workflow_service.agent_platform.v1.components.agent.component.FinalResponseNode"
            ) as final_response_node_cls,
            patch.object(
                type(component),
                "_build_prompt",
                return_value=Mock(message_tpl=Mock() if renders_messages else None),
            ),
        ):
            agent_node_cls.return_value.name = f"{component.name}#agent"
            final_response_node_cls.return_value.name = (
                f"{component.name}#final_response"
            )
            component.compile_as_subagent(address=_run_address)
        return agent_node_cls.return_value, final_response_node_cls.return_value

    def test_both_nodes_get_an_outcome_key_under_the_components_own_name(
        self, subagent_component, component_name
    ):
        nodes = self._nodes(subagent_component, renders_messages=True)

        for node in nodes:
            key = node.outcome_key.to_iokey({"context": {}})
            assert (key.target, key.subkeys) == ("context", [component_name, "outcome"])

    def test_a_run_on_the_old_prompt_format_gets_no_outcome_key(
        self, subagent_component
    ):
        nodes = self._nodes(subagent_component, renders_messages=False)

        assert [node.outcome_key for node in nodes] == [None, None]


class TestCompileAsSubagentAddress:
    """A subagent's approval gate asks under the address of the run it's in, which only its dispatcher knows."""

    @staticmethod
    def _gate_address(component, state, **compile_kwargs) -> Address:
        with patch(
            "duo_workflow_service.agent_platform.v1.components.agent.component.ToolApprovalFetchNode",
            wraps=ToolApprovalFetchNode,
        ) as fetch_node_cls:
            component.compile_as_subagent(**compile_kwargs)
        return fetch_node_cls.call_args.kwargs["address"](state)

    def test_the_gate_asks_under_the_address_the_resolver_returns(
        self, make_agent_component, component_name
    ):
        component = make_agent_component(
            description="A test subagent.", require_tool_approval=True
        )

        def run_address(state):
            return Address.of("supervisor").child(
                component_name, state["context"]["call_id"]
            )

        asked_under = [
            self._gate_address(
                component, {"context": {"call_id": call_id}}, address=run_address
            )
            for call_id in ("call-1", "call-2")
        ]

        assert [str(address) for address in asked_under] == [
            f"supervisor/{component_name}#call-1",
            f"supervisor/{component_name}#call-2",
        ]
