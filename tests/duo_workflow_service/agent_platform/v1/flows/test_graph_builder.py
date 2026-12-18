"""Unit tests for ``FlowGraphBuilder``, exercised without a ``Flow``.

``Flow`` behaviour that happens to run the builder is covered in ``test_base.py``.
What is covered here is the builder's own contract: it holds a run's dependencies
once and turns any config handed to it into a ``StateGraph``, which is what makes a
flow buildable without being a ``Flow``.
"""

from contextlib import contextmanager
from typing import Any, Callable, Optional, override
from unittest.mock import MagicMock, Mock, call, patch

import pytest
from langgraph.errors import GraphRecursionError
from langgraph.graph import StateGraph
from pydantic import ValidationError

from ai_gateway.prompts import BasePromptRegistry
from ai_gateway.response_schemas.base import BaseResponseSchemaRegistry
from duo_workflow_service.agent_platform.constants import (
    END_NODE_STEPS,
    RECURSION_LIMIT,
)
from duo_workflow_service.agent_platform.core.inbox import RunInbox
from duo_workflow_service.agent_platform.v1.catalog import CatalogItems
from duo_workflow_service.agent_platform.v1.components.base import (
    BaseComponent,
    RouterProtocol,
)
from duo_workflow_service.agent_platform.v1.components.human_input import (
    HumanInputComponent,
)
from duo_workflow_service.agent_platform.v1.flows.flow_config import FlowConfig
from duo_workflow_service.agent_platform.v1.flows.graph_builder import FlowGraphBuilder
from duo_workflow_service.agent_platform.v1.routers.router import Router
from duo_workflow_service.components.tools_registry import (
    _AGENT_PRIVILEGES,
    ToolSelector,
    ToolsRegistry,
)
from duo_workflow_service.errors.typing import RequiredToolBlockedByAdministratorError
from lib.events import GLReportingEventContext
from lib.feature_flags.context import FeatureFlag
from lib.internal_events.client import InternalEventsClient
from lib.internal_events.event_enum import EventEnum

_MODULE = "duo_workflow_service.agent_platform.v1.flows.graph_builder"


class _ComponentClassStub:
    """Stands in for a component class: records the params it was called with.

    The builder resolves component classes through ``load_component_class``, so a
    stub is enough to assert what the builder passes to a component's constructor
    without pulling a real component's dependencies into the test.
    """

    def __init__(self, component: Any):
        self._component = component
        self.params: dict[str, Any] = {}

    def __call__(self, **params: Any) -> Any:
        self.params = params
        return self._component


def _component_stub(name: str) -> MagicMock:
    component = MagicMock(spec=BaseComponent)
    component.name = name
    component.__entry_hook__.return_value = f"{name}_entry_node"
    component.max_iterations.return_value = 1
    component.graph_steps.side_effect = lambda added_nodes: added_nodes
    return component


class _NodeComponent(BaseComponent):
    """A real component contributing one real node, for the unpatched-graph test.

    Mirrors what every shipped component does in ``attach``: add its node, then let
    the router own the conditional edge out of it.
    """

    @override
    def max_iterations(self) -> int:
        return 1

    @override
    def __entry_hook__(self) -> str:
        return f"{self.name}_entry_node"

    @override
    def attach(
        self, graph: StateGraph, router: Optional[RouterProtocol] = None
    ) -> None:
        graph.add_node(self.__entry_hook__(), lambda _state: {})
        if router is not None:
            graph.add_conditional_edges(self.__entry_hook__(), router.route)


class _LoopComponent(_NodeComponent):
    """Two real nodes that one pass runs up to three times, like an agent's ``agent`` and ``tools``."""

    @override
    def max_iterations(self) -> int:
        return 3

    @override
    def attach(
        self, graph: StateGraph, router: Optional[RouterProtocol] = None
    ) -> None:
        tools = f"{self.name}_tools"
        graph.add_node(self.__entry_hook__(), lambda _state: {})
        graph.add_node(tools, lambda _state: {})
        graph.add_edge(self.__entry_hook__(), tools)
        if router is not None:
            graph.add_conditional_edges(tools, router.route)


def _router_stub() -> Mock:
    """A built router, for the tests that patch ``Router``: the builder reads its two ends."""
    return Mock(
        spec=Router,
        from_component=_component_stub("agent"),
        to_component=_component_stub("end"),
    )


def _governed_registry(
    *, privileges: list[str], denied_tools: list[str]
) -> ToolsRegistry:
    """A real registry, so the toolsets it hands out say which tools a rule removed."""
    return ToolsRegistry(
        enabled_tools=privileges,
        preapproved_tools=[],
        tool_metadata={},  # type: ignore[typeddict-item]
        denied_tools=denied_tools,
    )


def _step_config(**declared: Any) -> FlowConfig:
    """A flow whose only component is a step that runs ``read_file``."""
    return _config(
        flow={"entry_point": "step"},
        components=[
            {
                "name": "step",
                "type": "DeterministicStepComponent",
                "tool_name": "read_file",
                "inputs": [{"from": "context:goal", "as": "file_path"}],
                **declared,
            }
        ],
        routers=[{"from": "step", "to": "end"}],
    )


def _config(**overrides: Any) -> FlowConfig:
    """A minimal single-component config, overridable per test."""
    params: dict[str, Any] = {
        "flow": {"entry_point": "agent"},
        "components": [{"name": "agent", "type": "AgentComponent"}],
        "routers": [{"from": "agent", "to": "end"}],
        "environment": "ambient",
        "version": "v1",
    }
    params.update(overrides)
    return FlowConfig(**params)


@contextmanager
def _component_classes(classes: dict[str, Callable[..., Any]]):
    """Patch ``load_component_class`` to resolve from ``classes`` by type name."""
    with patch(
        f"{_MODULE}.load_component_class", side_effect=lambda name: classes[name]
    ):
        yield


class TestFlowGraphBuilder:
    @pytest.fixture(name="flow_type")
    def flow_type_fixture(self) -> GLReportingEventContext:
        return GLReportingEventContext.from_workflow_definition("chat")

    @pytest.fixture(name="mock_tools_registry")
    def mock_tools_registry_fixture(self) -> Mock:
        tools_registry = Mock(spec=ToolsRegistry)
        tools_registry.toolset.return_value = Mock(name="toolset", denied_tools=set())
        tools_registry.mcp_tool_names.return_value = ["mcp_tool"]
        tools_registry.ask_listed_tool_names.return_value = set()
        tools_registry.pre_approvals_allowed_by_policy.side_effect = set
        return tools_registry

    @pytest.fixture(name="mock_prompt_registry")
    def mock_prompt_registry_fixture(self) -> Mock:
        return Mock(spec=BasePromptRegistry)

    @pytest.fixture(name="mock_schema_registry")
    def mock_schema_registry_fixture(self) -> Mock:
        return Mock(spec=BaseResponseSchemaRegistry)

    @pytest.fixture(name="mock_internal_event_client")
    def mock_internal_event_client_fixture(self) -> Mock:
        return Mock(spec=InternalEventsClient)

    @pytest.fixture(name="builder")
    def builder_fixture(
        self,
        mock_tools_registry,
        mock_prompt_registry,
        mock_schema_registry,
        mock_internal_event_client,
        flow_type,
        user,
    ) -> FlowGraphBuilder:
        return FlowGraphBuilder(
            tools_registry=mock_tools_registry,
            prompt_registry=mock_prompt_registry,
            schema_registry=mock_schema_registry,
            workflow_id="test-workflow-123",
            workflow_type=flow_type,
            user=user,
            internal_event_client=mock_internal_event_client,
            catalog_items=CatalogItems(),
            allow_agent_to_request_user=True,
        )

    @pytest.mark.parametrize(
        ("enable_web_search", "expected"),
        [(True, ["evil.com"]), (False, None)],
        ids=["web_search_on", "web_search_off"],
    )
    def test_prepare_component_params_passes_the_web_search_denylist(
        self, builder, enable_web_search, expected
    ):
        builder._web_search_blocked_domains = ["evil.com"]

        params = builder._prepare_component_params(
            {
                "name": "agent",
                "type": "OneOffComponent",
                "enable_web_search": enable_web_search,
            },
            _config(flow={}),
        )

        assert params.get("web_search_blocked_domains") == expected

    @pytest.fixture(name="mock_state_graph_class")
    def mock_state_graph_class_fixture(self):
        with patch(f"{_MODULE}.StateGraph") as state_graph_class:
            yield state_graph_class

    @pytest.fixture(name="mock_graph")
    def mock_graph_fixture(self, mock_state_graph_class) -> Mock:
        graph = Mock(spec=StateGraph)
        graph.nodes = {}
        mock_state_graph_class.return_value = graph
        return graph

    def test_build_raises_when_entry_point_is_missing(self, builder, mock_graph):
        config = _config(flow={})

        with pytest.raises(
            ValueError, match="entry_point is not defined in the flow config"
        ):
            builder.build(config)

        mock_graph.set_entry_point.assert_not_called()

    def test_build_returns_the_graph_with_the_entry_component_hooked_up(
        self, builder, mock_graph
    ):
        agent = _component_stub("agent")

        with (
            _component_classes({"AgentComponent": _ComponentClassStub(agent)}),
            patch(f"{_MODULE}.Router"),
        ):
            graph = builder.build(_config())

        assert graph is mock_graph
        mock_graph.set_entry_point.assert_called_once_with("agent_entry_node")

    def test_it_builds_a_real_graph_that_compiles(self, builder):
        """The extraction's actual claim, with nothing patched out.

        Every other test here patches ``StateGraph`` and ``Router`` and asserts call
        shapes, which cannot catch a node name or an edge that LangGraph itself
        rejects. This one lets both run for real, so "a config becomes a graph
        without a ``Flow``" is verified rather than assumed.
        """
        with _component_classes({"NodeComponent": _NodeComponent}):
            graph = builder.build(
                _config(components=[{"name": "agent", "type": "NodeComponent"}])
            )

        assert {"agent_entry_node", "terminate_flow", "abort_flow"} <= set(graph.nodes)
        assert graph.context_schema is RunInbox

        graph.compile()

    def test_build_attaches_the_terminal_components(self, builder, mock_graph):
        """``end`` and ``abort`` are implicit: no config declares them."""
        with (
            _component_classes(
                {"AgentComponent": _ComponentClassStub(_component_stub("agent"))}
            ),
            patch(f"{_MODULE}.Router"),
        ):
            builder.build(_config())

        attached_nodes = [call.args[0] for call in mock_graph.add_node.call_args_list]
        assert "terminate_flow" in attached_nodes
        assert "abort_flow" in attached_nodes

    def test_terminal_component_params_carry_the_runs_identity(
        self, builder, flow_type, user
    ):
        """A subclass seeding its own terminal reuses these instead of restating them."""
        assert builder._terminal_component_params("end") == {
            "name": "end",
            "flow_id": "test-workflow-123",
            "flow_type": flow_type,
            "user": user,
        }

    def test_a_subclass_seeds_its_own_terminals_through_the_seam(
        self,
        mock_tools_registry,
        mock_prompt_registry,
        mock_schema_registry,
        mock_internal_event_client,
        flow_type,
        user,
        mock_graph,
    ):
        """``_seed_terminal_components`` is the one override a different boundary needs."""
        terminal = _component_stub("end")

        class _OneTerminalBuilder(FlowGraphBuilder):
            @override
            def _seed_terminal_components(
                self, graph: StateGraph
            ) -> dict[str, BaseComponent]:
                terminal.attach(graph)
                return {"end": terminal}

        builder = _OneTerminalBuilder(
            tools_registry=mock_tools_registry,
            prompt_registry=mock_prompt_registry,
            schema_registry=mock_schema_registry,
            workflow_id="test-workflow-123",
            workflow_type=flow_type,
            user=user,
            internal_event_client=mock_internal_event_client,
            catalog_items=CatalogItems(),
        )
        agent = _component_stub("agent")

        with _component_classes({"AgentComponent": _ComponentClassStub(agent)}):
            components = builder._build_components(_config(), mock_graph)

        assert components == {"end": terminal, "agent": agent}
        terminal.attach.assert_called_once_with(mock_graph)

    @pytest.mark.usefixtures("mock_graph")
    def test_component_receives_the_builders_dependencies(
        self,
        builder,
        mock_prompt_registry,
        mock_schema_registry,
        flow_type,
        user,
    ):
        agent_class = _ComponentClassStub(_component_stub("agent"))

        with (
            _component_classes({"AgentComponent": agent_class}),
            patch(f"{_MODULE}.Router"),
        ):
            builder.build(_config())

        assert agent_class.params["prompt_registry"] is mock_prompt_registry
        assert agent_class.params["schema_registry"] is mock_schema_registry
        assert agent_class.params["flow_id"] == "test-workflow-123"
        assert agent_class.params["flow_type"] == flow_type
        assert agent_class.params["user"] is user
        assert agent_class.params["environment"] == "ambient"
        assert agent_class.params["allow_agent_to_request_user"] is True
        # ``type`` selects the class; it is not a constructor param.
        assert "type" not in agent_class.params
        assert agent_class.params["name"] == "agent"

    @pytest.mark.usefixtures("mock_graph")
    @pytest.mark.parametrize(
        "comp_type,expects_built_components",
        [("AgentComponent", True), ("DeterministicStepComponent", False)],
    )
    def test_only_agent_components_are_handed_the_shared_components_dict(
        self, builder, comp_type, expects_built_components
    ):
        """The ``AgentComponent`` factory needs it to resolve subagent references."""
        comp_class = _ComponentClassStub(_component_stub("agent"))

        with _component_classes({comp_type: comp_class}), patch(f"{_MODULE}.Router"):
            builder.build(_config(components=[{"name": "agent", "type": comp_type}]))

        assert ("_built_components" in comp_class.params) is expects_built_components

    @pytest.mark.usefixtures("mock_graph")
    def test_duplicate_component_name_raises(self, builder):
        config = _config(
            components=[
                {"name": "agent", "type": "AgentComponent"},
                {"name": "agent", "type": "DeterministicStepComponent"},
            ],
        )

        with (
            _component_classes(
                {
                    "AgentComponent": _ComponentClassStub(_component_stub("agent")),
                    "DeterministicStepComponent": _ComponentClassStub(
                        _component_stub("other")
                    ),
                }
            ),
            patch(f"{_MODULE}.Router"),
        ):
            with pytest.raises(ValueError, match="Duplicate component name: 'agent'"):
                builder.build(config)

    @pytest.mark.usefixtures("mock_graph")
    @pytest.mark.parametrize(
        "ask_listed,expected",
        [
            ({"run_command"}, ["read_file"]),
            (set(), ["read_file", "run_command"]),
        ],
        ids=[
            "an_ask_rule_forces_a_listed_tool_to_prompt",
            "nothing_to_strip",
        ],
    )
    def test_pre_approved_tools_strip_ask_listed_entries(
        self, builder, mock_tools_registry, ask_listed, expected
    ):
        """The flow config's pre-approval list is reduced where it enters.

        Stripping here, rather than at each approval decision, is what stops a flow author pre-approving a tool an
        admin `ask` rule forces to prompt.
        """
        mock_tools_registry.ask_listed_tool_names.return_value = ask_listed

        comp_class = _ComponentClassStub(_component_stub("agent"))
        comp_config: dict[str, Any] = {
            "name": "agent",
            "type": "AgentComponent",
            "pre_approved_tools": ["read_file", "run_command"],
        }

        with (
            _component_classes({"AgentComponent": comp_class}),
            patch(f"{_MODULE}.Router"),
        ):
            builder.build(_config(components=[comp_config]))

        mock_tools_registry.ask_listed_tool_names.assert_called_once_with(
            ["read_file", "run_command"]
        )
        assert comp_class.params["pre_approved_tools"] == expected

    @pytest.mark.usefixtures("mock_graph")
    @pytest.mark.parametrize(
        "permitted,expected",
        [
            # Ceiling off: every entry is kept, in order, duplicates included.
            (None, ["run_command", "read_file", "run_command"]),
            # Ceiling on: entries outside the policy are dropped, order kept.
            ({"read_file"}, ["read_file"]),
        ],
        ids=["ceiling_off", "ceiling_on"],
    )
    def test_pre_approved_tools_are_capped_by_the_ceiling_in_order(
        self, builder, mock_tools_registry, permitted, expected
    ):
        if permitted is not None:
            mock_tools_registry.pre_approvals_allowed_by_policy.side_effect = (
                lambda names: set(names) & permitted
            )

        comp_class = _ComponentClassStub(_component_stub("agent"))
        comp_config: dict[str, Any] = {
            "name": "agent",
            "type": "AgentComponent",
            "pre_approved_tools": ["run_command", "read_file", "run_command"],
        }

        with (
            _component_classes({"AgentComponent": comp_class}),
            patch(f"{_MODULE}.Router"),
        ):
            builder.build(_config(components=[comp_config]))

        assert comp_class.params["pre_approved_tools"] == expected

    @pytest.mark.usefixtures("mock_graph")
    def test_a_component_without_pre_approved_tools_is_left_alone(
        self, builder, mock_tools_registry
    ):
        """Components that declare no pre-approval list are untouched."""
        comp_class = _ComponentClassStub(_component_stub("agent"))

        with (
            _component_classes({"AgentComponent": comp_class}),
            patch(f"{_MODULE}.Router"),
        ):
            builder.build(_config())

        mock_tools_registry.ask_listed_tool_names.assert_not_called()
        assert "pre_approved_tools" not in comp_class.params

    @pytest.mark.usefixtures("mock_graph")
    @pytest.mark.parametrize(
        "toolset,tool_name,expected_call",
        [
            (None, "read_file", call(["read_file"])),
            (
                ["create_file_with_contents"],
                "read_file",
                call(["create_file_with_contents"], tool_options={}),
            ),
            (
                ["create_file_with_contents"],
                None,
                call(["create_file_with_contents"], tool_options={}),
            ),
            (None, None, call([], tool_options={})),
        ],
        ids=[
            "tool_name_without_toolset",
            "toolset_wins_over_tool_name",
            "toolset_without_tool_name",
            "neither_declared_is_an_empty_toolset",
        ],
    )
    def test_a_toolset_is_resolved_from_toolset_or_tool_name(
        self,
        builder,
        mock_tools_registry,
        toolset,
        tool_name,
        expected_call,
    ):
        """The two are alternatives rather than additive, and ``toolset`` wins.

        The shapes differ on purpose: the ``tool_name`` shorthand cannot carry
        per-tool options, so it resolves without a ``tool_options`` argument.
        """
        comp_config: dict[str, Any] = {"name": "agent", "type": "AgentComponent"}
        if toolset is not None:
            comp_config["toolset"] = toolset
        if tool_name is not None:
            comp_config["tool_name"] = tool_name

        comp_class = _ComponentClassStub(_component_stub("agent"))

        with (
            _component_classes({"AgentComponent": comp_class}),
            patch(f"{_MODULE}.Router"),
        ):
            builder.build(_config(components=[comp_config]))

        assert mock_tools_registry.toolset.call_args_list == [expected_call]
        assert comp_class.params["toolset"] is mock_tools_registry.toolset.return_value

    @pytest.mark.usefixtures("mock_graph")
    @pytest.mark.parametrize(
        "environment,mcp_names,expected_names",
        [
            ("chat", ["mcp_a", "mcp_b"], ["mcp_a", "mcp_b"]),
            ("chat-partial", ["mcp_a"], ["mcp_a"]),
            ("ambient", ["mcp_a", "mcp_b"], []),
        ],
    )
    def test_an_omitted_toolset_resolves_like_an_empty_one(
        self,
        builder,
        mock_tools_registry,
        environment,
        mcp_names,
        expected_names,
    ):
        """MCP tools join a declared toolset in chat, so an omitted one must too."""
        mock_tools_registry.mcp_tool_names.return_value = mcp_names
        resolved_calls = []

        for declared in ({}, {"toolset": []}):
            mock_tools_registry.toolset.reset_mock()
            with (
                _component_classes(
                    {"AgentComponent": _ComponentClassStub(_component_stub("agent"))}
                ),
                patch(f"{_MODULE}.Router"),
            ):
                builder.build(
                    _config(
                        environment=environment,
                        components=[
                            {"name": "agent", "type": "AgentComponent", **declared}
                        ],
                    )
                )
            resolved_calls.append(mock_tools_registry.toolset.call_args_list)

        assert resolved_calls[0] == resolved_calls[1]
        assert resolved_calls[0] == [call(expected_names, tool_options={})]

    @pytest.mark.usefixtures("mock_graph")
    def test_only_an_agent_component_gets_a_default_toolset(
        self, builder, mock_tools_registry
    ):
        comp_class = _ComponentClassStub(_component_stub("step"))

        with (
            _component_classes({"DeterministicStepComponent": comp_class}),
            patch(f"{_MODULE}.Router"),
        ):
            builder.build(
                _config(
                    flow={"entry_point": "step"},
                    components=[{"name": "step", "type": "DeterministicStepComponent"}],
                    routers=[{"from": "step", "to": "end"}],
                )
            )

        mock_tools_registry.toolset.assert_not_called()
        assert "toolset" not in comp_class.params

    @pytest.mark.usefixtures("mock_graph")
    @pytest.mark.parametrize(
        "toolset_config,expected_names,expected_options",
        [
            (["read_file", "write_file"], ["read_file", "write_file"], {}),
            (
                ["read_file", {"run_command": {"allowed": ["ls"]}}],
                ["read_file", "run_command"],
                {"run_command": {"allowed": ["ls"]}},
            ),
            # An entry with empty options contributes the name only.
            ([{"read_file": None}], ["read_file"], {}),
            # Real tool + option: proves create_file_with_contents carries
            # allowed_directories through the YAML split unchanged.
            (
                [
                    {
                        "create_file_with_contents": {
                            "allowed_directories": ["src", "docs"]
                        }
                    }
                ],
                ["create_file_with_contents"],
                {"create_file_with_contents": {"allowed_directories": ["src", "docs"]}},
            ),
        ],
    )
    def test_toolset_entries_are_split_into_names_and_options(
        self,
        builder,
        mock_tools_registry,
        toolset_config,
        expected_names,
        expected_options,
    ):
        with (
            _component_classes(
                {"AgentComponent": _ComponentClassStub(_component_stub("agent"))}
            ),
            patch(f"{_MODULE}.Router"),
        ):
            builder.build(
                _config(
                    components=[
                        {
                            "name": "agent",
                            "type": "AgentComponent",
                            "toolset": toolset_config,
                        }
                    ]
                )
            )

        mock_tools_registry.toolset.assert_called_once_with(
            expected_names, tool_options=expected_options
        )

    @pytest.mark.usefixtures("mock_graph")
    @pytest.mark.parametrize(
        "environment,mcp_names,expected_names",
        [
            ("chat", ["mcp_a", "mcp_b"], ["read_file", "mcp_a", "mcp_b"]),
            ("chat", [], ["read_file"]),
            ("chat-partial", ["mcp_a"], ["read_file", "mcp_a"]),
            ("ambient", ["mcp_a", "mcp_b"], ["read_file"]),
            ("ambient", [], ["read_file"]),
        ],
        ids=[
            "chat_with_mcp_tools",
            "chat_without_mcp_tools",
            "chat_partial_with_mcp_tools",
            "ambient_with_mcp_tools",
            "ambient_without_mcp_tools",
        ],
    )
    def test_mcp_tools_are_appended_only_for_chat_environments(
        self,
        builder,
        mock_tools_registry,
        environment,
        mcp_names,
        expected_names,
    ):
        mock_tools_registry.mcp_tool_names.return_value = mcp_names

        with (
            _component_classes(
                {"AgentComponent": _ComponentClassStub(_component_stub("agent"))}
            ),
            patch(f"{_MODULE}.Router"),
        ):
            builder.build(
                _config(
                    environment=environment,
                    components=[
                        {
                            "name": "agent",
                            "type": "AgentComponent",
                            "toolset": ["read_file"],
                        }
                    ],
                )
            )

        mock_tools_registry.toolset.assert_called_once_with(
            expected_names, tool_options={}
        )

    @pytest.mark.parametrize("environment", ["chat", "chat-partial", "ambient"])
    def test_tools_key_adds_no_automatic_mcp_tools(
        self, builder, mock_tools_registry, environment
    ):
        mock_tools_registry.select_tools.return_value = ["read_file", "list_commands"]

        params = builder._prepare_component_params(
            {
                "name": "agent",
                "type": "AgentComponent",
                "tools": [
                    {"server": "gitlab", "name": ["read_file"]},
                    {"server": "orbit", "name": ["list_commands"]},
                ],
            },
            _config(environment=environment),
        )

        mock_tools_registry.mcp_tool_names.assert_not_called()
        mock_tools_registry.select_tools.assert_called_once_with(
            [
                ToolSelector("gitlab", ["read_file"]),
                ToolSelector("orbit", ["list_commands"]),
            ]
        )
        mock_tools_registry.toolset.assert_called_once_with(
            ["read_file", "list_commands"]
        )
        assert params["toolset"] is mock_tools_registry.toolset.return_value
        assert "tools" not in params

    def test_empty_tools_list_means_no_tools_in_a_chat_flow(
        self, builder, mock_tools_registry
    ):
        mock_tools_registry.select_tools.return_value = []

        builder._prepare_component_params(
            {"name": "agent", "type": "AgentComponent", "tools": []},
            _config(environment="chat"),
        )

        mock_tools_registry.mcp_tool_names.assert_not_called()
        mock_tools_registry.toolset.assert_called_once_with([])

    def test_tools_key_replaces_the_tool_name_fallback_on_a_step(
        self, builder, mock_tools_registry
    ):
        # The step's own validator then fails the build when the selectors miss tool_name.
        mock_tools_registry.select_tools.return_value = []

        builder._prepare_component_params(
            {
                "name": "step",
                "type": "DeterministicStepComponent",
                "tool_name": "read_file",
                "tools": [{"server": "gitlab", "name": ["list_dir"]}],
            },
            _config(environment="ambient"),
        )

        mock_tools_registry.toolset.assert_called_once_with([])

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
        self, builder, mock_internal_event_client, declared
    ):
        builder._tools_registry = _governed_registry(
            privileges=list(_AGENT_PRIVILEGES), denied_tools=["read_file"]
        )

        with pytest.raises(RequiredToolBlockedByAdministratorError) as exc_info:
            builder.build(_step_config(**declared))

        assert exc_info.value.tool_names == ["read_file"]
        assert (
            exc_info.value.ui_message
            == "This flow stopped because an administrator blocked a tool it needs."
        )
        mock_internal_event_client.track_event.assert_called_once()
        tracked = mock_internal_event_client.track_event.call_args.kwargs
        assert tracked["event_name"] == EventEnum.WORKFLOW_TOOL_BLOCKED.value
        assert tracked["additional_properties"].value == "test-workflow-123"

    @pytest.mark.parametrize("denied_tools", [[], ["read_file"]])
    def test_a_step_without_the_privilege_for_its_tool_keeps_the_privilege_hint(
        self, builder, mock_internal_event_client, denied_tools
    ):
        """A deny rule on a tool the session never had is not what stops the step."""
        builder._tools_registry = _governed_registry(
            privileges=[], denied_tools=denied_tools
        )

        with pytest.raises(
            ValidationError,
            match="Grant one of these agent privileges: read_only_files.",
        ):
            builder.build(_step_config())

        mock_internal_event_client.track_event.assert_not_called()

    @pytest.mark.usefixtures("mock_graph")
    def test_a_component_whose_subagents_are_not_built_yet_is_deferred(self, builder):
        """The supervisor is declared first but must be built after its subagent."""
        build_order: list[str] = []

        def _record(name: str, component: Any) -> Callable[..., Any]:
            def factory(**_params: Any) -> Any:
                build_order.append(name)
                return component

            return factory

        supervisor = _component_stub("supervisor")
        supervisor.subagent_components = []

        config = _config(
            flow={"entry_point": "supervisor"},
            components=[
                {
                    "name": "supervisor",
                    "type": "SupervisorAgentComponent",
                    "subagents": [{"name": "agent"}],
                },
                {"name": "agent", "type": "AgentComponent"},
            ],
            routers=[{"from": "supervisor", "to": "end"}],
        )

        with (
            _component_classes(
                {
                    "SupervisorAgentComponent": _record("supervisor", supervisor),
                    "AgentComponent": _record("agent", _component_stub("agent")),
                }
            ),
            patch(f"{_MODULE}.Router"),
        ):
            builder.build(config)

        assert build_order == ["agent", "supervisor"]

    @pytest.mark.usefixtures("mock_graph")
    def test_a_malformed_subagents_entry_names_the_offending_component(self, builder):
        config = _config(
            flow={"entry_point": "supervisor"},
            components=[
                {
                    "name": "supervisor",
                    "type": "SupervisorAgentComponent",
                    "subagents": ["agent"],  # must be a dict with a "name" key
                },
            ],
            routers=[{"from": "supervisor", "to": "end"}],
        )

        with (
            _component_classes(
                {
                    "SupervisorAgentComponent": _ComponentClassStub(
                        _component_stub("supervisor")
                    )
                }
            ),
            patch(f"{_MODULE}.Router"),
        ):
            with pytest.raises(
                ValueError,
                match="Component 'supervisor' has a malformed subagents entry",
            ):
                builder.build(config)

    @pytest.mark.usefixtures("mock_graph")
    def test_subagents_consumed_by_a_supervisor_are_not_routable_components(
        self, builder
    ):
        """A consumed subagent is owned by its supervisor, so routing to it must fail.

        The ``KeyError`` is incidental: unresolved component references are bare dict
        lookups, carried over unchanged from ``Flow``. What is being pinned is that
        the name is gone from the routable pool, not the exception type. Giving those
        lookups a descriptive ``ValueError`` would be an improvement, not a regression
        against this test.
        """
        supervisor = _component_stub("supervisor")
        supervisor.subagent_components = ["agent"]

        config = _config(
            flow={"entry_point": "supervisor"},
            components=[
                {"name": "agent", "type": "AgentComponent"},
                {
                    "name": "supervisor",
                    "type": "SupervisorAgentComponent",
                    "subagents": [{"name": "agent"}],
                },
            ],
            routers=[{"from": "agent", "to": "end"}],
        )

        with (
            _component_classes(
                {
                    "AgentComponent": _ComponentClassStub(_component_stub("agent")),
                    "SupervisorAgentComponent": _ComponentClassStub(supervisor),
                }
            ),
            patch(f"{_MODULE}.Router"),
        ):
            with pytest.raises(KeyError, match="agent"):
                builder.build(config)

    @pytest.mark.usefixtures("mock_graph")
    def test_conditional_router_carries_the_tracking_params(
        self, builder, flow_type, mock_internal_event_client
    ):
        config = _config(
            components=[
                {"name": "agent", "type": "AgentComponent"},
            ],
            routers=[
                {
                    "from": "agent",
                    "condition": {
                        "input": "status",
                        "routes": {"Execution": "agent", "default_route": "end"},
                    },
                }
            ],
        )

        with (
            _component_classes(
                {"AgentComponent": _ComponentClassStub(_component_stub("agent"))}
            ),
            patch(f"{_MODULE}.Router") as mock_router_class,
        ):
            mock_router_class.return_value = _router_stub()

            builder.build(config)

        call_kwargs = mock_router_class.call_args.kwargs
        assert call_kwargs["flow_id"] == "test-workflow-123"
        assert call_kwargs["flow_type"] == flow_type
        assert call_kwargs["internal_event_client"] is mock_internal_event_client
        assert call_kwargs["input"] == "status"

    @pytest.mark.usefixtures("mock_graph")
    @pytest.mark.parametrize(
        "condition_input",
        ["status", {"from": "context:status", "optional": True}],
    )
    def test_conditional_router_accepts_a_string_or_a_mapping_input(
        self, builder, condition_input
    ):
        config = _config(
            routers=[
                {
                    "from": "agent",
                    "condition": {
                        "input": condition_input,
                        "routes": {"default_route": "end"},
                    },
                }
            ],
        )

        with (
            _component_classes(
                {"AgentComponent": _ComponentClassStub(_component_stub("agent"))}
            ),
            patch(f"{_MODULE}.Router") as mock_router_class,
        ):
            mock_router_class.return_value = _router_stub()

            builder.build(config)

        assert mock_router_class.call_args.kwargs["input"] == condition_input

    @pytest.mark.usefixtures("mock_graph")
    def test_conditional_router_rejects_any_other_input_shape(self, builder):
        config = _config(
            routers=[
                {
                    "from": "agent",
                    "condition": {
                        "input": ["status"],
                        "routes": {"default_route": "end"},
                    },
                }
            ],
        )

        with (
            _component_classes(
                {"AgentComponent": _ComponentClassStub(_component_stub("agent"))}
            ),
            patch(f"{_MODULE}.Router"),
        ):
            with pytest.raises(
                ValueError, match="Router input must be a string or a mapping"
            ):
                builder.build(config)

    @pytest.mark.usefixtures("mock_graph")
    def test_unconditional_router_is_built_without_tracking_params(self, builder):
        """A plain ``from``/``to`` router emits no routing events, so it needs none."""
        with (
            _component_classes(
                {"AgentComponent": _ComponentClassStub(_component_stub("agent"))}
            ),
            patch(f"{_MODULE}.Router") as mock_router_class,
        ):
            mock_router_class.return_value = _router_stub()

            builder.build(_config())

        call_kwargs = mock_router_class.call_args.kwargs
        assert set(call_kwargs) == {"from_component", "to_component"}

    def test_one_builder_builds_more_than_one_config(
        self, builder, mock_graph, mock_state_graph_class
    ):
        """The point of the extraction: a parent's builder can build a child's graph."""
        first = _config()
        second = _config(
            flow={"entry_point": "reviewer"},
            components=[{"name": "reviewer", "type": "AgentComponent"}],
            routers=[{"from": "reviewer", "to": "end"}],
        )

        with (
            _component_classes(
                {
                    "AgentComponent": lambda **params: _component_stub(params["name"]),
                }
            ),
            patch(f"{_MODULE}.Router"),
        ):
            builder.build(first)
            builder.build(second)

        assert mock_state_graph_class.call_count == 2
        assert [call.args[0] for call in mock_graph.set_entry_point.call_args_list] == [
            "agent_entry_node",
            "reviewer_entry_node",
        ]

    def test_derived_recursion_limit_requires_a_finished_build(self, builder):
        with pytest.raises(RuntimeError, match="requires a finished build"):
            builder.derived_recursion_limit()

    @pytest.mark.parametrize(
        "broken",
        [
            {"flow": {}},
            {
                "components": [
                    {"name": "agent", "type": "NodeComponent"},
                    {"name": "agent", "type": "NodeComponent"},
                ]
            },
        ],
        ids=["missing_entry_point", "duplicate_component_name"],
    )
    def test_a_failed_build_leaves_no_limit_to_read(self, builder, broken):
        """The old limit belongs to a graph that a failed build replaced, so it isn't served."""
        with _component_classes({"NodeComponent": _NodeComponent}):
            builder.build(
                _config(components=[{"name": "agent", "type": "NodeComponent"}])
            )
            assert builder.derived_recursion_limit()

            with pytest.raises(ValueError):
                builder.build(_config(**broken))

        with pytest.raises(RuntimeError, match="requires a finished build"):
            builder.derived_recursion_limit()

    def test_derived_recursion_limit_sums_components_and_does_not_carry_over(
        self, builder
    ):
        config = _config(
            components=[
                {"name": "agent", "type": "LoopComponent"},
                {"name": "step", "type": "NodeComponent"},
            ],
            routers=[{"from": "agent", "to": "step"}, {"from": "step", "to": "end"}],
        )

        with _component_classes(
            {"LoopComponent": _LoopComponent, "NodeComponent": _NodeComponent}
        ):
            builder.build(config)
            builder.build(config)

        assert builder.derived_recursion_limit() == 2 * 3 + 1 + END_NODE_STEPS

    def test_derived_recursion_limit_uses_the_components_graph_steps(self, builder):
        """A component that nests others counts them in its own ``graph_steps``."""
        with (
            _component_classes({"NodeComponent": _NodeComponent}),
            patch.object(_NodeComponent, "graph_steps", return_value=1234),
        ):
            builder.build(
                _config(components=[{"name": "agent", "type": "NodeComponent"}])
            )

        assert builder.derived_recursion_limit() == 1234 + END_NODE_STEPS

    @pytest.mark.asyncio
    async def test_derived_limit_is_exactly_enough_for_a_straight_flow(self, builder):
        """The limit lets a flow run its last node, and one step less does not.

        LangGraph raises when a run needs as many steps as the limit, which is why the
        derived limit carries ``END_NODE_STEPS``.
        """
        config = _config(
            components=[
                {"name": "a", "type": "NodeComponent"},
                {"name": "b", "type": "NodeComponent"},
                {"name": "c", "type": "NodeComponent"},
            ],
            flow={"entry_point": "a"},
            routers=[
                {"from": "a", "to": "b"},
                {"from": "b", "to": "c"},
                {"from": "c", "to": "end"},
            ],
        )
        with _component_classes({"NodeComponent": _NodeComponent}):
            graph = builder.build(config).compile()
        limit = builder.derived_recursion_limit()

        await graph.ainvoke({}, {"recursion_limit": limit})
        with pytest.raises(GraphRecursionError):
            await graph.ainvoke({}, {"recursion_limit": limit - 1})

    @pytest.mark.parametrize(
        "routers",
        [
            [
                {
                    "from": "a",
                    "condition": {
                        "input": "context:a.execution_result",
                        "routes": {"success": "b", "default_route": "a"},
                    },
                },
                {"from": "b", "to": "end"},
            ],
            [
                {"from": "a", "to": "b"},
                {
                    "from": "b",
                    "condition": {
                        "input": "context:b.execution_result",
                        "routes": {"success": "end", "default_route": "a"},
                    },
                },
            ],
        ],
        ids=["retry_loop", "loop_over_two_components"],
    )
    def test_a_loop_without_human_input_keeps_the_flat_limit(self, builder, routers):
        """Nothing bounds how often such a loop runs, so the derived limit cannot cover it."""
        with _component_classes({"NodeComponent": _NodeComponent}):
            builder.build(
                _config(
                    components=[
                        {"name": "a", "type": "NodeComponent"},
                        {"name": "b", "type": "NodeComponent"},
                    ],
                    flow={"entry_point": "a"},
                    routers=routers,
                )
            )

        assert builder.derived_recursion_limit() == RECURSION_LIMIT

    def test_a_loop_above_the_flat_limit_keeps_the_derived_limit(self, builder):
        with (
            _component_classes({"NodeComponent": _NodeComponent}),
            patch.object(_NodeComponent, "graph_steps", return_value=1234),
        ):
            builder.build(
                _config(
                    components=[{"name": "agent", "type": "NodeComponent"}],
                    routers=[{"from": "agent", "to": "agent"}],
                )
            )

        assert builder.derived_recursion_limit() == 1234 + END_NODE_STEPS

    def test_a_loop_through_human_input_keeps_the_derived_limit(self, builder):
        """The run pauses at human input, and a resumed run starts with a new step count."""
        human = MagicMock(spec=HumanInputComponent)
        human.name = "human"
        human.__entry_hook__.return_value = "human_entry_node"
        human.graph_steps.side_effect = lambda added_nodes: added_nodes
        human.inputs = []  # The conditional router revalidates its targets.

        with _component_classes(
            {
                "NodeComponent": _NodeComponent,
                "HumanInputComponent": _ComponentClassStub(human),
            }
        ):
            builder.build(
                _config(
                    components=[
                        {"name": "agent", "type": "NodeComponent"},
                        {"name": "human", "type": "HumanInputComponent"},
                    ],
                    routers=[
                        {"from": "agent", "to": "human"},
                        {
                            "from": "human",
                            "condition": {
                                "input": "context:human.status",
                                "routes": {"done": "end", "default_route": "agent"},
                            },
                        },
                    ],
                )
            )

        # The stub attaches no nodes, so only `agent` counts.
        assert builder.derived_recursion_limit() == 1 + END_NODE_STEPS


class _AgentStub:
    """An agent component as the builder sees it while turning on the auto mode classifier."""

    def __init__(self, **params: Any):
        self.params = params
        self.name = params["name"]
        self.require_tool_approval = params.get("require_tool_approval", False)
        self.uses_classifier = False

    def use_tool_approval_classifier(self) -> None:
        self.uses_classifier = True


class TestToolApprovalClassifier:
    """In a flow in ``AUTO_MODE_CLASSIFIER_FLOWS``, each tool-approval component uses the classifier."""

    _COMPONENTS = [
        {"name": "developer", "type": "AgentComponent", "require_tool_approval": True},
        {"name": "review", "type": "AgentComponent", "require_tool_approval": True},
        {"name": "planner", "type": "AgentComponent"},
    ]

    @pytest.fixture(name="mock_tools_registry")
    def mock_tools_registry_fixture(self) -> Mock:
        tools_registry = Mock(spec=ToolsRegistry)
        tools_registry.toolset.side_effect = lambda names, **_: list(names)
        tools_registry.mcp_tool_names.return_value = ["mcp_tool"]
        tools_registry.ask_listed_tool_names.return_value = set()
        tools_registry.pre_approvals_allowed_by_policy.side_effect = set
        return tools_registry

    @pytest.fixture(name="builder")
    def builder_fixture(self, mock_tools_registry, user) -> FlowGraphBuilder:
        return FlowGraphBuilder(
            prompt_registry=Mock(spec=BasePromptRegistry),
            schema_registry=Mock(spec=BaseResponseSchemaRegistry),
            tools_registry=mock_tools_registry,
            user=user,
            workflow_id="flow-1",
            workflow_type=GLReportingEventContext.from_workflow_definition("chat"),
            internal_event_client=Mock(spec=InternalEventsClient),
            catalog_items=CatalogItems(),
            allow_agent_to_request_user=True,
        )

    @staticmethod
    def _build(
        builder: FlowGraphBuilder,
        identity: tuple[Optional[str], Optional[str]] = (
            "developer",
            "2.1.0-interactive",
        ),
        *,
        flag_on: bool = True,
    ) -> tuple[dict[str, Any], list[_AgentStub]]:
        built: list[_AgentStub] = []

        def factory(**params: Any) -> _AgentStub:
            params.pop("_built_components", None)
            built.append(_AgentStub(**params))
            return built[-1]

        config = _config(
            flow={"entry_point": "developer"},
            components=TestToolApprovalClassifier._COMPONENTS,
            routers=[{"from": "developer", "to": "end"}],
            environment="chat",
        )
        config._config_id, config._config_version = identity
        with (
            _component_classes({"AgentComponent": factory}),
            patch(
                f"{_MODULE}.is_feature_enabled",
                side_effect=lambda flag: (
                    flag_on and flag == FeatureFlag.DUO_AUTO_MODE_CLASSIFIER
                ),
            ),
        ):
            return builder._build_components(config, Mock()), built

    def test_each_tool_approval_component_uses_the_classifier(self, builder):
        components, built = self._build(builder)

        assert [stub.name for stub in built] == ["developer", "review", "planner"]
        assert components["developer"].uses_classifier
        assert components["review"].uses_classifier
        assert not components["planner"].uses_classifier

    @pytest.mark.parametrize(
        "identity",
        [
            (None, None),
            ("developer", "2.0.0-interactive"),
            ("other_flow", "2.1.0-interactive"),
        ],
        ids=["inline_flow", "other_version", "other_flow"],
    )
    def test_a_flow_out_of_scope_doesnt_use_it(self, builder, identity):
        components, built = self._build(builder, identity)

        assert not any(component.uses_classifier for component in built)
        assert "developer" in components

    def test_the_flag_off_doesnt_use_it(self, builder):
        _, built = self._build(builder, flag_on=False)

        assert not any(component.uses_classifier for component in built)
