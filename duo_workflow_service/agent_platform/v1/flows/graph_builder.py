"""Build a LangGraph ``StateGraph`` from a flow config."""

from typing import Any, Optional

from gitlab_cloud_connector import CloudConnectorUser
from langgraph.graph import StateGraph

from ai_gateway.prompts import BasePromptRegistry
from ai_gateway.response_schemas.base import BaseResponseSchemaRegistry
from duo_workflow_service.agent_platform.constants import (
    AUTO_MODE_CLASSIFIER_FLOWS,
    END_NODE_STEPS,
    RECURSION_LIMIT,
)
from duo_workflow_service.agent_platform.core.inbox import RunInbox
from duo_workflow_service.agent_platform.utils.flow import (
    filter_pre_approvals_by_policy,
)
from duo_workflow_service.agent_platform.v1.catalog import (
    CatalogItems,
    bind_catalog_items,
)
from duo_workflow_service.agent_platform.v1.components.agent.tool_approval_classifier import (
    tool_approval_reviewer_config,
)
from duo_workflow_service.agent_platform.v1.components.base import (
    AbortComponent,
    BaseComponent,
    EndComponent,
)
from duo_workflow_service.agent_platform.v1.components.human_input import (
    HumanInputComponent,
)
from duo_workflow_service.agent_platform.v1.components.supervisor.component import (
    extract_subagent_names,
)
from duo_workflow_service.agent_platform.v1.flows.flow_config import (
    FlowConfig,
    load_component_class,
)
from duo_workflow_service.agent_platform.v1.routers import Router
from duo_workflow_service.agent_platform.v1.state import FlowState
from duo_workflow_service.components.tools_registry import ToolsRegistry
from duo_workflow_service.tools import Toolset
from lib.events import GLReportingEventContext
from lib.feature_flags.context import FeatureFlag, is_feature_enabled
from lib.internal_events.client import InternalEventsClient

__all__ = [
    "FlowGraph",
    "FlowGraphBuilder",
    "auto_mode_classifier_reviews",
    "declared_edges",
    "reachable",
]


# The graph a flow compiles to. Its runtime context is the run's inbox (see `build`), but a component's `attach` takes
# any `StateGraph`, so the context type stays open here instead of repeating `RunInbox` in every component.
FlowGraph = StateGraph[Any, Any, Any, Any]


def auto_mode_classifier_reviews(flow_config: FlowConfig) -> bool:
    """Whether the auto mode classifier reviews this flow: one in ``AUTO_MODE_CLASSIFIER_FLOWS``, with the flag on."""
    flow_identity = (flow_config.config_id, flow_config.config_version)
    return flow_identity in AUTO_MODE_CLASSIFIER_FLOWS and is_feature_enabled(
        FeatureFlag.DUO_AUTO_MODE_CLASSIFIER
    )


class FlowGraphBuilder:
    """Builds an uncompiled ``StateGraph`` from a flow config.

    Per-run dependencies (registries, workflow identity, user) are held on the
    builder; the config is an argument to ``build``. One builder can therefore
    build more than one graph.

    The builder is intentionally compile-agnostic: it returns the ``StateGraph``
    rather than a ``CompiledStateGraph``, because the caller owns the checkpointer
    decision.

    ``agent_platform/experimental/flows/base.py`` still carries its own near-copy of
    this algorithm.  It cannot adopt this builder as-is because it binds the
    experimental component, router and flow-config namespaces rather than the v1
    ones.  Converging them is tracked in
    https://gitlab.com/gitlab-org/modelops/applied-ml/code-suggestions/ai-assist/-/work_items/2759;
    until that lands, a fix made here very likely needs applying there too.  The copies
    have already drifted: this one accepts a mapping-shaped router condition input,
    that one does not.
    """

    def __init__(
        self,
        *,
        tools_registry: ToolsRegistry,
        prompt_registry: BasePromptRegistry,
        schema_registry: BaseResponseSchemaRegistry,
        workflow_id: str,
        workflow_type: GLReportingEventContext,
        user: CloudConnectorUser,
        internal_event_client: InternalEventsClient,
        catalog_items: CatalogItems,
        allow_agent_to_request_user: bool = False,
        web_search_blocked_domains: Optional[list[str]] = None,
    ):
        self._tools_registry = tools_registry
        self._flow_prompt_registry = prompt_registry
        self._flow_schema_registry = schema_registry
        self._workflow_id = workflow_id
        self._workflow_type = workflow_type
        self._user = user
        self._internal_event_client = internal_event_client
        self._allow_agent_to_request_user = allow_agent_to_request_user
        self._web_search_blocked_domains = web_search_blocked_domains or []
        # Per-run, like the tools registry: the items belong to the request, not the
        # config. `Flow.__init__` normalizes a request without items to `CatalogItems()`.
        self._catalog_items = catalog_items
        # Set by `build`, read by `derived_recursion_limit`.
        self._graph_steps = 0
        self._loops_without_human_input = False
        # True only after a `build` has finished. A build that fails halfway leaves a partial step count behind, so the
        # count can't tell `derived_recursion_limit` whether it is valid.
        self._built = False

    def build(self, flow_config: FlowConfig) -> FlowGraph:
        """Build the graph for ``flow_config``, entry point set, ready to compile."""
        self._built = False
        if flow_config.flow.entry_point is None:
            raise ValueError(
                "Can not build flow graph: entry_point is not defined in the flow config."
            )

        # The run's inbox arrives as runtime context, which a node reads to claim the messages it receives.
        graph = StateGraph(FlowState, context_schema=RunInbox)
        self._graph_steps = 0
        components = self._build_components(flow_config, graph)
        self._build_routers(flow_config, components, graph)

        entry_component = components[flow_config.flow.entry_point]
        graph.set_entry_point(entry_component.__entry_hook__())

        self._built = True
        return graph

    def derived_recursion_limit(self) -> int:
        """Return the LangGraph step limit for the graph this builder last built.

        The sum, over every attached component, of its ``graph_steps()`` for the nodes it added, plus
        ``END_NODE_STEPS``. There is no ceiling: the limit follows the budgets that the flow declares. It reads the
        real components, so a node added to a component's ``attach`` counts without a change here. Call it after
        ``build``.

        It counts one pass through each component. A loop through a ``HumanInputComponent`` fits, because the run
        pauses there and a resumed run starts with a new step count. A router loop without one can run any number of
        times, so nothing bounds it. A flow with such a loop keeps at least ``RECURSION_LIMIT``.

        Raises:
            RuntimeError: If no ``build()`` has finished on this builder.
        """
        if not self._built:
            raise RuntimeError(
                "derived_recursion_limit() requires a finished build() first."
            )

        derived = END_NODE_STEPS + self._graph_steps
        if self._loops_without_human_input:
            return max(RECURSION_LIMIT, derived)
        return derived

    def _build_components(
        self, flow_config: FlowConfig, graph: FlowGraph
    ) -> dict[str, BaseComponent]:
        components = self._seed_terminal_components(graph)

        # Returns the authored configs unchanged when no component claims an entry.
        components_config = bind_catalog_items(
            flow_config.components,
            flow_config.include,
            self._catalog_items,
            self._tools_registry,
        )

        reviewer = self._build_tool_approval_reviewer(flow_config)

        # Single-pass construction with deferred queue for components
        # that depend on other components (e.g. supervisors need subagents).
        deferred: list[dict] = []

        for comp_config in components_config:
            comp_params = self._prepare_component_params(comp_config, flow_config)

            if self._has_unresolved_dependencies(comp_config, components):
                deferred.append(comp_config)
                continue

            self._instantiate_component(
                comp_config, comp_params, components, reviewer=reviewer
            )

        # Build deferred components — their dependencies are now available
        for comp_config in deferred:
            comp_params = self._prepare_component_params(comp_config, flow_config)
            self._instantiate_component(
                comp_config, comp_params, components, reviewer=reviewer
            )

        return components

    def _prepare_component_params(
        self, comp_config: dict, flow_config: FlowConfig
    ) -> dict:
        """Prepare constructor parameters from a component config dict."""
        comp_params = {k: v for k, v in comp_config.items() if k != "type"}

        comp_params.update(
            {
                "prompt_registry": self._flow_prompt_registry,
                "schema_registry": self._flow_schema_registry,
                "flow_id": self._workflow_id,
                "flow_type": self._workflow_type,
                "user": self._user,
                "environment": flow_config.environment,
                "allow_agent_to_request_user": self._allow_agent_to_request_user,
            }
        )

        if comp_params.get("enable_web_search"):
            comp_params["web_search_blocked_domains"] = self._web_search_blocked_domains

        if "pre_approved_tools" in comp_params:
            comp_params["pre_approved_tools"] = filter_pre_approvals_by_policy(
                comp_params["pre_approved_tools"], self._tools_registry
            )

        if "toolset" in comp_params:
            comp_params["toolset"] = self._parse_toolset(
                comp_params["toolset"], flow_config
            )
        elif "tool_name" in comp_params:
            comp_params["toolset"] = self._tools_registry.toolset(
                [comp_params["tool_name"]]
            )
        elif comp_config["type"] == "AgentComponent":
            comp_params["toolset"] = self._parse_toolset([], flow_config)

        return comp_params

    def _has_unresolved_dependencies(
        self,
        comp_config: dict,
        components: dict[str, BaseComponent],
    ) -> bool:
        """Check if a component has dependencies that haven't been built yet.

        A component has unresolved dependencies when it declares ``subagents``
        and at least one of those agents has not yet been built.  This applies to
        ``SupervisorAgentComponent`` configs that include ``subagents``.
        """
        subagents = comp_config.get("subagents", [])
        if not subagents:
            return False

        try:
            subagent_names = extract_subagent_names(subagents)
        except ValueError as exc:
            comp_name = comp_config.get("name", "<unknown>")
            raise ValueError(
                f"Component '{comp_name}' has a malformed subagents entry: {exc}"
            ) from exc
        return any(name not in components for name in subagent_names)

    def _build_tool_approval_reviewer(self, flow_config: FlowConfig) -> Optional[Any]:
        """Build the auto mode classifier's reviewer, for a flow in ``AUTO_MODE_CLASSIFIER_FLOWS`` with the flag on.

        The reviewer is part of auto mode, not of the flow: it's built from ``tool_approval_reviewer_config``, is never a
        step of the flow, and holds only its read-only tools, without the session's MCP tools. ``None`` builds no
        classifier, so promoted calls go to the approval card while the flag is on.
        """
        if not auto_mode_classifier_reviews(flow_config):
            return None

        comp_config = tool_approval_reviewer_config()
        comp_params = self._prepare_component_params(comp_config, flow_config)
        # Replaces the toolset `_prepare_component_params` parsed, which adds MCP tools in a chat flow.
        comp_params["toolset"] = self._tools_registry.toolset(comp_config["toolset"])

        # `AgentComponent`, which `@inject` wraps, so it isn't an isinstance() target.
        reviewer: Any = load_component_class(comp_config["type"])(**comp_params)
        reviewer.check_tool_approval_reviewer()
        return reviewer

    def _instantiate_component(
        self,
        comp_config: dict,
        comp_params: dict,
        components: dict[str, BaseComponent],
        *,
        reviewer: Optional[Any] = None,
    ) -> None:
        """Instantiate a single component and add it to the components dict.

        The shared components dict is injected as ``_built_components`` for
        ``AgentComponent`` configs only.  That type is registered in the v1
        :class:`ComponentRegistry` as a factory which dispatches to
        :class:`SupervisorAgentComponent` when the config declares ``subagents``,
        and it needs the pool to resolve those references.  A plain
        :class:`AgentComponent` pops and discards the key.

        With ``reviewer`` set, a component that requires tool approval gets its own copy of it, for the auto mode
        classifier (see ``_build_tool_approval_reviewer``). A subagent gets it here too, before its supervisor is built.

        After the component is created, the builder inspects its
        ``subagent_components`` attribute (present on
        :class:`SupervisorAgentComponent`) and removes the consumed subagents
        from the shared dict.  This keeps the mutation explicit and owned by the
        builder rather than hidden inside the factory.
        """
        comp_name = comp_config["name"]
        comp_type = comp_config["type"]
        comp_class = load_component_class(comp_type)

        if comp_name in components:
            raise ValueError(
                f"Duplicate component name: '{comp_name}'. Component names must be unique."
            )

        # AgentComponent configs are handled by a factory that needs the shared
        # components dict to resolve subagent references (for supervisor dispatch).
        if comp_type == "AgentComponent":
            comp_params["_built_components"] = components

        component = comp_class(**comp_params)
        components[comp_name] = component

        # Every agent component class has both; other components have neither.
        use_tool_approval_reviewer = getattr(
            component, "use_tool_approval_reviewer", None
        )
        if (
            reviewer is not None
            and callable(use_tool_approval_reviewer)
            and getattr(component, "require_tool_approval", False)
        ):
            # A copy, so compiling it as one component's reviewer never touches another's.
            use_tool_approval_reviewer(reviewer.model_copy())

        # If the newly created component consumed subagents (i.e. it is a
        # SupervisorAgentComponent), remove those subagents from the shared dict
        # so they are not exposed as top-level components (entry points, routers,
        # etc.).
        if hasattr(component, "subagent_components"):
            for consumed_name in component.subagent_components:
                components.pop(consumed_name, None)

    def _build_routers(
        self,
        flow_config: FlowConfig,
        components: dict[str, BaseComponent],
        graph: FlowGraph,
    ) -> None:
        """Build and attach routers to the graph based on configuration.

        Creates routers that orders components in the flow graph.
        Supports conditional routing based on component outputs.

        Also sets ``_loops_without_human_input`` from the routers it built, so a subclass that overrides this method
        must call ``super()`` or the flow loses its ``RECURSION_LIMIT`` floor without an error.

        Args:
            flow_config: The flow config whose ``routers`` to attach
            components: Dictionary of component instances keyed by name
            graph: The StateGraph instance to attach routers to

        Example conditional router configuration:

        - from: "human_input"
            condition:
                input: "status"
                routes:
                    "Execution": "agent"
                    "default_route": "end"
        """
        routers: list[Router] = []
        for router_config in flow_config.routers:
            from_comp = components[router_config["from"]]

            if "condition" in router_config:
                to_components = {}
                for route_key, comp_name in router_config["condition"][
                    "routes"
                ].items():
                    to_components[route_key] = components[comp_name]

                # A condition input is either a plain state-path string or, like
                # component inputs, a mapping ({from: ..., optional: true}) so a
                # router can branch on a key that may be absent from the state.
                # BaseRouter parses both forms via IOKey.parse_key.
                input_field = router_config["condition"]["input"]
                if not isinstance(input_field, (str, dict)):
                    raise ValueError("Router input must be a string or a mapping.")

                router = Router(
                    from_component=from_comp,
                    input=router_config["condition"]["input"],
                    to_component=to_components,
                    flow_id=self._workflow_id,
                    flow_type=self._workflow_type,
                    internal_event_client=self._internal_event_client,
                )
            else:
                to_comp = components[router_config["to"]]
                router = Router(from_component=from_comp, to_component=to_comp)

            routers.append(router)
            # `Router.attach` calls `from_comp.attach(graph, router)`, so the node delta
            # is exactly what that component added.
            nodes_before = len(graph.nodes)
            router.attach(graph)
            added_nodes = len(graph.nodes) - nodes_before
            self._graph_steps += from_comp.graph_steps(added_nodes)

        self._loops_without_human_input = _has_loop_without_human_input(
            _edges(routers), components
        )

    def _parse_toolset(self, toolset_config: list, flow_config: FlowConfig) -> Toolset:
        """Parse toolset configuration and extract tool options.

        Supports two formats:
        1. Simple string: "tool_name"
        2. Dict with options: {"tool_name": {"option": "value"}}

        For flows with ``environment: chat``, all MCP tools connected to the
        session are automatically appended to the toolset, preserving the
        pre-Phase-1 behaviour for interactive chat assistants (e.g. Duo CLI,
        Interactive Developer, Software Development).  Flows with
        ``environment: ambient`` receive only the tools explicitly declared in
        their YAML config.

        Returns a Toolset with the appropriate tool options applied.
        """
        tool_names: list[str] = []
        tool_options: dict[str, dict[str, Any]] = {}

        for item in toolset_config:
            if isinstance(item, str):
                tool_names.append(item)
            elif isinstance(item, dict):
                for tool_name, options in item.items():
                    tool_names.append(tool_name)
                    if options:
                        tool_options[tool_name] = options

        if flow_config.should_auto_inject_mcp_tools():
            tool_names += self._tools_registry.mcp_tool_names()

        return self._tools_registry.toolset(tool_names, tool_options=tool_options)

    def _terminal_component_params(self, name: str) -> dict[str, Any]:
        """The constructor params every terminal component takes.

        Not an extension point: it exists so a subclass overriding
        ``_seed_terminal_components`` does not restate this run's identity.
        """
        return {
            "name": name,
            "flow_id": self._workflow_id,
            "flow_type": self._workflow_type,
            "user": self._user,
        }

    def _seed_terminal_components(self, graph: FlowGraph) -> dict[str, BaseComponent]:
        """Attach the terminal components no config declares, and seed the pool with them.

        A name absent from the returned pool is not routable: v1 seeds both
        ``end`` and ``abort``, so a router may target either. A subclass that
        needs a different terminal overrides this and nothing else.
        """
        end_component = EndComponent(**self._terminal_component_params("end"))
        end_component.attach(graph)

        abort_component = AbortComponent(**self._terminal_component_params("abort"))
        abort_component.attach(graph)

        return {"end": end_component, "abort": abort_component}


def declared_edges(routers: list[dict]) -> dict[str, set[str]]:
    """Return the edges that ``routers`` declare, as a map from source component name to target component names."""
    edges: dict[str, set[str]] = {}
    for router in routers:
        if "condition" in router:
            targets = set(router["condition"]["routes"].values())
        else:
            targets = {router["to"]}
        edges.setdefault(router["from"], set()).update(targets)
    return edges


def reachable(start: str, edges: dict[str, set[str]]) -> set[str]:
    """Return the component names that ``start`` reaches through ``edges``, ``start`` included.

    The loop check needs ``start`` in the result, because a router from a component to itself is a loop.
    """
    seen: set[str] = set()
    frontier = [start]
    while frontier:
        name = frontier.pop()
        if name in seen:
            continue
        seen.add(name)
        frontier.extend(edges.get(name, ()))
    return seen


def _edges(routers: list[Router]) -> dict[str, set[str]]:
    """Return the edges that the built ``routers`` declare, as source component name to target component names.

    It reads the routers that ``_build_routers`` made, so a new router form in the flow config reaches the loop check
    through the one parser that builds them. ``declared_edges`` reads the raw config for ``ChatGraphBuilder``, which
    needs the edges before any router attaches.
    """
    edges: dict[str, set[str]] = {}
    for router in routers:
        targets = (
            router.to_component.values()
            if isinstance(router.to_component, dict)
            else [router.to_component]
        )
        edges.setdefault(router.from_component.name, set()).update(
            target.name for target in targets
        )
    return edges


def _has_loop_without_human_input(
    edges: dict[str, set[str]], components: dict[str, BaseComponent]
) -> bool:
    """Return True when ``edges`` form a loop that passes through no ``HumanInputComponent``."""
    pauses = {
        name
        for name, component in components.items()
        if isinstance(component, HumanInputComponent)
    }
    unpaused = {
        source: targets - pauses
        for source, targets in edges.items()
        if source not in pauses
    }
    return any(
        source in reachable(target, unpaused)
        for source, targets in unpaused.items()
        for target in targets
    )
