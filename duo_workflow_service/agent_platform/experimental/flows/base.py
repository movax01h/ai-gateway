import json
from datetime import datetime, timezone
from enum import StrEnum
from typing import Any, Dict, NoReturn, Optional, override
from uuid import uuid4

import jsonschema
from dependency_injector.wiring import Provide, inject
from gitlab_cloud_connector import CloudConnectorUser
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.errors import GraphRecursionError
from langgraph.graph import StateGraph
from langgraph.types import Command

from ai_gateway.container import ContainerApplication
from ai_gateway.prompts import BasePromptRegistry, InMemoryPromptRegistry
from ai_gateway.response_schemas import InlineResponseSchemaRegistry
from ai_gateway.response_schemas.base import BaseResponseSchemaRegistry
from contract import contract_pb2
from duo_workflow_service.agent_platform.experimental.components.base import (
    BaseComponent,
    EndComponent,
)
from duo_workflow_service.agent_platform.experimental.components.for_each import (
    ForEachComponent,
    ForEachConfig,
)
from duo_workflow_service.agent_platform.experimental.components.supervisor.component import (
    extract_subagent_names,
)
from duo_workflow_service.agent_platform.experimental.flows.flow_config import (
    FlowConfig,
    load_component_class,
)
from duo_workflow_service.agent_platform.experimental.flows.tools_config import (
    parse_component_tools,
)
from duo_workflow_service.agent_platform.experimental.routers import Router
from duo_workflow_service.agent_platform.experimental.state import FlowState
from duo_workflow_service.agent_platform.experimental.state.base import (
    FlowEvent,
    FlowEventType,
)
from duo_workflow_service.agent_platform.utils.exceptions import (
    NotifiableAgentException,
)
from duo_workflow_service.agent_platform.utils.flow import (
    filter_pre_approvals_by_policy,
)
from duo_workflow_service.agent_platform.v1.components.base import (
    BaseComponent as V1BaseComponent,
)
from duo_workflow_service.agent_platform.v1.components.deterministic_step.validation import (
    halt_if_blocked_by_administrator,
)
from duo_workflow_service.agent_platform.v1.flows.base import (
    persist_error_to_ui_chat_log,
)
from duo_workflow_service.checkpointer.gitlab_workflow_utils import (
    WorkflowStatusEventEnum,
)
from duo_workflow_service.components.tools_registry import ToolsRegistry
from duo_workflow_service.entities.agent_user_environment import _AGENT_SKILLS_ID
from duo_workflow_service.entities.rules import build_rules, is_memory, rule_kind
from duo_workflow_service.entities.state import (
    MessageTypeEnum,
    ToolStatus,
    UiChatLog,
    WorkflowStatusEnum,
    resolve_approval_attribution,
)
from duo_workflow_service.interceptors.route import support_self_hosted_billing
from duo_workflow_service.tracking.errors import log_workflow_failure
from duo_workflow_service.workflows.abstract_workflow import (
    AbstractWorkflow,
)
from duo_workflow_service.workflows.type_definitions import AdditionalContext
from lib.events import GLReportingEventContext
from lib.feature_flags.context import FeatureFlag, is_feature_enabled
from lib.internal_events.client import InternalEventsClient

__all__ = ["Flow"]

_EXECUTOR_CONTEXT = [
    "os_information",
    "shell_information",
    "agent_user_environment",
    "user_rule",
]


class UserDecision(StrEnum):
    APPROVE = "approval"
    REJECT = "rejection"


def _for_each_enabled(config: FlowConfig) -> bool:
    """Whether a component's ``for_each`` block is acted on.

    Gated on a feature flag: declaring ``for_each`` is how a flow author asks
    for a fan-out, while the flag is how the platform decides whether it is
    ready to run one, per instance or group. With the flag off the attribute is
    ignored and the component runs once. A registry flow whose config sets
    ``requires_for_each`` cannot work that way, so it fans out regardless.
    """
    registry_requires = config.requires_for_each and config.config_id is not None
    return registry_requires or is_feature_enabled(FeatureFlag.DAP_FOR_EACH)


@support_self_hosted_billing(class_schema="flow/experimental")
class Flow(AbstractWorkflow):
    _config: FlowConfig
    _flow_prompt_registry: BasePromptRegistry
    _flow_schema_registry: BaseResponseSchemaRegistry

    # pylint: disable=dangerous-default-value
    @inject
    def __init__(
        self,
        workflow_id: str,
        workflow_metadata: Dict[str, Any],
        workflow_type: GLReportingEventContext,
        config: FlowConfig,
        mcp_tools: list[contract_pb2.McpTool] = [],
        user: Optional[CloudConnectorUser] = None,
        additional_context: Optional[list[AdditionalContext]] = None,
        approval: Optional[contract_pb2.Approval] = None,
        prompt_registry: BasePromptRegistry = Provide[
            ContainerApplication.pkg_prompts.prompt_registry
        ],
        schema_registry: BaseResponseSchemaRegistry = Provide[
            ContainerApplication.pkg_schemas.schema_registry
        ],
        internal_event_client: InternalEventsClient = Provide[
            ContainerApplication.internal_event.client
        ],
        **kwargs,
    ):
        super().__init__(
            workflow_id=workflow_id,
            workflow_metadata=workflow_metadata,
            workflow_type=workflow_type,
            mcp_tools=mcp_tools,
            user=user,
            additional_context=additional_context,
            approval=approval,
            prompt_registry=prompt_registry,
            internal_event_client=internal_event_client,
            **kwargs,
        )
        self._config = config

        self._flow_prompt_registry = InMemoryPromptRegistry(prompt_registry)
        if self._config.prompts:
            for prompt_config in self._config.prompts:
                self._flow_prompt_registry.register_prompt(
                    prompt_id=prompt_config.prompt_id,
                    prompt_data=prompt_config.to_prompt_data(),
                )

        self._flow_schema_registry = InlineResponseSchemaRegistry(schema_registry)
        if self._config.response_schemas:
            for schema_config in self._config.response_schemas:
                self._flow_schema_registry.register_schema(
                    schema_config.schema_id, schema_config.to_schema_dict()
                )

    # pylint: enable=dangerous-default-value

    @override
    def _registry_flow_id(self) -> Optional[str]:
        return self._config.config_id

    @override
    def _support_namespace_level_workflow(self) -> bool:
        return True

    @override
    def get_workflow_state(self, goal: str) -> FlowState:  # type: ignore[override]
        initial_ui_chat_log = UiChatLog(
            message_type=MessageTypeEnum.TOOL,
            content=f"Starting Flow: {goal}",
            message_id=f"tool-{uuid4()!s}",
            timestamp=datetime.now(timezone.utc).isoformat(),
            status=ToolStatus.SUCCESS,
            correlation_id=None,
            tool_info=None,
            additional_context=None,
            message_sub_type=None,
        )

        return FlowState(
            status=WorkflowStatusEnum.NOT_STARTED,
            conversation_history={},
            ui_chat_log=[initial_ui_chat_log],
            context={
                "project_id": self._project.get("id") if self._project else None,
                "project_http_url_to_repo": (
                    self._project.get("http_url_to_repo") if self._project else None
                ),
                "project_default_branch": (
                    self._project.get("default_branch") if self._project else None
                ),
                "goal": goal,
                "current_date": datetime.now().strftime("%Y-%m-%d"),
                "workflow_id": self._workflow_id,
                "session_url": self._session_url,
                "inputs": self._process_additional_context(
                    self._additional_context or []
                ),
            },
            agent_context_limits={},
        )

    def _process_additional_context(
        self, additional_context: list[AdditionalContext]
    ) -> Dict:
        processed_additional_context: Dict[str, Any] = {}
        rule_items: list[AdditionalContext] = []

        jsonschemas_by_category = self._config.input_json_schemas_by_category()
        for item in additional_context:
            if (
                item.category in _EXECUTOR_CONTEXT
            ):  # This category is passed in from the executor
                if rule_kind(item):
                    rule_items.append(item)
                if item.id == _AGENT_SKILLS_ID:
                    processed_additional_context["workspace_agent_skills"] = (
                        item.content
                    )
                elif not is_memory(item):
                    # Memory is only in `rules`, so it never joins the AGENTS.md text.
                    existing = processed_additional_context.get(item.category)
                    if existing and item.content:
                        processed_additional_context[item.category] = (
                            existing + "\n" + item.content
                        )
                    elif item.content:
                        processed_additional_context[item.category] = item.content
                continue

            if item.category not in jsonschemas_by_category.keys():
                self.log.warn(
                    f"Unknown additional context envelope {item.category} has been skipped",
                    additional_context_category=item.category,
                )
                continue
            try:
                schema = jsonschemas_by_category.get(item.category)
                if not item.content:
                    raise ValueError(
                        f"content must be specified for input '{item.category}'."
                    )

                content_object = json.loads(item.content)
                jsonschema.validate(content_object, schema)
                processed_additional_context[item.category] = content_object
            except jsonschema.ValidationError as e:
                raise ValueError(
                    f"input '{item.category}' does not match specified schema: {e}"
                )
            except json.JSONDecodeError as e:
                raise ValueError(f"Invalid JSON in input item, {e}")

        # Set on every request that carries context, so memory the user cleared is gone; see `build_rules`. A
        # request without context changes nothing, so it still resumes or retries the run as it is.
        if additional_context:
            processed_additional_context["rules"] = build_rules(rule_items)

        return processed_additional_context

    def _resume_command(self, goal: str) -> Command:
        event = FlowEvent(event_type=FlowEventType.RESPONSE, message=goal)
        if not self._approval or self._approval.WhichOneof("user_decision") is None:
            # Handle case where approval is None
            return Command(resume=event)

        match self._approval.WhichOneof("user_decision"):
            case UserDecision.APPROVE:
                event = FlowEvent(event_type=FlowEventType.APPROVE)
                source, policy_ref = resolve_approval_attribution(
                    self._approval.approval
                )
                event["approval_source"] = source
                if policy_ref is not None:
                    event["policy_ref"] = policy_ref
            case UserDecision.REJECT:
                if message := self._approval.rejection.message:
                    # Rejection with feedback. The user's message is written to
                    # `ui_chat_log` by whichever component owns the interrupt
                    # (`HumanInputComponent`'s FetchNode, `ToolApprovalFetchNode`),
                    # so it is recorded exactly once and carries that component's
                    # attribution. Emitting it here as well would duplicate it.
                    event = FlowEvent(
                        event_type=FlowEventType.MODIFY,
                        message=message,
                    )
                else:
                    event = FlowEvent(
                        event_type=FlowEventType.REJECT,
                    )
            case _:
                # This should never happen according to contract.proto
                raise ValueError(
                    f"Unexpected approval decision: {self._approval.WhichOneof('user_decision')}"
                )

        return Command(resume=event)

    @override
    async def get_graph_input(
        self, goal: str, status_event: str, checkpoint_tuple: Any
    ) -> Any:
        match status_event:
            case WorkflowStatusEventEnum.START:
                return self.get_workflow_state(goal)
            case WorkflowStatusEventEnum.RESUME:
                return self._resume_command(goal)
            case WorkflowStatusEventEnum.RETRY:
                if checkpoint_tuple is None:
                    return self.get_workflow_state(
                        goal
                    )  # no saved checkpoints from last run
                return None  # retry from last checkpoint
            case _:
                return None

    def _build_components(
        self, tools_registry: ToolsRegistry, graph: StateGraph
    ) -> dict[str, BaseComponent]:
        end_component = EndComponent(
            name="end",
            flow_id=self._workflow_id,
            flow_type=self._workflow_type,
            user=self._user,
        )
        end_component.attach(graph)

        components: dict[str, BaseComponent] = {"end": end_component}

        # Single-pass construction with deferred queue for components
        # that depend on other components (e.g. supervisors need subagents).
        deferred: list[dict] = []

        for comp_config in self._config.components:
            comp_params = self._prepare_component_params(comp_config, tools_registry)

            if self._has_unresolved_dependencies(comp_config, components):
                deferred.append(comp_config)
                continue

            self._instantiate_component(comp_config, comp_params, components)

        # Build deferred components — their dependencies are now available
        for comp_config in deferred:
            comp_params = self._prepare_component_params(comp_config, tools_registry)
            self._instantiate_component(comp_config, comp_params, components)

        return components

    def _prepare_component_params(
        self, comp_config: dict, tools_registry: ToolsRegistry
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
                "environment": self._config.environment,
            }
        )

        if comp_params.get("enable_web_search"):
            comp_params["web_search_blocked_domains"] = self._workflow_config.get(
                "web_search_denied_domains", []
            )

        if "pre_approved_tools" in comp_params:
            comp_params["pre_approved_tools"] = filter_pre_approvals_by_policy(
                comp_params["pre_approved_tools"], tools_registry
            )

        selectors = parse_component_tools(comp_params)
        if selectors is not None:
            del comp_params["tools"]
            # Unlike toolset:, tools: adds no MCP tools on its own, in every environment.
            comp_params["toolset"] = tools_registry.toolset(
                tools_registry.select_tools(selectors)
            )
        elif "toolset" in comp_params:
            comp_params["toolset"] = self._parse_toolset(
                tools_registry, comp_params["toolset"]
            )
        elif "tool_name" in comp_params:
            comp_params["toolset"] = tools_registry.toolset([comp_params["tool_name"]])

        if "tool_name" in comp_params and "toolset" in comp_params:
            halt_if_blocked_by_administrator(
                comp_params["tool_name"],
                comp_params["toolset"],
                internal_event_client=self._internal_event_client,
                flow_id=self._workflow_id,
                flow_type=self._workflow_type,
            )

        return comp_params

    def _has_unresolved_dependencies(
        self,
        comp_config: dict,
        components: dict[str, BaseComponent],
    ) -> bool:
        """Check if a component has dependencies that haven't been built yet.

        A component has unresolved dependencies when it declares ``subagents``
        and at least one of those agents has not yet been built.  This applies to
        both ``SupervisorAgentComponent`` (explicit type) and ``AgentComponent``
        configs that include ``subagents`` (resolved via the factory).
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

    def _instantiate_component(
        self,
        comp_config: dict,
        comp_params: dict,
        components: dict[str, BaseComponent],
    ) -> None:
        """Instantiate a single component and add it to the components dict.

        For ``AgentComponent`` configs the shared ``_built_components`` dict is
        injected so the factory can resolve subagent references for supervisor
        dispatch.  After the component is created, ``Flow`` inspects its
        ``subagent_components`` attribute (present on
        :class:`SupervisorAgentComponent`) and removes the consumed subagents
        from the shared dict.  This keeps the mutation explicit and owned by
        ``Flow`` rather than hidden inside the factory.
        """
        comp_name = comp_config["name"]
        comp_type = comp_config["type"]
        comp_class = load_component_class(comp_type)

        # Fan-out is a wrapper around a finished component, so its config is
        # taken out of the parameters the component is built from: no concrete
        # component type declares a ``for_each`` field, and every one of them
        # rejects a parameter it does not declare.
        for_each = comp_params.pop("for_each", None)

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

        # If the newly created component consumed subagents (i.e. it is a
        # SupervisorAgentComponent), remove those subagents from the shared dict
        # so they are not exposed as top-level components (entry points, routers,
        # etc.).  The factory reads _built_components without mutating it; Flow
        # is the explicit owner of the dict and performs the cleanup here.
        if hasattr(component, "subagent_components"):
            for consumed_name in component.subagent_components:
                components.pop(consumed_name, None)

        if for_each is not None:
            components[comp_name] = self._wrap_in_for_each(component, for_each)

    def _wrap_in_for_each(
        self, component: BaseComponent, for_each: dict
    ) -> BaseComponent:
        """Wrap a component so that its body runs once per item of a list.

        Wrapping happens once the component is fully built and ``Flow`` has
        claimed the subagents it consumed: the wrapper delegates the component
        protocol rather than every attribute, so ``subagent_components`` is
        readable on the component itself and not through the wrapper.
        """
        if not _for_each_enabled(self._config):
            self.log.warning(
                "Ignoring for_each: the feature flag is off, so the component runs once",
                component=component.name,
                feature_flag=FeatureFlag.DAP_FOR_EACH.value,
            )
            return component

        return ForEachComponent.wrapping(
            component, ForEachConfig.model_validate(for_each)
        )

    def _build_routers(
        self, components: dict[str, BaseComponent], graph: StateGraph
    ) -> None:
        """Build and attach routers to the graph based on configuration.

        Creates routers that orders components in the flow graph.
        Supports conditional routing based on component outputs.

        Args:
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
        for router_config in self._config.routers:
            from_comp = components[router_config["from"]]

            if "condition" in router_config:
                to_components: dict[
                    str | int | bool, BaseComponent | V1BaseComponent
                ] = {}
                for route_key, comp_name in router_config["condition"][
                    "routes"
                ].items():
                    to_components[route_key] = components[comp_name]

                input_field = router_config["condition"]["input"]
                if not isinstance(input_field, str):
                    raise ValueError("Router input must be a string.")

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

            router.attach(graph)

    @override
    def _compile(
        self,
        goal: str,
        tools_registry: ToolsRegistry,
        checkpointer: BaseCheckpointSaver,
    ) -> Any:
        if self._config.flow.entry_point is None:
            raise ValueError(
                "Can not compile flow: entry_point is not defined in the flow config."
            )

        graph = StateGraph(FlowState)
        components = self._build_components(tools_registry, graph)
        self._build_routers(components, graph)

        entry_component = components[self._config.flow.entry_point]
        graph.set_entry_point(entry_component.__entry_hook__())

        return graph.compile(checkpointer=checkpointer)

    def _parse_toolset(
        self, tools_registry: ToolsRegistry, toolset_config: list
    ) -> Any:
        """Parse toolset configuration and extract tool options.

        Supports two formats:
        1. Simple string: "tool_name"
        2. Dict with options: {"tool_name": {"option": "value"}}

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

        if self._config.should_auto_inject_mcp_tools():
            tool_names += tools_registry.mcp_tool_names()

        return tools_registry.toolset(tool_names, tool_options=tool_options)

    @override
    async def _handle_compile_and_run_exception(
        self,
        e: BaseException,
        compiled_graph: Any,
        graph_config: Any,
    ) -> NoReturn:
        if isinstance(e, GraphRecursionError):
            e = NotifiableAgentException(
                "The workflow reached its maximum step limit and could not complete. "
                "Please try again with a more focused goal, or break the task into smaller steps.",
                internal_detail=f"GraphRecursionError: recursion limit of {self._recursion_limit()} steps exceeded.",
            )
        await super()._handle_compile_and_run_exception(e, compiled_graph, graph_config)

    @override
    async def _handle_workflow_failure(
        self, error: BaseException, compiled_graph: Any, graph_config: Any
    ):
        log_extra: dict[str, Any] = {
            "workflow_id": self._workflow_id,
            "source": __name__,
        }
        if isinstance(error, NotifiableAgentException) and error.internal_detail:
            log_extra["internal_detail"] = error.internal_detail

        log_workflow_failure(error, extra=log_extra)

        if compiled_graph is not None:
            existing_logs = (
                list(self.checkpoint_notifier.ui_chat_log)
                if self.checkpoint_notifier
                else []
            )
            await persist_error_to_ui_chat_log(
                compiled_graph=compiled_graph,
                graph_config=graph_config,
                existing_logs=existing_logs,
                log=self.log,
                workflow_id=self._workflow_id,
                error=error,
            )
