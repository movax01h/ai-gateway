from functools import partial
from typing import (
    Annotated,
    Any,
    Callable,
    ClassVar,
    Literal,
    Optional,
    Self,
    Type,
    Union,
    override,
)

import structlog
from dependency_injector.wiring import Provide, inject
from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langgraph.constants import TAG_NOSTREAM
from langgraph.graph import StateGraph
from langgraph.graph.state import CompiledStateGraph
from pydantic import (
    BaseModel,
    Field,
    PrivateAttr,
    field_validator,
    model_validator,
)

from ai_gateway.container import ContainerApplication
from ai_gateway.prompts import BasePromptRegistry, Prompt
from ai_gateway.prompts.base import TemplateNotFoundError
from ai_gateway.prompts.model_variables import MODEL_TEMPLATE_VARIABLES
from ai_gateway.response_schemas import BaseResponseSchemaRegistry
from ai_gateway.response_schemas.registry import BaseAgentOutput
from duo_workflow_service.agent_platform.constants import (
    CHAT_PARTIAL_ENVIRONMENT,
    INTERACTIVE_ENVIRONMENTS,
    NODE_ROLE_SEPARATOR,
)
from duo_workflow_service.agent_platform.core.inbox import Address, Claimant
from duo_workflow_service.agent_platform.utils.exceptions import (
    NotifiableAgentException,
)
from duo_workflow_service.agent_platform.utils.tool_event_tracker import (
    ToolEventTracker,
)
from duo_workflow_service.agent_platform.v1.components.agent.nodes import (
    DEFAULT_SESSION_ID_KEY,
    AgentNode,
    CycleBudget,
    FinalResponseNode,
    ToolApprovalFetchNode,
    ToolApprovalRequestNode,
    ToolNode,
    WrapUpPrompt,
    approval_requests_key_for,
    approval_skip_sources_key_for,
)
from duo_workflow_service.agent_platform.v1.components.agent.nodes._recovery import (
    InterruptedCallSettler,
    is_recovering,
)
from duo_workflow_service.agent_platform.v1.components.agent.outcome import (
    SubagentOutcome,
)
from duo_workflow_service.agent_platform.v1.components.agent.tool_approval_classifier import (
    MAX_TOOL_APPROVAL_REVIEWER_CYCLES,
    READ_ONLY_REVIEWER_TOOLS,
    TOOL_APPROVAL_REVIEW_MODEL_TAGS,
    TOOL_APPROVAL_REVIEW_SCHEMA_ID,
    TOOL_APPROVAL_REVIEWER_AGENT_NAME,
    LLMReviewerBackend,
    OpenAIDecisionsBackend,
    ToolApprovalAttempt,
    ToolApprovalClassifier,
)
from duo_workflow_service.agent_platform.v1.components.agent.ui_log import (
    UILogEventsAgent,
    agent_tools_ui_log_writer_class,
)
from duo_workflow_service.agent_platform.v1.components.base import (
    BaseComponent,
    EndComponent,
    ExtraInputVariablesError,
    MissingInputVariablesError,
    RouterProtocol,
)
from duo_workflow_service.agent_platform.v1.components.prompt_reference import (
    PromptReference,
)
from duo_workflow_service.agent_platform.v1.routers.router import Router
from duo_workflow_service.agent_platform.v1.state import (
    FlowEventType,
    FlowState,
    IOKey,
    IOKeyTemplate,
    RuntimeIOKey,
)
from duo_workflow_service.agent_platform.v1.state.base import BaseIOKey
from duo_workflow_service.agent_platform.v1.ui_log import (
    UIHistory,
    default_ui_log_writer_class,
)
from duo_workflow_service.client_capabilities import is_client_capable
from duo_workflow_service.conversation.history_optimizer.builder import (
    FlowContext,
    build_history_optimizer_pipeline,
)
from duo_workflow_service.conversation.history_optimizer.pipeline import (
    HistoryOptimizerPipeline,
)
from duo_workflow_service.conversation.history_optimizer.schema import (
    CompactionConfig,
)
from duo_workflow_service.entities import WorkflowStatusEnum
from duo_workflow_service.entities.state import get_model_max_context_token_limit
from duo_workflow_service.tools.toolset import Toolset
from duo_workflow_service.tracking.tool_governance import (
    track_tool_approval_classification,
)
from lib.context import get_model_metadata
from lib.feature_flags.context import FeatureFlag, is_feature_enabled
from lib.internal_events import InternalEventsClient

log = structlog.stdlib.get_logger("agent_component")

__all__ = [
    "RUNTIME_INJECTED_VARS",
    "SUBSESSION_ID_CONTEXT_KEY",
    "AgentComponent",
    "AgentComponentBase",
    "MaxCyclesConfig",
    "RoutingError",
    "default_iteration_warning_offset",
]

# Injected at execution time by the node runner, or by the AIGW prompt layer for
# the model variables — never component inputs.
RUNTIME_INJECTED_VARS = (
    frozenset({"history", "current_date", "current_time", "current_timezone"})
    | MODEL_TEMPLATE_VARIABLES
)

# Upper bound on the default number of cycles before `max_cycles` at which the agent
# is warned that it is approaching the soft limit. Both the legacy plain-int
# `max_cycles` form (see `AgentComponentBase.resolve_max_cycles`) and
# `MaxCyclesConfig` resolve an omitted offset through
# `default_iteration_warning_offset`, which uses this for budgets of 20 or more and
# half the budget below that, never dropping below one cycle.
_DEFAULT_ITERATION_WARNING_OFFSET: int = 10


def _model_identifier(model_tags: list[str] | str | None) -> Optional[str]:
    """The GitLab identifier of the model these tags resolve to in this request, when known.

    Only reported.
    """
    metadata = get_model_metadata(model_tags)
    llm_definition = getattr(metadata, "llm_definition", None)
    return getattr(llm_definition, "gitlab_identifier", None)


def default_iteration_warning_offset(threshold: int) -> Optional[int]:
    """Offset to use when the config did not set one.

    Ten cycles out, or half the budget when that is smaller, floored at one cycle. A tight
    budget is exactly where the warning earns its keep: it tells the agent up front that it
    has very little room before tool calls are cut off, which it cannot infer otherwise.
    ``None`` only for a single-cycle budget, where there is no cycle left to warn on and the
    limit message covers it.
    """
    offset = min(_DEFAULT_ITERATION_WARNING_OFFSET, max(threshold // 2, 1))
    return offset if offset < threshold else None


# Context key under which a subagent's per-invocation subsession ID is exposed when the
# component is compiled as a standalone subgraph via ``AgentComponent.compile_as_subagent``
# (the ``SupervisorAgentComponentV2`` / native-``Send``-dispatch code path — see that
# method's docstring). Written by the supervisor's ``DelegationPrepareNode`` into the
# isolated invocation's initial state, and read back by the subagent's own nodes (via
# ``_session_id_key``) purely for UI attribution (so UiChatLog entries can be tagged with
# the subsession they belong to).
#
# Not used by ``bind_to_supervisor``-based subagents (the current, production
# ``SupervisorAgentComponent``): those get their session ID from the supervisor's own
# ``session_id_key`` argument instead, since they run as flat-attached nodes sharing the
# supervisor's state rather than as isolated invocations.
SUBSESSION_ID_CONTEXT_KEY = "__subsession_id__"


class RoutingError(Exception):
    """Exception raised when edge routers encounter unexpected conditions."""


class MaxCyclesConfig(BaseModel):
    """Configuration for the `max_cycles` soft limit, including the approaching-limit warning.

    Nested form of `max_cycles`, allowing explicit control over the iteration-warning offset in addition to the
    threshold. The plain-int form (`max_cycles: 280`) remains supported and resolves to this same behavior with the
    default `iteration_warning_offset`.

    When `iteration_warning_offset` is omitted, it resolves via `default_iteration_warning_offset`: ten cycles out,
    or half the threshold when that is smaller (a 4-cycle budget warns on cycle 2), floored at one cycle so even a
    2-cycle budget is warned. When it is explicitly set to a value `>= threshold`, this is treated as a
    deliberate misconfiguration and raises a `ValueError` — the caller should either lower it or set it to `null` to
    disable the warning.
    """

    threshold: int
    iteration_warning_offset: Optional[int] = _DEFAULT_ITERATION_WARNING_OFFSET

    @field_validator("iteration_warning_offset")
    @classmethod
    def validate_iteration_warning_offset(cls, v: Optional[int]) -> Optional[int]:
        """Validate that iteration_warning_offset is non-negative when set."""
        if v is not None and v < 0:
            raise ValueError("iteration_warning_offset must be >= 0.")
        return v

    @model_validator(mode="after")
    def resolve_or_validate_offset(self) -> Self:
        """Derive the offset when omitted, or validate it against threshold when explicitly set.

        `model_fields_set` distinguishes "not provided" (derived, mirroring the legacy plain-int form's smart
        default) from "explicitly provided" (validate strictly — the caller chose both values together, so an
        offset `>= threshold` is a clear misconfiguration worth a hard error rather than a silent no-op).
        """
        if "iteration_warning_offset" not in self.model_fields_set:
            self.iteration_warning_offset = default_iteration_warning_offset(
                self.threshold
            )
        elif (
            self.iteration_warning_offset is not None
            and self.iteration_warning_offset >= self.threshold
        ):
            raise ValueError(
                f"iteration_warning_offset ({self.iteration_warning_offset}) must be less "
                f"than threshold ({self.threshold}); set it to null to disable the warning "
                "instead."
            )
        return self


class AgentComponentBase(PromptReference, BaseComponent):
    """Shared base for agent-style components (AgentComponent, SupervisorAgentComponent).

    Holds the common field declarations, shared routing methods, and protected
    graph-wiring helpers used by all agent variants.  Subclasses must override
    ``_agent_node_router`` and ``attach`` with their own graph-topology logic.

    Do NOT use this class directly in flow configs — use AgentComponent instead.
    """

    STREAMING_ENABLED_CONFIG: ClassVar[RunnableConfig] = {}
    STREAMING_DISABLED_CONFIG: ClassVar[RunnableConfig] = {"tags": [TAG_NOSTREAM]}

    _final_answer_key: ClassVar[IOKeyTemplate] = IOKeyTemplate(
        target="context",
        subkeys=[IOKeyTemplate.COMPONENT_NAME_TEMPLATE, "final_answer"],
    )

    _cycle_count_key_template: ClassVar[IOKeyTemplate] = IOKeyTemplate(
        target="context",
        subkeys=[IOKeyTemplate.COMPONENT_NAME_TEMPLATE, "cycle_count"],
        optional=True,
    )

    _tool_approval_decision_key_template: ClassVar[IOKeyTemplate] = IOKeyTemplate(
        target="context",
        subkeys=[IOKeyTemplate.COMPONENT_NAME_TEMPLATE, "tool_approval_decision"],
        optional=True,
    )

    # The transcript the nodes append to. The settler reads it, and it is the only place a component says which key.
    _ui_chat_log_key: ClassVar[IOKey] = IOKey(target="ui_chat_log", optional=True)

    _outputs: ClassVar[tuple[IOKeyTemplate, ...]] = (
        IOKeyTemplate(
            target="conversation_history",
            subkeys=[IOKeyTemplate.COMPONENT_NAME_TEMPLATE],
        ),
        IOKeyTemplate(target="status"),
        _final_answer_key,
    )

    supported_environments: ClassVar[tuple[str, ...]] = (
        "ambient",
        "chat",
        CHAT_PARTIAL_ENVIRONMENT,
    )

    toolset: Toolset
    compaction: Union[CompactionConfig, bool] = True
    response_schema_id: Optional[str] = None
    response_schema_version: Optional[str] = None
    response_schema_tracking: bool = False
    response_schema_tracking_context: dict[str, str] = Field(default_factory=dict)
    require_tool_approval: bool = False
    pre_approved_tools: list[str] = Field(default_factory=list)
    # max_cycles counts AgentComponent cycles (2 graph-node executions each, or 4 with
    # require_tool_approval). The flow derives its recursion limit from the graph it builds,
    # where the agent's loop bound is max_iterations() (see
    # FlowGraphBuilder.derived_recursion_limit). See
    # gitlab-org/modelops/applied-ml/code-suggestions/ai-assist#2590.
    _DEFAULT_MAX_CYCLES: ClassVar[int] = 280

    max_cycles: Union[int, MaxCyclesConfig] = _DEFAULT_MAX_CYCLES
    max_wrap_up_retries: int = 3
    identical_tool_call_limit: int = 0
    # Opt-in (per flow config): bind the provider-native web-search tool so the
    # agent can look up e.g. changelogs / migration guides. Still gated at runtime
    # by the dependency_bump_web_search flag, the client's "web_search"
    # capability, and a model cleared to search natively.
    enable_web_search: bool = False
    # Group web-search denylist, set by the flow from the workflow config.
    web_search_blocked_domains: list[str] = Field(default_factory=list)

    prompt_registry: BasePromptRegistry = Provide[
        ContainerApplication.pkg_prompts.prompt_registry
    ]
    schema_registry: BaseResponseSchemaRegistry = Provide[
        ContainerApplication.pkg_schemas.schema_registry
    ]
    internal_event_client: InternalEventsClient = Provide[
        ContainerApplication.internal_event.client
    ]

    _allowed_input_targets = tuple(FlowState.__annotations__.keys())

    _response_schema: Optional[Type[BaseAgentOutput]] = PrivateAttr()
    _tool_approval_decision_key: RuntimeIOKey = PrivateAttr()
    _cycle_count_key: RuntimeIOKey = PrivateAttr()
    _max_cycles_threshold: int = PrivateAttr()
    _iteration_warning_offset: Optional[int] = PrivateAttr()
    # Set for a subagent, whose address its dispatcher makes for each run of it.
    _run_address: Optional[Callable[[FlowState], Address]] = PrivateAttr(default=None)
    # Set when compiled as the auto mode classifier's reviewer (see `compile_as_tool_approval_reviewer`), which runs
    # inside another agent's turn.
    _reviews_tool_approvals: bool = PrivateAttr(default=False)
    # Whether the auto mode classifier reviews this component's promoted calls, set only by `FlowGraphBuilder` (see
    # `use_tool_approval_classifier`). Private, so no flow config can set it.
    _uses_tool_approval_classifier: bool = PrivateAttr(default=False)

    @model_validator(mode="after")
    def initialize_tool_approval_decision_key(self) -> Self:
        """Initialize the tool approval decision key with a component-scoped default.

        Subclasses (e.g. AgentComponent) may override this key via bind_to_supervisor to use a subsession-scoped key,
        preventing race conditions when the same subagent runs in multiple subsessions in parallel.
        """
        static_key = self._tool_approval_decision_key_template.to_iokey(
            {IOKeyTemplate.COMPONENT_NAME_TEMPLATE: self.name}
        )
        self._tool_approval_decision_key = RuntimeIOKey(
            alias="tool_approval_decision",
            factory=lambda _: static_key,
        )
        return self

    @model_validator(mode="after")
    def initialize_cycle_count_key(self) -> Self:
        """Initialize the cycle count key with a component-scoped default.

        Subclasses (e.g. AgentComponent) may override this key via bind_to_supervisor to use a subsession-scoped key,
        preventing race conditions when the same subagent runs in multiple subsessions in parallel.
        """
        static_key = self._cycle_count_key_template.to_iokey(
            {IOKeyTemplate.COMPONENT_NAME_TEMPLATE: self.name}
        )
        self._cycle_count_key = RuntimeIOKey(
            alias="cycle_count", factory=lambda _: static_key
        )
        return self

    @field_validator("max_cycles")
    @classmethod
    def validate_max_cycles(
        cls, v: Union[int, MaxCyclesConfig]
    ) -> Union[int, MaxCyclesConfig]:
        """Validate that the max_cycles threshold is at least 1, for either the plain-int or nested form."""
        threshold = v.threshold if isinstance(v, MaxCyclesConfig) else v
        if threshold < 1:
            raise ValueError("max_cycles must be at least 1.")
        return v

    @model_validator(mode="after")
    def resolve_max_cycles(self) -> Self:
        """Resolve `max_cycles` (plain int or `MaxCyclesConfig`) into the threshold/offset used by `AgentNode`.

        The plain-int form warns before the threshold by default, using `default_iteration_warning_offset` so a
        small threshold (e.g. a 4-cycle budget) warns partway through, and a very tight one still warns at all. The
        nested form allows overriding or disabling it entirely (`iteration_warning_offset: null`).
        """
        if isinstance(self.max_cycles, MaxCyclesConfig):
            self._max_cycles_threshold = self.max_cycles.threshold
            self._iteration_warning_offset = self.max_cycles.iteration_warning_offset
        else:
            self._max_cycles_threshold = self.max_cycles
            self._iteration_warning_offset = default_iteration_warning_offset(
                self.max_cycles
            )
        return self

    @field_validator("max_wrap_up_retries")
    @classmethod
    def validate_max_wrap_up_retries(cls, v: int) -> int:
        """Validate that max_wrap_up_retries is at least 1."""
        if v < 1:
            raise ValueError("max_wrap_up_retries must be at least 1.")
        return v

    @field_validator("identical_tool_call_limit")
    @classmethod
    def validate_identical_tool_call_limit(cls, v: int) -> int:
        """Validate identical_tool_call_limit: 0 disables the guard, otherwise at least 3.

        The guard only trips once two executed runs returned identical results, which
        needs three repeats; 1 and 2 would be limits the guard can never reach.
        """
        if v != 0 and v < 3:
            raise ValueError(
                "identical_tool_call_limit must be 0 (disabled) or >= 3; the guard "
                "compares the results of the two previous executions."
            )
        return v

    @property
    def _cycle_budget(self) -> CycleBudget:
        """Build the ``CycleBudget`` passed to this component's ``AgentNode``.

        Shared by ``AgentComponent.attach()`` and ``SupervisorAgentComponent.attach()``
        so the mapping from the resolved max-cycles fields to ``CycleBudget`` only
        needs to be maintained in one place.
        """
        return CycleBudget(
            max_cycles=self._max_cycles_threshold,
            cycle_count_key=self._cycle_count_key,
            max_wrap_up_retries=self.max_wrap_up_retries,
            iteration_warning_offset=self._iteration_warning_offset,
        )

    @model_validator(mode="after")
    def validate_and_resolve_response_schema(self) -> Self:
        """Validate response schema params and resolve the schema.

        Supports three mutually exclusive modes, mirroring how prompts work:

        1. Registry mode: both ``response_schema_id`` and ``response_schema_version``
            are set — the schema is loaded from the shared file-based registry.
        2. Inline mode: ``response_schema_id`` is set but ``response_schema_version``
            is omitted — the schema is looked up in the flow's
            ``InlineResponseSchemaRegistry`` (keyed by ``response_schema_id``).
        3. Default text-only mode: ``response_schema_id`` is not set.

        Raises:
            ValueError: If ``response_schema_version`` is set without
                ``response_schema_id``, or if other validation constraints are
                violated.
        """
        if self.response_schema_version and not self.response_schema_id:
            raise ValueError(
                "response_schema_version requires response_schema_id to be set."
            )

        if self.response_schema_tracking and not self.response_schema_id:
            raise ValueError(
                "response_schema_tracking requires response_schema_id to be set."
            )

        if self.response_schema_id:
            response_schema = self.schema_registry.get(
                schema_id=self.response_schema_id,
                schema_version=self.response_schema_version or "",
            )
            if response_schema.tool_title in self.toolset:
                raise ValueError(
                    f"Response schema tool title '{response_schema.tool_title}' "
                    f"collides with existing tool: '{response_schema.tool_title}'"
                )
        else:
            response_schema = None

        self._response_schema = response_schema
        return self

    _RUNTIME_INJECTED_VARS: ClassVar[frozenset[str]] = (
        RUNTIME_INJECTED_VARS
        | frozenset({"web_search_supported", "web_search_enabled"})
        # Passed only by AgentComponent.attach via prompt_template_inputs; supervisor
        # subclasses don't supply it.
        | frozenset({"tools_enabled"})
    )

    @model_validator(mode="after")
    def validate_prompt_variable_coverage(self) -> Self:
        """Validate that inputs cover all Jinja2 variables in the prompt template.

        Raises:
            MissingInputVariablesError: If the component is missing variables required by the template.
            ExtraInputVariablesError: If the component provides variables not present in the template.
        """
        try:
            required = self.prompt_registry.get_required_variables(
                self.prompt_id, self.prompt_version
            )
        except TemplateNotFoundError:
            return self

        required -= self._RUNTIME_INJECTED_VARS
        provided = {inp.template_variable_name for inp in self.inputs}

        # Note: Currently `get_required_variables` returns optional variables as well
        # e.g. `{% if context %}{{ context }}{% endif %}`
        optional_component_inputs = {
            inp.template_variable_name for inp in self.inputs if inp.optional
        }
        required -= optional_component_inputs
        # We need to remove optional inputs from provided as well to not trigger
        # an ExtraInputVariablesError
        provided -= optional_component_inputs

        if missing := required - provided:
            raise MissingInputVariablesError(
                f"Component '{self.name}' (prompt '{self.prompt_id}'): "
                f"missing input variables: {sorted(missing)}"
            )
        if self.strict_validation:
            if extra := provided - required:
                raise ExtraInputVariablesError(
                    f"Component '{self.name}' (prompt '{self.prompt_id}'): "
                    f"extra input variables not present in template: {sorted(extra)}"
                )
        return self

    def _build_interrupted_call_settler(
        self,
        *,
        conversation_history_key: RuntimeIOKey,
        session_id_key: BaseIOKey,
    ) -> InterruptedCallSettler:
        """Build the settler this component's agent and tool nodes share, with the keys this component owns.

        It logs into the history of whichever node asks, so the cards follow the events that node's flow enables.

        Args:
            conversation_history_key: The history whose last message holds the open calls.
            session_id_key: The active subsession, which each card is stamped with.
        """
        return InterruptedCallSettler(
            toolset=self.toolset,
            conversation_history_key=conversation_history_key,
            session_id_key=session_id_key,
            ui_chat_log_key=self._ui_chat_log_key,
        )

    @property
    def _default_conversation_history_key(self) -> RuntimeIOKey:
        """Return a ``RuntimeIOKey`` for this component's conversation history.

        The key is static (component-scoped) and does not depend on runtime state,
        but is wrapped in a ``RuntimeIOKey`` so it can be passed uniformly to nodes
        that accept ``RuntimeIOKey`` for their conversation-history parameter.

        Returns:
            A ``RuntimeIOKey`` wrapping the static ``IOKey`` for this component's
            conversation history slot.
        """
        static_key = IOKey(
            target="conversation_history",
            subkeys=[self.name],
            optional=True,
        )
        return RuntimeIOKey(alias="conversation_history", factory=lambda _: static_key)

    def _agent_node_invoke_config(self) -> RunnableConfig:
        """Return the ``RunnableConfig`` to pass to every ``AgentNode`` ``ainvoke`` call.

        Subclasses must override this method to express their own streaming policy
        in terms of their own typed ``ui_log_events`` enum.

        Return ``STREAMING_ENABLED_CONFIG`` to allow LLM chunks to stream to the
        UI, or ``STREAMING_DISABLED_CONFIG`` to suppress them.  The AgentNode LLM
        call produces tokens that may become either a final answer or mid-loop
        reasoning — these cannot be distinguished at chunk time, so the decision
        must be all-or-nothing at the node level.
        """
        raise NotImplementedError

    def _build_optimizer_pipeline(self) -> HistoryOptimizerPipeline:
        """Build the history-optimizer pipeline for this component's AgentNode."""
        return build_history_optimizer_pipeline(
            compaction=self.compaction,
            flow_context=FlowContext(
                flow_id=self.flow_id,
                flow_type=self.flow_type.value,
                user=self.user,
            ),
            agent_name=self.name,
            prompt_registry=self.prompt_registry,
            internal_events_client=self.internal_event_client,
        )

    def _web_search_enabled(self) -> bool:
        """Whether this build offers the provider-native web search (`enable_web_search`).

        Requires the per-flow opt-in, the flow's kill switch (`dependency_bump_web_search`) and the
        client's `web_search` capability. Binding drops the offer for models that can't search
        natively or whose provider isn't cleared for it (`web_search_policy`).
        """
        return (
            self.enable_web_search
            and is_feature_enabled(FeatureFlag.DEPENDENCY_BUMP_WEB_SEARCH)
            and is_client_capable("web_search")
        )

    def _tools_enabled(self, prompt: Prompt) -> dict[str, bool]:
        """Map of optional tool/capability -> active, exposed to the prompt template.

        The keys are not computed the same way: `web_search` is what binding gave `prompt` (the
        provider's own search or the fallback tool), `run_command` is toolset membership.
        """
        return {
            "web_search": prompt.binds_web_search,
            # Presence is the whole answer: `run_command` reaches the toolset only if the
            # `run_commands` privilege was granted and no tool policy denied it. Checked
            # by name because RunCommand and ShellCommand both register under it.
            "run_command": "run_command" in self.toolset,
        }

    def _build_prompt(
        self,
        tools: list,
        tool_choice: str,
        track_event: bool = True,
        web_search: bool = True,
    ) -> Prompt:
        """Build the agent prompt with the given tool list and tool choice."""
        model_metadata = get_model_metadata(self.model_tags)
        extra_params: dict[str, Any] = {}
        if web_search and self._web_search_enabled():
            options = (
                {"blocked_domains": self.web_search_blocked_domains}
                if self.web_search_blocked_domains
                else {}
            )
            extra_params["bind_tools_params"] = {"web_search_options": options}
        return self.prompt_registry.get_on_behalf(
            self.user,
            self.prompt_id,
            self.prompt_version,
            model_metadata=model_metadata,
            tools=tools,
            tool_choice=tool_choice,
            is_graph_node=True,
            track_event=track_event,
            internal_event_extra={
                "agent_name": self.name,
                "workflow_id": self.flow_id,
                "workflow_type": self.flow_type.value,
            },
            **extra_params,
        )

    def __entry_hook__(self) -> Annotated[str, "Entry node name"]:
        return f"{self.name}{NODE_ROLE_SEPARATOR}agent"

    def _recovery_route(
        self, state: FlowState, role: str, *, subagent: Optional[bool] = None
    ) -> Optional[str]:
        """Return the node a recovering turn goes to instead, or ``None`` when the router should route as usual.

        A router calls this first, so what it does after is only what a normal turn needs, and this is the one place
        that says where a recovery goes instead.

        Args:
            state: The flow state the router runs on.
            role: The role of the node to go to, as in ``<component name>#<role>``.
            subagent: Whether the redirect applies only to a component that runs as a subagent (True), only to one that
                doesn't (False), or to both (the default).

        Returns:
            The name of the node to go to, or ``None`` while the turn is not being recovered or the redirect doesn't
            apply to this component.
        """
        if is_recovering(state) and subagent in (None, self._is_subagent()):
            return f"{self.name}{NODE_ROLE_SEPARATOR}{role}"
        return None

    def _tool_approval_request_router(
        self,
        state: FlowState,
        conversation_history_key: Optional[RuntimeIOKey] = None,
    ) -> str:
        """Route from tool approval request node.

        Routes to:
            - fetch: If approval is required (status=TOOL_CALL_APPROVAL_REQUIRED)
            - agent: If the request node already answered the batch (status=EXECUTION and the history ends with a
                ``ToolMessage``): an invalid batch, or one the auto mode classifier denied
            - tools: If all tools pre-approved (status=EXECUTION)
            - agent: If the turn is being recovered (status=RECOVERY): the node asked for nothing, and the agent
                closes the interrupted calls. It doesn't go through the tool node, which would only add a checkpoint:
                the agent settles the cards of the calls the turn left open itself (see ``InterruptedCallSettler``),
                the way the tool node does when the turn is stopped there.

        Raises:
            RoutingError: If status is none of those.
        """
        if (redirect := self._recovery_route(state, "agent")) is not None:
            return redirect

        status = IOKey(target="status").value_from_state(state)

        if status == WorkflowStatusEnum.TOOL_CALL_APPROVAL_REQUIRED:
            return f"{self.name}{NODE_ROLE_SEPARATOR}tool_approval_fetch"
        if status == WorkflowStatusEnum.EXECUTION:
            if conversation_history_key is not None:
                history = (
                    conversation_history_key.to_iokey(state).value_from_state(state)
                    or []
                )
                if history and isinstance(history[-1], ToolMessage):
                    return f"{self.name}{NODE_ROLE_SEPARATOR}agent"
            return f"{self.name}{NODE_ROLE_SEPARATOR}tools"
        raise RoutingError(f"Unexpected approval status: {status}")

    def _tool_approval_fetch_router(self, state: FlowState) -> str:
        """Route from tool approval fetch node.

        Routes to:
            - tools: If approval was granted (decision=APPROVE)
            - agent: If approval was rejected (decision=REJECT or MODIFY)
        """
        approval_decision_iokey = self._tool_approval_decision_key.to_iokey(state)

        decision = approval_decision_iokey.value_from_state(state)

        if not decision:
            raise RoutingError(f"No approval decision found in state for {self.name}")

        if decision == FlowEventType.APPROVE:
            return f"{self.name}{NODE_ROLE_SEPARATOR}tools"
        if decision in [FlowEventType.REJECT, FlowEventType.MODIFY]:
            return f"{self.name}{NODE_ROLE_SEPARATOR}agent"

        raise RoutingError(f"Unexpected approval decision: {decision}")

    def _final_response_router(
        self, outgoing_router: RouterProtocol, state: FlowState
    ) -> str:
        """Route out of the final response node.

        While the turn is being recovered, a top-level agent goes back to its agent node instead. A turn that stopped
        right before its final response has nothing left to do but finish, and finishing would end the turn with the
        message that recovers it unread. A subagent goes on to its supervisor, which reads it.
        """
        if (
            redirect := self._recovery_route(state, "agent", subagent=False)
        ) is not None:
            return redirect
        return outgoing_router.route(state)

    def _inbox_address(self, state: FlowState) -> Address:
        """Where this component claims from the run's inbox: its own name, or the run its dispatcher started."""
        if self._run_address is not None:
            return self._run_address(state)
        return Address.of(self.name)

    def _is_subagent(self) -> bool:
        """Whether a supervisor bound or compiled this component to run as its subagent.

        Known once the supervisor has done so, which is before ``attach``.
        """
        return self._run_address is not None

    def _accepts_unaddressed(self) -> bool:
        """Whether this component takes inbox messages that name no recipient.

        A subagent never does, and neither does a tool approval reviewer: it runs inside the calling agent's turn, so a
        message the user sends meanwhile is for that agent.
        """
        return not self._is_subagent() and not self._reviews_tool_approvals

    def _claimant(self, state: FlowState) -> Claimant:
        """Which inbox messages this component's agent takes."""
        return Claimant(
            recipient=self._inbox_address(state),
            accepts_unaddressed=self._accepts_unaddressed(),
        )

    def _attach_tool_approval_nodes(
        self,
        graph: StateGraph,
        conversation_history_key: RuntimeIOKey,
        session_id_key: BaseIOKey,
        tracker: ToolEventTracker,
    ) -> None:
        """Add tool approval nodes and edges to the graph when ``require_tool_approval`` is True.

        Creates ``ToolApprovalRequestNode`` and ``ToolApprovalFetchNode``, registers
        them in the graph, and wires their conditional edges using the shared router
        methods defined on this base class.

        This is a no-op when ``require_tool_approval`` is False, so callers can
        call it unconditionally.

        Args:
            graph: The LangGraph ``StateGraph`` being assembled.
            conversation_history_key: ``RuntimeIOKey`` resolving this component's
                conversation-history slot at runtime.
            session_id_key: ``IOKey`` resolving the active subsession ID, so the
                prompt is attributed to the subagent that raised it.
            tracker: Tool event tracker shared with the component's other nodes.
        """
        if not self.require_tool_approval:
            return

        approval_requests_key = approval_requests_key_for(
            self._tool_approval_decision_key
        )
        approval_skip_sources_key = approval_skip_sources_key_for(
            self._tool_approval_decision_key
        )

        # The two halts answer different questions, so they use different signals.
        # Denied-tool: is a human present to see a "blocked, continuing" result?
        # That tracks the environment. Approval: can this session actually answer a
        # prompt? That is `allow_agent_to_request_user`, not the environment -- a
        # chat session told it cannot ask the user would otherwise look interactive
        # and park on an approval nobody can give.
        non_interactive = self.environment not in INTERACTIVE_ENVIRONMENTS

        classifier = self._build_tool_approval_classifier()

        node_tool_approval_request = ToolApprovalRequestNode(
            name=f"{self.name}{NODE_ROLE_SEPARATOR}tool_approval_request",
            conversation_history_key=conversation_history_key,
            toolset=self.toolset,
            pre_approved_tools=self.pre_approved_tools,
            status_key=RuntimeIOKey(
                alias="status",
                factory=lambda _: IOKey(target="status"),
            ),
            # Event is fixed, not from `ui_log_events`: the flow blocks on this
            # prompt, so a config omitting it would hang. Clients key
            # approve/reject off `request`.
            ui_history=UIHistory(
                events=[UILogEventsAgent.ON_TOOL_APPROVAL_REQUEST],
                writer_class=default_ui_log_writer_class(
                    events_class=UILogEventsAgent,
                    ui_role_as="request",
                    component_name=self.name,
                ),
            ),
            session_id_key=session_id_key,
            tracker=tracker,
            approval_requests_key=approval_requests_key,
            approval_skip_sources_key=approval_skip_sources_key,
            halt_on_denied_tool=non_interactive,
            halt_on_unanswerable_approval=not self.allow_agent_to_request_user,
            classifier=classifier,
            component_name=self.name,
            goal_key=self._goal_input_key(),
            # Fixed, not from `ui_log_events`, like the approval events: a denial resolves
            # a call the user was shown as pending, so it must always be reported.
            denial_ui_history=(
                UIHistory(
                    events=[UILogEventsAgent.ON_TOOL_EXECUTION_FAILED],
                    writer_class=default_ui_log_writer_class(
                        events_class=UILogEventsAgent,
                        ui_role_as="tool",
                        component_name=self.name,
                    ),
                )
                if classifier is not None
                else None
            ),
            promoted_calls_need_review=not self._reviews_tool_approvals,
        )

        node_tool_approval_fetch = ToolApprovalFetchNode(
            name=f"{self.name}{NODE_ROLE_SEPARATOR}tool_approval_fetch",
            conversation_history_key=conversation_history_key,
            status_key=RuntimeIOKey(
                alias="status",
                factory=lambda _: IOKey(target="status"),
            ),
            approval_decision_key=self._tool_approval_decision_key,
            # Event is fixed, not from `ui_log_events`, for the same reason as
            # the request node above: the pair is enabled by
            # `require_tool_approval`, so a config omitting it would drop the
            # user's own feedback from the session view.
            ui_history=UIHistory(
                events=[UILogEventsAgent.ON_TOOL_APPROVAL_FEEDBACK],
                writer_class=default_ui_log_writer_class(
                    events_class=UILogEventsAgent,
                    ui_role_as="user",
                    component_name=self.name,
                    # The user's own message reports no outcome, matching the
                    # entry `HumanInputComponent` writes for the same reply.
                    success_status=None,
                ),
            ),
            session_id_key=session_id_key,
            tracker=tracker,
            approval_requests_key=approval_requests_key,
            approval_skip_sources_key=approval_skip_sources_key,
            toolset=self.toolset,
            pre_approved_tools=self.pre_approved_tools,
            address=self._inbox_address,
        )

        graph.add_node(node_tool_approval_request.name, node_tool_approval_request.run)
        graph.add_node(node_tool_approval_fetch.name, node_tool_approval_fetch.run)

        # Conditional edge from request: goes to fetch if approval needed, agent if the node answered the batch,
        # tools if all pre-approved
        def route_tool_approval_request(state: FlowState) -> str:
            return self._tool_approval_request_router(state, conversation_history_key)

        graph.add_conditional_edges(
            node_tool_approval_request.name,
            route_tool_approval_request,
        )
        # Conditional edge from fetch: goes to tools if approved, agent if rejected
        graph.add_conditional_edges(
            node_tool_approval_fetch.name,
            self._tool_approval_fetch_router,
        )

    @override
    def max_iterations(self) -> int:
        """Return the cycle budget: the agent loops from ``tools`` back to ``agent``.

        Reads the resolved threshold, so the plain-int and ``MaxCyclesConfig`` forms need no special case. The
        builder counts the nodes, so ``require_tool_approval`` adds its nodes without a change here. The
        supervisors also override ``graph_steps`` to count the subagents that they run.
        """
        return self._max_cycles_threshold

    def use_tool_approval_classifier(self) -> None:
        """Review this component's promoted tool calls with the auto mode classifier.

        ``FlowGraphBuilder`` calls this for every component with ``require_tool_approval`` in the flows in
        ``AUTO_MODE_CLASSIFIER_FLOWS``, while ``duo_auto_mode_classifier`` is on. The classifier asks the
        ``openai_decisions`` backend first, then the ``llm`` backend when that reaches no verdict.

        Raises:
            ValueError: If this component doesn't require tool approval, since the classifier runs inside its tool
                approval nodes.
        """
        if not self.require_tool_approval:
            raise ValueError(
                f"Component '{self.name}' doesn't require tool approval, so it has no promoted calls to review."
            )
        self._uses_tool_approval_classifier = True

    def _build_tool_approval_classifier(self) -> Optional[ToolApprovalClassifier]:
        """Build the auto mode classifier, when ``FlowGraphBuilder`` turned it on for this component.

        The backends use their module defaults: auto mode owns those settings, not the flow config.
        """
        if not self._uses_tool_approval_classifier:
            return None

        internal_event_extra = {
            "agent_name": self.name,
            "workflow_id": self.flow_id,
            "workflow_type": self.flow_type.value,
        }
        decisions = OpenAIDecisionsBackend(
            prompt_registry=self.prompt_registry,
            user=self.user,
            internal_event_extra=internal_event_extra,
        )
        llm = LLMReviewerBackend(
            prompt_registry=self.prompt_registry,
            schema_registry=self.schema_registry,
            user=self.user,
            internal_event_extra={
                **internal_event_extra,
                "agent_name": TOOL_APPROVAL_REVIEWER_AGENT_NAME,
            },
            model=_model_identifier(TOOL_APPROVAL_REVIEW_MODEL_TAGS),
        )
        return ToolApprovalClassifier(
            decisions, fallback=llm, recorder=self._track_tool_approval_attempt
        )

    def _track_tool_approval_attempt(self, attempt: ToolApprovalAttempt) -> None:
        track_tool_approval_classification(
            self.internal_event_client,
            flow_type=self.flow_type.value,
            flow_id=self.flow_id,
            tool_name=attempt.tool_name,
            backend=str(attempt.backend),
            model=attempt.model,
            outcome=attempt.outcome.value,
            latency_ms=attempt.latency_ms,
            fallback=attempt.fallback,
        )

    def _goal_input_key(self) -> BaseIOKey:
        """The key this component reads its goal from: a subagent bound to a supervisor reads its delegation prompt."""
        for input_key in self.inputs:
            if getattr(input_key, "template_variable_name", None) == "goal":
                return input_key
        return IOKey(target="context", subkeys=["goal"], optional=True)

    def _agent_node_router(self, state: FlowState) -> str:
        raise NotImplementedError

    def attach(self, graph: StateGraph, router: RouterProtocol) -> None:
        raise NotImplementedError


@inject
class AgentComponent(AgentComponentBase):
    """AgentComponent for use in flow configs.

    Provides the standard single-agent ReAct loop (agent ↔ tools, final_response) with dependency injection applied.

    Can be used standalone or bound to a SupervisorAgentComponent via bind_to_supervisor.
    When bound to a supervisor:
    - The description field becomes required (used by supervisor's delegate_task tool)
    - The component uses supervisor-provided key factories for conversation history and output
    - Output keys are resolved at runtime based on the active subsession

    When used standalone:
    - The description field is optional
    - Uses default key factories that resolve to component-scoped keys
    - Output keys are static and component-scoped
    """

    description: Optional[str] = None
    ui_log_events: list[UILogEventsAgent] = Field(default_factory=list)
    ui_role_as: Literal["agent", "tool"] = "agent"

    # What the chat surface shows on every turn: the answer, the reasoning that
    # precedes tool calls, and the tool cards. Both LLM output events are here so
    # ``_agent_node_invoke_config`` streams tokens for a component on this floor.
    CHAT_PARTIAL_UI_LOG_EVENTS: ClassVar[tuple[UILogEventsAgent, ...]] = (
        UILogEventsAgent.ON_AGENT_FINAL_ANSWER,
        UILogEventsAgent.ON_AGENT_REASONING,
        UILogEventsAgent.ON_TOOL_EXECUTION_SUCCESS,
        UILogEventsAgent.ON_TOOL_EXECUTION_FAILED,
    )

    _allowed_input_targets = tuple(FlowState.__annotations__.keys())

    @model_validator(mode="after")
    def apply_chat_partial_defaults(self) -> Self:
        """Fill the defaults the chat surface guarantees when the environment is ``chat-partial``.

        ``model_fields_set`` tells a declared value from an omitted one, so a
        declared value wins, including an empty ``ui_log_events``.
        ``pre_approved_tools`` is not applied on this surface (ai-assist#2744),
        so a declared list is cleared.
        """
        if self.environment != CHAT_PARTIAL_ENVIRONMENT:
            return self

        if "ui_log_events" not in self.model_fields_set:
            self.ui_log_events = list(self.CHAT_PARTIAL_UI_LOG_EVENTS)

        if "require_tool_approval" not in self.model_fields_set:
            self.require_tool_approval = True

        if self.pre_approved_tools:
            log.info(
                "Ignoring pre_approved_tools on a chat-partial component; the chat surface does not apply it",
                component=self.name,
                pre_approved_tools=self.pre_approved_tools,
            )
            self.pre_approved_tools = []

        return self

    @override
    def _agent_node_invoke_config(self) -> RunnableConfig:
        """Return TAG_NOSTREAM config unless both LLM output event types are declared.

        Both ON_AGENT_FINAL_ANSWER and ON_AGENT_REASONING must be present because AgentNode tokens may become either —
        they are indistinguishable at chunk time.
        """
        if (
            UILogEventsAgent.ON_AGENT_FINAL_ANSWER in self.ui_log_events
            and UILogEventsAgent.ON_AGENT_REASONING in self.ui_log_events
        ):
            return self.STREAMING_ENABLED_CONFIG
        return self.STREAMING_DISABLED_CONFIG

    # Private attributes for key instances with default values.
    # Overridden by bind_to_supervisor when used as a subagent.
    _conversation_history_key: RuntimeIOKey = PrivateAttr()
    _trim_ui_chat_log: bool = PrivateAttr(default=True)
    _output_key: RuntimeIOKey = PrivateAttr()
    _session_id_key: BaseIOKey = PrivateAttr()
    _tool_approval_decision_key: RuntimeIOKey = PrivateAttr()
    _is_bound_to_supervisor: bool = PrivateAttr(default=False)
    # Where this component writes how a delegation ended, next to its final answer. Set by bind_to_supervisor.
    _outcome_key: Optional[RuntimeIOKey] = PrivateAttr(default=None)
    # The prompt the component's agent runs with, known once the component is attached.
    _attached_prompt: Optional[Prompt] = PrivateAttr(default=None)

    @model_validator(mode="after")
    def initialize_key_factories(self) -> Self:
        """Initialize RuntimeIOKey instances with default values for standalone use.

        These defaults are overridden by bind_to_supervisor when the component is used as a subagent.
        """
        # Default conversation history key uses component-scoped static key
        self._conversation_history_key = self._default_conversation_history_key

        # Default output key resolves to a static component-scoped final_answer key
        static_output_key = self._final_answer_key.to_iokey(
            {IOKeyTemplate.COMPONENT_NAME_TEMPLATE: self.name}
        )
        self._output_key = RuntimeIOKey(
            alias="final_answer",
            factory=lambda _: static_output_key,
        )

        self._session_id_key = DEFAULT_SESSION_ID_KEY

        return self

    @override
    def _is_subagent(self) -> bool:
        # Bound to a supervisor that flattens it into its own graph, or compiled for one that dispatches it.
        return super()._is_subagent() or self._is_bound_to_supervisor

    def bind_to_supervisor(
        self,
        *,
        conversation_history_key: RuntimeIOKey,
        output_key: RuntimeIOKey,
        goal_key: RuntimeIOKey,
        session_id_key: BaseIOKey = DEFAULT_SESSION_ID_KEY,
        tool_approval_decision_key: RuntimeIOKey,
        cycle_count_key: RuntimeIOKey,
        outcome_key: Optional[RuntimeIOKey] = None,
    ) -> None:
        """Bind this agent to a supervisor.

        Must be called before ``attach`` when using this component as a subagent.
        The supervisor passes subsession-scoped key instances so the agent never
        needs to scan state to discover which supervisor owns it or what the
        active subsession ID is.

        When bound to a supervisor, the description field must be set.

        Args:
            conversation_history_key: ``RuntimeIOKey`` that resolves the
                subsession-scoped conversation-history key at runtime.
            output_key: ``RuntimeIOKey`` that resolves the subsession-scoped
                final_answer key at runtime.
            goal_key: ``RuntimeIOKey`` that resolves the subsession-scoped goal
                key at runtime.  The resolved IOKey replaces the static
                ``context:goal`` input so the subagent reads the delegation
                prompt written by ``DelegationNode`` rather than the shared
                flow goal.
            session_id_key: ``IOKey`` resolving the active subsession ID, so
                entries from this component's nodes are attributed to it.
            tool_approval_decision_key: ``RuntimeIOKey`` that resolves the
                subsession-scoped tool approval decision key at runtime.  The
                tool approval decision is stored under a subsession-scoped key,
                preventing race conditions when the same subagent runs in
                multiple subsessions in parallel.
            cycle_count_key: ``RuntimeIOKey`` that resolves the subsession-scoped
                cycle count key at runtime. The cycle count key is stored under a
                subsession-scoped key, preventing race conditions when the same
                subagent runs in multiple subsessions in parallel.
            outcome_key: ``RuntimeIOKey`` that resolves where this component
                writes how the active subsession's delegation ended, next to
                its final answer. Its agent reads it to tell that a delegation
                starts. With nothing to claim then, it reads a new
                subsession's task from its goal and fails any other delegation
                as undelivered. ``None`` for a supervisor that reads none.

        Raises:
            ValueError: If description is not set when binding to supervisor.
        """
        if not self.description:
            raise ValueError(
                f"AgentComponent '{self.name}' must have a description when bound to a supervisor."
            )
        self._conversation_history_key = conversation_history_key
        self._output_key = output_key
        self._session_id_key = session_id_key
        self._tool_approval_decision_key = tool_approval_decision_key
        self._cycle_count_key = cycle_count_key
        self._outcome_key = outcome_key
        self._is_bound_to_supervisor = True

        # Ensure subagent does not read shared `context:goal` directly
        self.inputs = [
            inp
            for inp in self.inputs
            if inp.template_variable_name != goal_key.template_variable_name
        ]
        self.inputs.append(goal_key)

    def renders_messages(self) -> bool:
        """Whether this component's agent renders messages through its prompt's ``message`` block.

        A supervisor asks when it delegates, to send the delegation as a message to a subagent that renders one. It's
        read then and not when the component is attached, because a dry-run compile attaches a prompt that is never
        invoked and has no blocks to ask about.
        """
        return (
            self._attached_prompt is not None
            and self._attached_prompt.message_tpl is not None
        )

    def compile_as_subagent(
        self, address: Callable[[FlowState], Address]
    ) -> CompiledStateGraph:
        """Compile this component's ReAct loop as an independent, standalone subgraph.

        Alternative to ``bind_to_supervisor``, used by
        ``SupervisorAgentComponentV2`` (see
        ``duo_workflow_service.agent_platform.v1.components.supervisor_v2``) to
        run subagents as isolated units of async execution (``await
        compiled.ainvoke(state, config=config)``, see
        ``supervisor_v2.nodes.subagent_dispatch_node.SubagentDispatchNode``),
        one such invocation per concurrently dispatched native ``Send`` task,
        so that multiple delegations in a single turn run truly concurrently
        under LangGraph's own Pregel scheduler instead of being flattened into
        the supervisor's own graph (which, via ``bind_to_supervisor``, only
        supports one "active" subsession at a time).

        This is purely additive: ``bind_to_supervisor`` and the production,
        non-parallel ``SupervisorAgentComponent`` are untouched and continue to
        work exactly as before. A given ``AgentComponent`` instance is expected
        to be used via only one of the two mechanisms.

        The compiled graph uses this component's default (component-scoped)
        state keys — ``conversation_history["<name>"]``,
        ``context["<name>"]["final_answer"]`` — since every invocation gets its
        own fully isolated ``FlowState``. The caller (``DelegationPrepareNode``)
        is responsible for seeding that state with the delegation prompt (as
        ``context["goal"]``) and, for resumed subsessions, prior conversation
        history; ``SubagentDispatchNode`` is responsible for translating this
        component-scoped result into a subsession-scoped update before it's
        merged into the supervisor's own shared state, since two concurrent
        invocations of the *same* subagent type would otherwise collide.

        A per-invocation subsession ID — used only for tagging ``UiChatLog``
        entries so the UI can attribute them to the right subsession — is read
        from ``context[SUBSESSION_ID_CONTEXT_KEY]`` when the caller sets it.

        The subgraph is terminated by its own ``EndComponent``, exactly as a
        flow is (``GraphBuilder._build_components``), so a subsession that ran
        to completion says so in its own state (``status ==
        WorkflowStatusEnum.COMPLETED``) instead of leaving the caller to infer
        it from ``ainvoke`` having returned. ``SubagentDispatchNode`` reads that
        status back. Today every exit from this graph leads back into it and the
        only route to ``END`` is ``final_response -> terminate_flow``, so the
        read-back cannot disagree; it is a check on an invariant a future
        subclass could break, not a live failure mode.

        That terminal node writes ``status`` in the subgraph's own checkpoint
        lineage, which is only safe because ``GitLabWorkflow.aput_writes``
        suppresses session-ending status events from non-top-level lineages: the
        write is in the same ``status`` channel the flow itself ends through, so
        unfiltered it would make the first subagent to finish end the whole
        session.

        No checkpointer is passed to ``compile()`` here — as long as the caller
        invokes the returned graph with the *same* ``RunnableConfig`` it was
        itself given, LangGraph treats the invocation as a genuinely nested
        Pregel run: it inherits the parent's checkpointer, and an
        ``interrupt()`` raised inside this subgraph (e.g. by
        ``require_tool_approval=True``'s ``ToolApprovalFetchNode``) bubbles all
        the way to the true root graph instead of being swallowed, so
        ``require_tool_approval`` works the same way here as at the top level.
        Concurrent sibling invocations sharing that same forwarded config are
        automatically kept in separate checkpoint namespaces by LangGraph.

        Note: this requires checkpointer-layer support for serializing
        pending ``Send`` tasks, needed whenever a checkpoint is persisted
        while a concurrent dispatch is still pending (see the
        ``CustomEncoder``/``checkpoint_decoder`` support for
        ``langgraph.types.Send``). Separately, resuming when two or more
        concurrently dispatched subagents are simultaneously paused on
        tool-call approval within the same turn is a known limitation,
        tracked as follow-up work; single-subagent and
        sequential-multi-subagent delegation are unaffected.

        Args:
            address: Resolves the address of one run of this subagent from the
                state its dispatcher seeded, since a run's ID exists only once
                it's dispatched.

        Raises:
            ValueError: If ``description`` is not set (required so the
                supervisor's ``delegate_task`` tool can describe this subagent
                to the LLM).
        """
        if not self.description:
            raise ValueError(
                f"AgentComponent '{self.name}' must have a description to be used as a subagent."
            )

        self._run_address = address
        return self._compile_standalone()

    def compile_as_tool_approval_reviewer(self) -> CompiledStateGraph:
        """Compile this component's ReAct loop as the auto mode classifier's reviewer.

        The same isolated graph as ``compile_as_subagent``, with these differences:

        - ``checkpointer=False``: a review is a throwaway run inside ``ToolApprovalRequestNode``, never resumed. So one
            node can run several reviews, since LangGraph allows only one checkpointed subgraph call per node, and an
            ``interrupt()`` inside the reviewer, such as an approval for one of its own tools, is an error the
            classifier treats as no verdict, instead of a pause of the whole flow.
        - Its toolset must be read-only: the reviewer only inspects the workspace. So its own promoted reads run
            unreviewed, even with ``duo_auto_mode_classifier`` on.
        - No ``description`` is needed: nothing delegates to it.
        - It never takes an inbox message that names no recipient (see ``_accepts_unaddressed``).
        - ``max_cycles`` must be at most ``MAX_TOOL_APPROVAL_REVIEWER_CYCLES``, so a review ends on its own loop bound
            rather than being cancelled by the classifier's timeout.
        - It must answer through the ``TOOL_APPROVAL_REVIEW_SCHEMA_ID`` response schema, which the LLM backend reads
            its verdict from. Past ``max_cycles``, only that schema's tool stays bound, so the reviewer must answer.

        The last three are checked by ``check_tool_approval_reviewer``.

        Raises:
            ValueError: If the toolset holds a tool outside ``READ_ONLY_REVIEWER_TOOLS``, ``max_cycles`` is above
                ``MAX_TOOL_APPROVAL_REVIEWER_CYCLES``, or the response schema isn't ``TOOL_APPROVAL_REVIEW_SCHEMA_ID``.
        """
        self.check_tool_approval_reviewer()

        self._reviews_tool_approvals = True
        return self._compile_standalone(checkpointer=False)

    def check_tool_approval_reviewer(self) -> None:
        """Check that this component can run as the auto mode classifier's reviewer.

        It may only hold read-only tools, must answer through the ``TOOL_APPROVAL_REVIEW_SCHEMA_ID`` response schema,
        and its ``max_cycles`` must be at most ``MAX_TOOL_APPROVAL_REVIEWER_CYCLES``. ``FlowGraphBuilder`` runs this when
        it builds the reviewer, so a bad reviewer fails the flow build, and compiling the reviewer runs it again.

        Raises:
            ValueError: If any of the above doesn't hold.
        """
        writable = sorted(set(self.toolset) - READ_ONLY_REVIEWER_TOOLS)
        if writable:
            raise ValueError(
                f"AgentComponent '{self.name}' reviews tool calls for auto mode, so it may only hold read-only "
                f"tools ({', '.join(sorted(READ_ONLY_REVIEWER_TOOLS))}), but it holds {', '.join(writable)}."
            )

        if self.response_schema_id != TOOL_APPROVAL_REVIEW_SCHEMA_ID:
            raise ValueError(
                f"AgentComponent '{self.name}' reviews tool calls for auto mode, so its response_schema_id must be "
                f"'{TOOL_APPROVAL_REVIEW_SCHEMA_ID}', but it is {self.response_schema_id!r}."
            )

        if self._max_cycles_threshold > MAX_TOOL_APPROVAL_REVIEWER_CYCLES:
            raise ValueError(
                f"AgentComponent '{self.name}' reviews tool calls for auto mode, so its max_cycles must be at most "
                f"{MAX_TOOL_APPROVAL_REVIEWER_CYCLES}, but it is {self._max_cycles_threshold}."
            )

    def _compile_standalone(
        self, checkpointer: Optional[Literal[False]] = None
    ) -> CompiledStateGraph:
        """Compile this component as an independent graph, terminated by its own ``EndComponent``.

        ``None`` inherits the parent's checkpointer when the graph is invoked with the parent's config (see
        ``compile_as_subagent``); ``False`` opts out of checkpointing (see ``compile_as_tool_approval_reviewer``).
        """
        self._session_id_key = RuntimeIOKey(
            alias="session_id",
            factory=lambda _: IOKey(
                target="context",
                subkeys=[SUBSESSION_ID_CONTEXT_KEY],
                optional=True,
            ),
        )

        # The dispatch node appends this graph's final ui_chat_log to the
        # parent's, so a trim here would drop the entries before it.
        self._trim_ui_chat_log = False
        graph = StateGraph(FlowState)
        end_component = EndComponent(
            name="end",
            flow_id=self.flow_id,
            flow_type=self.flow_type,
            user=self.user,
        )
        end_component.attach(graph)
        # An unconditional `Router` (`input=None`): unlike a component attached
        # to a parent flow graph, a subagent subgraph has no routing decision to
        # make after the agent answers — the next node is always the terminal
        # one.
        Router(from_component=self, to_component=end_component).attach(graph)
        graph.set_entry_point(self.__entry_hook__())
        return graph.compile(checkpointer=checkpointer)

    def _subagent_hand_back_route(self, state: FlowState) -> Optional[str]:
        """Where a subagent's agent goes to hand control back before its model answered, or ``None`` to route as usual.

        The agent of a subagent left the message that recovers the turn for its supervisor, so the history ends in a
        turn nobody answered. A delegation whose task never reached the agent ends there too, so the supervisor learns
        of it and can delegate again: the agent wrote nothing to its history, which may still be empty. The end of its
        run is where a subagent hands control back (see `FinalResponseNode`).
        """
        if (
            redirect := self._recovery_route(state, "final_response", subagent=True)
        ) is not None:
            return redirect
        if (
            self._outcome_key is not None
            and self._outcome_key.to_iokey(state).value_from_state(state)
            == SubagentOutcome.UNDELIVERED
        ):
            return f"{self.name}{NODE_ROLE_SEPARATOR}final_response"
        return None

    def _agent_node_router(self, state: FlowState) -> str:
        if (redirect := self._subagent_hand_back_route(state)) is not None:
            return redirect

        history_iokey = self._conversation_history_key.to_iokey(state)
        history: list[BaseMessage] = history_iokey.value_from_state(state) or []
        if not history:
            raise NotifiableAgentException(
                "An internal error occurred: no conversation history was found.",
                internal_detail=(
                    f"Conversation history not found for key "
                    f"{history_iokey.target}:{history_iokey.subkeys}"
                ),
            )

        last_message = history[-1]

        if not isinstance(last_message, AIMessage):
            raise NotifiableAgentException(
                "An internal error occurred: the agent produced an unexpected message type.",
                internal_detail=f"Last message is not AIMessage for component {self.name}",
            )

        if not last_message.tool_calls:
            if self._response_schema is not None:
                # Text-only deliberation turn; loop back, bounded by max_cycles.
                return self.__entry_hook__()
            return f"{self.name}{NODE_ROLE_SEPARATOR}final_response"

        if self._response_schema is not None and any(
            tool_call["name"] == self._response_schema.tool_title
            for tool_call in last_message.tool_calls
        ):
            return f"{self.name}{NODE_ROLE_SEPARATOR}final_response"

        if self.require_tool_approval:
            return f"{self.name}{NODE_ROLE_SEPARATOR}tool_approval_request"

        return f"{self.name}{NODE_ROLE_SEPARATOR}tools"

    @override
    def __entry_hook__(self) -> Annotated[str, "Entry node name"]:
        return f"{self.name}{NODE_ROLE_SEPARATOR}agent"

    @property
    def outputs(self) -> tuple[IOKey, ...]:
        """Return the outputs for this component.

        When bound to a supervisor, returns an empty tuple since the output keys
        require runtime substitutions (supervisor name, subagent name, subsession ID)
        that are only known at graph execution time.

        For standalone components with custom response schemas, this includes both
        the base final_answer output and individual field paths for each schema field,
        enabling easier discovery and access to nested data.

        Returns:
            Tuple of IOKey objects describing all output paths from this component.

        Examples:
            Default (no custom schema):
                - context:<name>.final_answer (string)

            Custom schema with fields (summary, issues_found, recommendations):
                - context:<name>.final_answer (dict)
                - context:<name>.final_answer.summary
                - context:<name>.final_answer.issues_found
                - context:<name>.final_answer.recommendations
        """
        # If bound to supervisor, return empty tuple (keys resolved at runtime)
        if self._is_bound_to_supervisor:
            return ()

        replacements = {IOKeyTemplate.COMPONENT_NAME_TEMPLATE: self.name}
        base_outputs = tuple(output.to_iokey(replacements) for output in self._outputs)

        # If using custom response schema, add individual field outputs
        if self._response_schema is not None:
            # Add output keys for each field in the schema
            field_outputs = []
            for field_name in self._response_schema.model_fields.keys():
                field_outputs.append(
                    IOKey(
                        target="context",
                        subkeys=[self.name, "final_answer", field_name],
                    )
                )

            return base_outputs + tuple(field_outputs)

        return base_outputs

    def attach(self, graph: StateGraph, router: RouterProtocol) -> None:
        # Response schema is already resolved in validate_and_resolve_response_schema()
        if self._response_schema is not None:
            tools = self.toolset.bindable + [self._response_schema]
        else:
            tools = self.toolset.bindable

        # "any" would force a tool call every turn, which disables extended thinking on
        # Anthropic models, so the agent never consolidates. The final answer stays
        # schema-enforced because only the schema tool call ends the loop.
        tool_choice: Literal["any", "auto"] = "auto"

        prompt = self._build_prompt(tools=tools, tool_choice=tool_choice)
        self._attached_prompt = prompt
        # Past max_cycles only the schema tool stays bound, so the agent can't keep exploring.
        # Not tracked: it stands in for `prompt`, which already recorded the request.
        wrap_up_prompt: Optional[WrapUpPrompt] = None
        if self._response_schema is not None:
            wrap_up = self._build_prompt(
                tools=[self._response_schema],
                tool_choice=tool_choice,
                track_event=False,
                web_search=False,
            )
            wrap_up_prompt = WrapUpPrompt(
                prompt=wrap_up,
                template_inputs={"tools_enabled": self._tools_enabled(wrap_up)},
            )

        tracker = ToolEventTracker(
            flow_id=self.flow_id,
            flow_type=self.flow_type,
            internal_event_client=self.internal_event_client,
        )

        settler = self._build_interrupted_call_settler(
            conversation_history_key=self._conversation_history_key,
            session_id_key=self._session_id_key,
        )
        node_agent = AgentNode(
            name=self.__entry_hook__(),
            conversation_history_key=self._conversation_history_key,
            prompt=prompt,
            inputs=self.inputs,
            tracker=tracker,
            invoke_config=self._agent_node_invoke_config(),
            max_context_tokens=get_model_max_context_token_limit(self.model_tags),
            optimizer_pipeline=self._build_optimizer_pipeline(),
            response_schema=self._response_schema,
            ui_history=UIHistory(
                events=self.ui_log_events,
                writer_class=agent_tools_ui_log_writer_class(
                    component_name=self.name,
                ),
            ),
            cycle_budget=self._cycle_budget,
            response_schema_tool_choice=tool_choice,
            trim_ui_chat_log=self._trim_ui_chat_log,
            prompt_template_inputs={"tools_enabled": self._tools_enabled(prompt)},
            wrap_up_prompt=wrap_up_prompt,
            session_id_key=self._session_id_key,
            interrupted_call_settler=settler,
        )
        node_tools = ToolNode(
            name=f"{self.name}{NODE_ROLE_SEPARATOR}tools",
            conversation_history_key=self._conversation_history_key,
            toolset=self.toolset,
            ui_history=UIHistory(
                events=self.ui_log_events,
                writer_class=agent_tools_ui_log_writer_class(
                    component_name=self.name,
                ),
            ),
            tracker=tracker,
            session_id_key=self._session_id_key,
            identical_call_limit=self.identical_tool_call_limit,
            identical_call_max_wrap_up_retries=self.max_wrap_up_retries,
            halt_on_denied_tool=self.environment not in INTERACTIVE_ENVIRONMENTS,
            interrupted_call_settler=settler,
        )
        node_final_response = FinalResponseNode(
            name=f"{self.name}{NODE_ROLE_SEPARATOR}final_response",
            conversation_history_key=self._conversation_history_key,
            output_key=self._output_key,
            ui_history=UIHistory(
                events=self.ui_log_events,
                writer_class=default_ui_log_writer_class(
                    events_class=UILogEventsAgent,
                    ui_role_as=self.ui_role_as,
                    component_name=self.name,
                ),
            ),
            response_schema=self._response_schema,
            response_schema_tracking=self.response_schema_tracking,
            response_schema_tracking_context=self.response_schema_tracking_context,
            component_name=self.name,
            session_id_key=self._session_id_key,
            tracker=tracker,
        )

        # Only a prompt with a `message` block starts a delegation from its outcome, so any other writes none.
        outcome_key = self._outcome_key if self.renders_messages() else None
        node_agent.claimant = self._claimant
        node_agent.outcome_key = outcome_key
        node_agent.goal_key = self._goal_input_key()
        node_agent.is_subagent = self._is_subagent()
        node_final_response.outcome_key = outcome_key
        node_final_response.is_subagent = self._is_subagent()
        graph.add_node(self.__entry_hook__(), node_agent.run)
        graph.add_node(node_tools.name, node_tools.run)
        graph.add_node(node_final_response.name, node_final_response.run)

        self._attach_tool_approval_nodes(
            graph,
            conversation_history_key=self._conversation_history_key,
            session_id_key=self._session_id_key,
            tracker=tracker,
        )

        graph.add_conditional_edges(
            node_agent.name,
            self._agent_node_router,
        )
        graph.add_edge(node_tools.name, node_agent.name)

        graph.add_conditional_edges(
            node_final_response.name,
            partial(self._final_response_router, router),
        )
