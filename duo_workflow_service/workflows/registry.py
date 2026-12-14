import copy
import inspect
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import (
    Any,
    Callable,
    Dict,
    NamedTuple,
    Optional,
    Tuple,
    TypeAlias,
    Union,
)

import structlog
from google.protobuf import struct_pb2
from google.protobuf.json_format import MessageToDict

from ai_gateway.prompts.config.base import InMemoryPromptConfig
from ai_gateway.prompts.config.formats import parse_format
from duo_workflow_service.agent_platform.constants import (
    CHAT_PARTIAL_ENVIRONMENT,
)
from duo_workflow_service.agent_platform.experimental.flows import (
    Flow as ExperimentalFlow,
)
from duo_workflow_service.agent_platform.experimental.flows import (
    FlowConfig as ExperimentalFlowConfig,
)
from duo_workflow_service.agent_platform.experimental.flows import (
    PartialFlowConfig as ExperimentalPartialFlowConfig,
)
from duo_workflow_service.agent_platform.experimental.flows import (
    config_from_data as experimental_config_from_data,
)
from duo_workflow_service.agent_platform.experimental.flows import (
    load_config as experimental_load_config,
)
from duo_workflow_service.agent_platform.experimental.flows import (
    load_config_file as experimental_load_config_file,
)
from duo_workflow_service.agent_platform.experimental.flows.flow_config import (
    list_configs as experimental_list_configs,
)
from duo_workflow_service.agent_platform.v1 import list_configs as v1_list_configs
from duo_workflow_service.agent_platform.v1.chat_engine import ChatFlow
from duo_workflow_service.agent_platform.v1.components.agent.tool_approval_classifier.llm_backend import (
    TOOL_APPROVAL_REVIEW_MODEL_TAGS,
)
from duo_workflow_service.agent_platform.v1.components.prompt_reference import (
    prompt_reference_of,
)
from duo_workflow_service.agent_platform.v1.flows import FetchedFlow
from duo_workflow_service.agent_platform.v1.flows import Flow as V1Flow
from duo_workflow_service.agent_platform.v1.flows import FlowConfig as V1FlowConfig
from duo_workflow_service.agent_platform.v1.flows import (
    PartialFlowConfig as V1PartialFlowConfig,
)
from duo_workflow_service.agent_platform.v1.flows import (
    config_from_data as v1_config_from_data,
)
from duo_workflow_service.agent_platform.v1.flows import load_config as v1_load_config
from duo_workflow_service.agent_platform.v1.flows import (
    load_config_file as v1_load_config_file,
)
from duo_workflow_service.agent_platform.v1.flows.graph_builder import (
    auto_mode_classifier_reviews,
)
from duo_workflow_service.agent_platform.v1.flows.prompt_format import (
    opts_into_chat_engine,
)
from duo_workflow_service.agent_platform.v1.flows.tools_config import (
    parse_component_tools,
)
from duo_workflow_service.flow_request import (
    FetchedFlowRequest,
    FlowRequest,
    InlineFlowRequest,
    LegacyWorkflowRequest,
    RegistryFlowRequest,
)
from duo_workflow_service.security.exceptions import SecurityException
from duo_workflow_service.security.prompt_security import PromptSecurity
from duo_workflow_service.workflows import (
    chat,
    convert_to_gitlab_ci,
    issue_to_merge_request,
    software_development,
)
from duo_workflow_service.workflows.abstract_workflow import (
    AbstractWorkflow,
    TypeWorkflow,
)

log = structlog.stdlib.get_logger("registry")

current_directory = Path(__file__).parent
_WORKFLOWS: list[TypeWorkflow] = [
    software_development.Workflow,
    convert_to_gitlab_ci.Workflow,
    chat.Workflow,
    issue_to_merge_request.Workflow,
]

# Eg: {
#         'workflow': Workflow,
#         '/software_development': software_development.workflow.Workflow,
#         '/software_development/v1': software_development.v1.workflow.Workflow,
#     }
_WORKFLOWS_LOOKUP = {
    f"{Path(inspect.getfile(workflow_cls)).relative_to(current_directory).parent.with_suffix('')}": workflow_cls
    for workflow_cls in _WORKFLOWS
}

FlowFactory: TypeAlias = Callable[..., AbstractWorkflow]


@dataclass(frozen=True)
class ResolvedFlow:
    """The outcome of resolving a :class:`FlowRequest`: how to build the flow, plus its identity.

    ``factory`` builds the workflow instance. The identity fields describe what was *actually
    resolved* (e.g. the concrete semver for a constraint request) and are the source of truth
    for tracing. Each request type populates only the fields it carries; the rest stay unset.
    """

    factory: FlowFactory
    flow_id: Optional[str] = None
    schema_version: Optional[str] = None
    flow_version: Optional[str] = None
    # The model tags the flow's components ask for, known before the run. A fetched flow's definition arrives only
    # once the run starts, so its tags are checked where a step resolves them.
    model_tags: frozenset[str] = frozenset()

    def tracking_fields(self) -> dict[str, str]:
        """Return the populated identity fields for monitoring/LangSmith, omitting None or empty values.

        Empty values are dropped (not just ``None``) to stay consistent with
        ``MonitoringContext.set_flow_identity``, which only stores truthy values.
        """
        fields = {
            "flow_id": self.flow_id,
            "schema_version": self.schema_version,
            "flow_version": self.flow_version,
        }
        return {key: value for key, value in fields.items() if value}


class FlowSchema(NamedTuple):
    """How one flow config schema version builds configs and runs them."""

    # Validates config data as the schema's class for its ``environment``.
    config_from_data: Callable[..., Union[ExperimentalFlowConfig, V1FlowConfig]]
    # Loads a registry file ``(flow_id, version constraint)`` the same way.
    load_config: Callable[
        [str, Optional[str]], Union[ExperimentalFlowConfig, V1FlowConfig]
    ]
    flow_cls: Any


_FLOW_BY_VERSIONS: Dict[str, FlowSchema] = {
    "experimental": FlowSchema(
        experimental_config_from_data, experimental_load_config, ExperimentalFlow
    ),
    "v1": FlowSchema(v1_config_from_data, v1_load_config, V1Flow),
}

# A saved AI Catalog flow is always a full v1 flow.
_FETCHED_FLOW_SCHEMA_VERSION = "v1"

_FLOW_CONFIGS_BY_VERSION = {
    "experimental": experimental_list_configs,
    "v1": v1_list_configs,
}

# Canonical role order for prompt templates arriving via protobuf Struct.
# Lower sorts first; unknown roles sort last. system_static must precede
# system_dynamic: every split-system template in the repo orders static
# first, and the first system message receives the security block and the
# index-0 prompt-cache breakpoint.
_PROMPT_ROLE_PRIORITIES = {
    "system": 0,
    "system_static": 1,
    "system_dynamic": 2,
    "user": 10,
    "human": 10,
    "assistant": 20,
    "ai": 20,
    "function": 20,
    "placeholder": 30,
}
_UNKNOWN_SYSTEM_ROLE_PRIORITY = 3
_UNKNOWN_ROLE_PRIORITY = 40


def _prompt_role_sort_key(role: str) -> Tuple[int, str]:
    priority = _PROMPT_ROLE_PRIORITIES.get(role)
    if priority is None:
        priority = (
            _UNKNOWN_SYSTEM_ROLE_PRIORITY
            if role.startswith("system")
            else _UNKNOWN_ROLE_PRIORITY
        )
    return (priority, role)


def _normalize_prompt_template_order(config_dict: Dict[str, Any]) -> None:
    """Impose a canonical role order on struct-sourced prompt templates, in place.

    ``flowConfig`` is a ``google.protobuf.Struct``, i.e. a ``map<string, Value>``:
    its key iteration order is unspecified and varies across processes (the upb
    backend hashes with a per-process seed). ``prompt_template_to_messages``
    emits messages in dict iteration order, so without normalization the same
    inline flow renders ``[system, user]`` in one process and ``[user, system]``
    in another, which breaks prompt-cache stability and any A/B comparison.

    Registry prompts are loaded from YAML, which preserves author order, and are
    deliberately not routed through this function: authors may order roles
    intentionally (e.g. a mid-template history placeholder). For struct-sourced
    templates the author's order is already lost on the wire, so a canonical
    order is the best available behavior.
    """
    prompts = config_dict.get("prompts")
    if not isinstance(prompts, list):
        return
    for prompt in prompts:
        if not isinstance(prompt, dict):
            continue
        template = prompt.get("prompt_template")
        if isinstance(template, dict):
            prompt["prompt_template"] = dict(
                sorted(
                    template.items(), key=lambda item: _prompt_role_sort_key(item[0])
                )
            )


def _convert_struct_to_flow_config(
    struct: struct_pb2.Struct,
    flow_config_schema_version: str,
) -> Union[ExperimentalFlowConfig, V1FlowConfig]:
    try:
        schema = _FLOW_BY_VERSIONS[flow_config_schema_version]
    except KeyError:
        raise ValueError(
            f"Unsupported schema version: {flow_config_schema_version}. "
            f"Supported versions: {list(_FLOW_BY_VERSIONS.keys())}"
        ) from None
    config_dict: Dict[str, Any] = MessageToDict(struct)
    _normalize_prompt_template_order(config_dict)

    if flow_config_schema_version != config_dict["version"]:
        raise ValueError(
            (
                f"Schema version mismatch, declared version: {flow_config_schema_version},"
                f"but received: {config_dict['version']}"
            )
        )

    return schema.config_from_data(config_dict)


def _validate_flow_config_prompts(
    config: Union[
        ExperimentalFlowConfig,
        ExperimentalPartialFlowConfig,
        V1FlowConfig,
        V1PartialFlowConfig,
    ],
) -> None:
    """Validate all prompts in flow config for security issues.

    Flow configs are developer-controlled and must be secure by design. This
    function validates (not sanitizes) prompt content and raises SecurityException
    if dangerous patterns are detected

    Args:
        config: The flow configuration to validate.

    Raises:
        SecurityException: If any prompt contains dangerous content that would
            require sanitization. The exception message includes the prompt_id
            and role for easier debugging.
    """
    # Early return if no prompts to validate
    if not hasattr(config, "prompts") or not config.prompts:
        return

    # Check if prompts is iterable (handles Mock objects in tests)
    try:
        prompts_iter = iter(config.prompts)
    except TypeError:
        return

    # Validate only actual prompt text roles, not metadata/placeholders. The new format's blocks are text by
    # construction, so both of them are in here too.
    prompt_text_roles = {"system", "user", "assistant", "function", "message"}

    # Validate each prompt configuration
    for prompt_config in prompts_iter:
        # Extract prompt_id and prompt_template from various formats
        # Every config reaching here has built its prompts, so a raw mapping would be a bug, not a format to
        # handle: resolving one would fail inside a security scan, which is the worst place for an AttributeError.
        prompt_id = getattr(prompt_config, "prompt_id", "unknown")
        prompt_template = getattr(prompt_config, "prompt_template", None)
        template = getattr(prompt_config, "template", None)

        # A role's parts are scanned joined, so a pattern that opens in one part and closes in the next, such as an
        # HTML comment, is still caught.
        texts_by_role: dict[str, list[str]] = {}
        for source in parse_format(prompt_template, template).sources():
            texts_by_role.setdefault(source.block, []).append(source.text)

        for role, texts in texts_by_role.items():
            text = "\n".join(texts)
            # Skip non-text roles (e.g. "placeholder: history" is metadata, not content)
            if role not in prompt_text_roles:
                continue

            if text and isinstance(text, str):
                try:
                    # Validate using PromptSecurity with validate_only=True.
                    # This raises SecurityException if the content contains
                    # dangerous patterns instead of sanitizing them.
                    PromptSecurity.apply_security_to_tool_response(
                        response=text,
                        tool_name="flow_config_prompts",
                        validate_only=True,
                    )
                except SecurityException as e:
                    # Re-raise with clearer error message
                    # Show examples in original form developers would recognize (not HTML entities)
                    raise SecurityException(
                        f"Flow config prompt '{prompt_id}' (role: '{role}') contains dangerous content. "
                        f"Developer-controlled prompts cannot contain:\n"
                        f"  - Dangerous tags: <system>, <goal>\n"
                        f"  - HTML comments: <!-- ... -->\n"
                        f"  - Markdown link comments: [//]: # (...) or [comment]: <> (...)\n"
                        f"  - Hidden unicode characters\n"
                        f"Please remove these patterns from your prompt configuration."
                    ) from e


def _engine_owned_chat_factory(
    config: Union[
        ExperimentalFlowConfig,
        ExperimentalPartialFlowConfig,
        V1FlowConfig,
        V1PartialFlowConfig,
    ],
) -> FlowFactory:
    """Build ``ChatFlow`` for a chat-partial config that opts into the chat engine.

    The engine runs the declared graph through the shared builder, so two rules
    of the chat-partial environment that legacy ``chat.Workflow`` never had to
    enforce apply here: the root component needs a name for the builder to key
    on, and declared routers are rejected because the environment completes the
    config with the single component's route to the boundary.
    """
    if not isinstance(config, V1FlowConfig):
        raise ValueError("Engine-owned chat-partial flows require the v1 config schema")

    if not config.components[0].get("name"):
        raise ValueError(
            "Engine-owned chat-partial flows require the component to declare a name"
        )

    if config.routers:
        raise ValueError(
            "Engine-owned chat-partial flows reject declared routers: the "
            "environment routes the single component to the boundary"
        )

    return partial(ChatFlow, config=config.to_config())


def flow_factory(
    flow_cls: FlowFactory,
    config: Union[
        ExperimentalFlowConfig,
        ExperimentalPartialFlowConfig,
        V1FlowConfig,
        V1PartialFlowConfig,
    ],
) -> FlowFactory:
    # Validate all prompts for security issues before creating the flow
    _validate_flow_config_prompts(config)

    # Before the environment branch, so a version that declares ``template`` where nothing renders it is refused
    # here rather than at the first model call.
    on_the_engine = opts_into_chat_engine(config)

    if config.environment != CHAT_PARTIAL_ENVIRONMENT:
        return partial(flow_cls, config=config)

    if len(config.components) != 1:
        raise ValueError(
            f"Chat-partial environment allows exactly one component, but received {len(config.components)}"
        )

    agent_component = config.components[0]

    if agent_component["type"] != "AgentComponent":
        raise ValueError(f"Invalid component type: {agent_component['type']}")

    if config.prompts and len(config.prompts) > 1:
        raise ValueError(
            f"Chat-partial environment expects exactly one prompt in prompt configuration, "
            f"but received {len(config.prompts)}"
        )

    prompt_reference = prompt_reference_of(agent_component)

    if config.prompts and prompt_reference and prompt_reference.is_stored:
        raise ValueError(
            "Chat-partial environment expects either inline or in repository prompt configuration, but received both"
        )

    # A chat-partial version runs on the chat engine when its prompts declare ``template``, and on legacy
    # ``chat.Workflow`` otherwise. The config is the only signal: legacy chat reads only ``prompt_template``, and
    # it has nowhere to put what ``template.message`` renders, so the format a version declares already says which
    # of the two can run it. Which sessions get a version is GitLab's call, through per-session version
    # resolution behind a feature flag.
    if on_the_engine:
        return _engine_owned_chat_factory(config)

    # Extract agent name from component for proper event tracking
    # This ensures chat-partial agents (e.g., Duo Planner, analytics_agent)
    # are tracked with their actual names instead of generic "chat"
    agent_name = agent_component.get("name")

    args: dict[str, Any] = {
        "agent_name_override": agent_name,
        "component_inputs_config": agent_component.get("inputs"),
    }

    selectors = parse_component_tools(agent_component)
    if selectors is None:
        args["tools_override"] = agent_component.get("toolset", [])
    else:
        args["tool_selectors_override"] = selectors

    # Only a config loaded from the Flow Registry has an id. An inline config has none, so it cannot claim to be a
    # registry flow and unlock the tools limited to one.
    if config.config_id is not None:
        args["registry_flow_id"] = config.config_id

    if prompt_template_override := (config.prompts[0] if config.prompts else None):
        if isinstance(prompt_template_override, InMemoryPromptConfig):
            prompt_template = prompt_template_override.prompt_template
        else:
            prompt_template = prompt_template_override.get("prompt_template", {})

        args["system_template_override"] = (prompt_template or {}).get("system")

    return partial(chat.Workflow, **args)


def get_flow_schema(flow_config_schema_version: str) -> FlowSchema:
    """Return how the schema version builds configs and which flow class runs them.

    Build a config through the schema's ``config_from_data`` or ``load_config``, which
    pick the class the config's ``environment`` validates as.
    """
    return _FLOW_BY_VERSIONS[flow_config_schema_version]


_LOAD_CONFIG_FILE_BY_VERSION: Dict[
    str, Callable[[Path, str, str], Union[ExperimentalFlowConfig, V1FlowConfig]]
] = {
    "experimental": experimental_load_config_file,
    "v1": v1_load_config_file,
}


def load_config_file(
    flow_config_schema_version: str, path: Path, flow_id: str, version: str
) -> Union[ExperimentalFlowConfig, V1FlowConfig]:
    """Load one known registry file as its schema's class for its ``environment``, with its registry identity.

    For the config sweep in CI, which already knows each file and its version. A session resolves a version
    constraint through ``get_flow_schema(...).load_config`` instead.
    """
    return _LOAD_CONFIG_FILE_BY_VERSION[flow_config_schema_version](
        path, flow_id, version
    )


def flow_model_tags(
    config: Union[
        ExperimentalFlowConfig,
        ExperimentalPartialFlowConfig,
        V1FlowConfig,
        V1PartialFlowConfig,
    ],
) -> frozenset[str]:
    """The model tags the components of a flow config ask for.

    Only v1 components read ``model_tags`` (or its deprecated alias ``model_size_preference``). A chat-partial config
    runs as legacy ``chat.Workflow``, which reads no tag, unless its prompts opt it into the chat engine.
    """
    if not isinstance(config, V1FlowConfig):
        return frozenset()
    if config.environment == CHAT_PARTIAL_ENVIRONMENT and not opts_into_chat_engine(
        config
    ):
        return frozenset()
    tags: set[str] = set()
    for component in config.components:
        requested = component.get("model_tags") or component.get(
            "model_size_preference"
        )
        if isinstance(requested, str):
            tags.add(requested)
        elif isinstance(requested, list):
            tags.update(tag for tag in requested if isinstance(tag, str))
    # The auto mode classifier isn't a component of the config, but its reviewer runs on this tag's model.
    if auto_mode_classifier_reviews(config):
        tags.add(TOOL_APPROVAL_REVIEW_MODEL_TAGS)
    return frozenset(tags)


def _load_flow_from_registry(
    config_id: str,
    schema_version: str,
    version: str,
) -> ResolvedFlow:
    """Load and instantiate a flow from a YAML config file.

    Args:
        config_id: Flow name (e.g. "developer").
        schema_version: Platform version — "v1" or "experimental".
        version: Semver flow version *constraint* (e.g. "1.0.0", "^2.0.0").

    Returns:
        The resolved flow, with ``flow_version`` set to the concrete semver the
        constraint resolved to (e.g. "2.1.0").

    Raises:
        ValueError: If schema_version is unsupported or the flow cannot be loaded.
                    Path traversal is enforced by _safe_resolve inside load_config.
    """
    if schema_version not in _FLOW_BY_VERSIONS:
        log.warning(
            "Unknown flow config schema version requested",
            schema_version=schema_version,
            config_id=config_id,
            supported_versions=list(_FLOW_BY_VERSIONS.keys()),
        )
        raise ValueError(f"Invalid flowConfigSchemaVersion: '{schema_version}'.")

    schema = get_flow_schema(schema_version)

    try:
        config = schema.load_config(config_id, version)
        return ResolvedFlow(
            factory=flow_factory(schema.flow_cls, config),
            flow_id=config_id,
            schema_version=schema_version,
            flow_version=config.resolved_version,
            model_tags=flow_model_tags(config),
        )
    except FileNotFoundError as e:
        raise ValueError(
            f"Unknown flow: {config_id}/{schema_version} (version {version} not found)"
        ) from e
    except Exception as e:
        log.warning(
            "Failed to load flow config",
            config_id=config_id,
            schema_version=schema_version,
            version=version,
            error=str(e),
        )
        raise ValueError(
            f"Failed to load flow {config_id}/{schema_version} (version {version})"
        ) from e


def _load_flow_from_inline_config(
    config_struct: struct_pb2.Struct,
    schema_version: str,
) -> ResolvedFlow:
    """Create a flow from an inline protobuf Struct config."""
    try:
        schema = get_flow_schema(schema_version)
        config = _convert_struct_to_flow_config(
            struct=config_struct,
            flow_config_schema_version=schema_version,
        )
        return ResolvedFlow(
            factory=flow_factory(schema.flow_cls, config),
            schema_version=schema_version,
            model_tags=flow_model_tags(config),
        )
    except SecurityException:
        raise
    except Exception as e:
        raise ValueError(f"Failed to create flow from FlowConfig protobuf: {e}") from e


def flow_config_from_fetched_definition(definition: Dict[str, Any]) -> V1FlowConfig:
    """Build a v1 flow config from a saved flow definition that GitLab served.

    The checks match an inline v1 flow: the prompt roles get the same canonical order, because the stored
    definition does not keep the author's key order either, and every prompt passes the security check. Only a
    full v1 flow can be fetched.

    Raises:
        ValueError: If the definition is not a v1 flow, is a chat-partial flow, or does not validate.
        SecurityException: If a prompt contains dangerous content.
    """
    config_dict = copy.deepcopy(definition)
    _normalize_prompt_template_order(config_dict)

    if config_dict.get("version") != _FETCHED_FLOW_SCHEMA_VERSION:
        raise ValueError(
            f"Fetched flow definitions must have version "
            f"'{_FETCHED_FLOW_SCHEMA_VERSION}', but received: {config_dict.get('version')!r}"
        )
    if config_dict.get("environment") == CHAT_PARTIAL_ENVIRONMENT:
        raise ValueError(
            f"Fetched flow definitions cannot use the '{CHAT_PARTIAL_ENVIRONMENT}' environment"
        )

    config = V1FlowConfig(**config_dict)
    _validate_flow_config_prompts(config)
    # A fetched definition comes from the AI Catalog, so this refuses `template` with the reason an author can act on.
    opts_into_chat_engine(config)
    return config


def resolve_flow(flow_request: FlowRequest) -> ResolvedFlow:
    """Resolve a validated FlowRequest to a runnable flow plus its tracking identity.

    All input validation has already been performed by ``normalize_flow_request``.
    This function only handles resolution — it does not validate field combinations.
    """
    if isinstance(flow_request, RegistryFlowRequest):
        return _load_flow_from_registry(
            flow_request.config_id,
            flow_request.schema_version,
            flow_request.version,
        )

    if isinstance(flow_request, InlineFlowRequest):
        return _load_flow_from_inline_config(
            flow_request.config_struct,
            flow_request.schema_version,
        )

    if isinstance(flow_request, FetchedFlowRequest):
        # The definition is fetched and checked by the flow, once the run's stream is open.
        return ResolvedFlow(
            factory=partial(
                FetchedFlow, config_builder=flow_config_from_fetched_definition
            ),
            schema_version=_FETCHED_FLOW_SCHEMA_VERSION,
        )

    if isinstance(flow_request, LegacyWorkflowRequest):
        if flow_request.workflow_definition in _WORKFLOWS_LOOKUP:
            return ResolvedFlow(
                factory=_WORKFLOWS_LOOKUP[flow_request.workflow_definition]
            )
        # Backward compatibility for old GitLab instances with no workflow definition.
        return ResolvedFlow(factory=software_development.Workflow)

    raise ValueError(f"Unknown flow request type: {type(flow_request)}")


def list_configs():
    configs = []
    for config_list in _FLOW_CONFIGS_BY_VERSION.values():
        configs.extend(config_list())

    return configs
