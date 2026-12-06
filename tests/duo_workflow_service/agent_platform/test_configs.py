import os
import re
import shutil
import subprocess
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any, cast, get_args
from unittest.mock import Mock, patch

import pytest
import yaml
from pydantic import ValidationError

from ai_gateway.prompts.registry import LocalPromptRegistry
from duo_workflow_service.agent_platform.constants import CHAT_PARTIAL_ENVIRONMENT
from duo_workflow_service.agent_platform.experimental.flows.flow_config import (
    FlowConfig as ExperimentalFlowConfig,
)
from duo_workflow_service.agent_platform.utils.validation import (
    ExtraInputVariablesError,
    FlowValidator,
    MissingInputVariablesError,
)
from duo_workflow_service.agent_platform.v1.catalog import (
    CatalogItems,
    WorkspaceAgent,
    bind_catalog_items,
)
from duo_workflow_service.agent_platform.v1.flows.flow_config import (
    MCP_AUTO_INJECT_ENVIRONMENTS,
    FlowConfig,
    FlowConfigMetadata,
    config_from_data,
)
from duo_workflow_service.agent_platform.v1.flows.graph_builder import (
    _edges,
    declared_edges,
)
from duo_workflow_service.agent_platform.v1.flows.validation import (
    DryRunFlowValidator,
    _make_validation_tools_registry,
)
from duo_workflow_service.components.tools_registry import ToolsRegistry
from duo_workflow_service.workflows.registry import load_config_file
from lib.feature_roots import default_features_dir
from lib.internal_events.client import InternalEventsClient

# Legacy root plus moved features' config/ dirs, so a moved flow keeps validation.
# Reuse the loader's own root derivation so this sweep cannot silently diverge.
_GRAPH_BUILDER = "duo_workflow_service.agent_platform.v1.flows.graph_builder"
_FEATURES_DIR = default_features_dir()
V1_CONFIGS = sorted(FlowConfig.DIRECTORY_PATH.glob("**/*.yml")) + sorted(
    _FEATURES_DIR.glob("*/*/config/*.yml")
)


def _config_id(config_path: Path) -> str:
    flow = (
        config_path.parent.parent.name
        if config_path.parent.name == "config"
        else config_path.parent.name
    )
    return f"{flow}/{config_path.stem}"


# Configs that accept catalog items. Derived from the configs themselves so a
# flow that adds an `include` section is covered without touching this file.
V1_CATALOG_ITEM_CONFIGS = [
    path
    for path in V1_CONFIGS
    if (yaml.safe_load(path.read_text()) or {}).get("include")
]

# Configs that the flow builder builds. A chat-partial flow is built by the chat engine at run time, and a dry run of
# the flow builder can't build the ones that use `template`.
V1_FLOW_BUILDER_CONFIGS = [
    path
    for path in V1_CONFIGS
    if (yaml.safe_load(path.read_text()) or {}).get("environment")
    != CHAT_PARTIAL_ENVIRONMENT
]

TOOL_NAME_PATTERN = re.compile(r"[a-z0-9_]+")

EXPERIMENTAL_CONFIGS = sorted(ExperimentalFlowConfig.DIRECTORY_PATH.glob("**/*.yml"))
ALL_CONFIGS = V1_CONFIGS + EXPERIMENTAL_CONFIGS

# The implicit terminal component. ``Flow._build_components`` seeds the component dict
# with it, so routers may target it without it being declared in the config.
TERMINAL_COMPONENT = "end"

# Any shell reference to a credential-bearing variable, e.g.
# ``${DUO_WORKFLOW_GIT_HTTP_PASSWORD}`` or ``$CI_JOB_TOKEN``.
CREDENTIAL_VAR_PATTERN = re.compile(r"\$\{?\w*(?:PASSWORD|TOKEN|SECRET)\w*")

# A credential-bearing variable in the *userinfo* half of a URL, i.e. the token-in-URL
# pattern #2778 exists to remove:
# ``https://oauth:${DUO_WORKFLOW_GIT_HTTP_PASSWORD:?... }@host/path.git``.
# Spaces are permitted between ``://`` and ``@`` because the shell default-value form
# ``${VAR:?VAR is not set}`` puts them inside the userinfo half — a naive
# ``://[^@]*:[^@]*@`` would miss the real payload. Quotes are excluded so a match cannot
# run past the end of the URL and swallow the rest of the command.
CREDENTIAL_IN_URL_PATTERN = re.compile(
    r"://[^@\"\']*(?:PASSWORD|TOKEN|SECRET)[^@\"\']*@"
)

# The one construct allowed to name a credential: a git credential helper. It stores the
# variable *reference*, so the value never lands in ``.git/config``.
CREDENTIAL_HELPER_PATTERN = re.compile(r"credential\.[^\s\"\']*\.helper")


def _qualified_config_id(config_path: Path) -> str:
    """``<schema_version>/<flow>/<version>`` — e.g. ``experimental/fix_pipeline/1.0.0``.

    Distinct from :func:`_config_id`, which yields ``<flow>/<version>``. Both ``v1`` and
    ``experimental`` ship a ``fix_pipeline/1.0.0``, so the shorter id is ambiguous for any
    sweep spanning both generations.
    """
    generation = (
        "experimental"
        if config_path.is_relative_to(ExperimentalFlowConfig.DIRECTORY_PATH)
        else "v1"
    )
    return f"{generation}/{_config_id(config_path)}"


def _component_names(config: dict) -> set[str]:
    return {
        component["name"]
        for component in config.get("components") or []
        if isinstance(component, dict) and "name" in component
    }


def _router_targets(router: dict) -> list[str]:
    """Every component a router can hand control to.

    Two shapes are in use::

        - from: "a"          # unconditional
          to: "b"

        - from: "a"          # conditional
          condition:
            input: "status"
            routes:
              "Execution": "agent"
              "default_route": "end"

    ``default_route`` is a key *inside* ``routes``, not a sibling of it; see
    ``TestShippedConfigRouterIndentation`` in ``v1/flows/test_flow_config.py``.
    """
    if "to" in router:
        return [router["to"]]

    routes = (router.get("condition") or {}).get("routes") or {}
    return [target for target in routes.values() if isinstance(target, str)]


def _deterministic_step_commands(config: dict) -> list[tuple[str, str]]:
    """``(component_name, value)`` for every string a DeterministicStepComponent passes a tool.

    Deliberately scoped to these components rather than the whole config: prompt bodies
    legitimately mention ``$API_KEY``, ``$DB_PASSWORD`` and ``$DEPLOY_TOKEN`` when instructing
    the agent about CI/CD variable references (see ``v1/flows/configs/flow_creator/1.0.0.yml``),
    and ``support_assistant`` prompts discuss tokens at length, so scanning the full YAML
    false-positives on documentation.
    """
    commands: list[tuple[str, str]] = []

    for component in config.get("components") or []:
        if not isinstance(component, dict):
            continue
        if component.get("type") != "DeterministicStepComponent":
            continue

        for entry in component.get("inputs") or []:
            if isinstance(entry, dict) and isinstance(entry.get("from"), str):
                commands.append((component.get("name", "?"), entry["from"]))

    return commands


MCP_TOOL_NAME_PREFIXES = ("orbit_", "slack_")

# Read off the model rather than restated here, so adding a flow environment automatically
# extends the tests below instead of leaving the new value silently uncovered.
FLOW_ENVIRONMENTS: frozenset[str] = frozenset(
    get_args(FlowConfig.model_fields["environment"].annotation)
)
NON_MCP_ENVIRONMENTS: frozenset[str] = FLOW_ENVIRONMENTS - MCP_AUTO_INJECT_ENVIRONMENTS


def _make_local_prompt_registry() -> LocalPromptRegistry:
    # Same path as the DI container: from_local_yaml registers the ai/features prompt
    # roots (it calls discover_feature_prompts() internally), so includes of moved
    # fragments (e.g. developer/common/...) and SkillGuard's feature-local .jinja
    # bodies resolve without depending on another test having registered them first.
    return LocalPromptRegistry.from_local_yaml(
        prompt_template_factories={},
        model_factories={},
        internal_event_client=Mock(),
        model_limits=Mock(),
        custom_models_enabled=False,
    )


def _load_flow_config(config_path: Path) -> FlowConfig:
    """Parse a config file into the model the flow platform itself uses.

    Deliberately not ``from_yaml_config``: that resolves ``(flow_id, version)`` against
    ``DIRECTORY_PATH``, which neither the synthetic configs in these tests nor a config living
    outside that root can satisfy. Constructing the model directly keeps the sweep working on
    whatever path it was handed, while still going through ``FlowConfig`` validation rather than
    reading loose YAML.

    ``config_from_data`` picks the class as the registry's ``load_config`` does, so a
    ``chat-partial`` file that omits ``routers`` validates as ``PartialFlowConfig``. ``to_config()`` then
    completes it into the config the graph builder reads.
    """
    yaml_content = yaml.safe_load(config_path.read_text()) or {}
    return config_from_data(yaml_content).to_config()


def _iter_entry_names(entries: Any) -> Iterator[str]:
    """Yield each tool name in a ``toolset`` or ``pre_approved_tools`` list.

    An entry is either a plain string or a single-key ``{"tool_name": {options}}`` mapping
    (``FlowGraphBuilder._parse_toolset``, ``filter_pre_approvals_by_policy``).
    """
    for entry in entries or []:
        if isinstance(entry, dict):
            yield from entry
        else:
            yield entry


def _iter_declared_tool_names(config: FlowConfig) -> Iterator[tuple[str, str]]:
    """Yield ``(component_name, tool_name)`` for every tool a config names.

    Reads ``FlowConfig.components`` rather than raw YAML, so a change to how a config is parsed is
    absorbed by the model instead of silently bypassing this sweep. Component bodies are still
    ``dict`` — the model does not type them — so the three key paths below have to be walked by
    hand, matching the three branches of ``FlowGraphBuilder._build_component_params``:

    * ``toolset`` — entries are plain strings or single-key ``{"tool_name": {options}}``
      mappings (``FlowGraphBuilder._parse_toolset``);
    * ``pre_approved_tools`` — same entry forms (``filter_pre_approvals_by_policy``);
    * ``tool_name`` — the scalar tool of a ``DeterministicStepComponent``.

    Collecting only ``toolset`` would leave the other two paths unchecked.
    """
    for component in config.components:
        component_name = component.get("name") or "<unnamed>"

        for key in ("toolset", "pre_approved_tools"):
            for name in _iter_entry_names(component.get(key)):
                yield component_name, name

        tool_name = component.get("tool_name")
        if tool_name:
            yield component_name, tool_name


def _declared_tool_names(config: FlowConfig) -> list[str]:
    return [name for _, name in _iter_declared_tool_names(config)]


def _declared_toolset_names(config: FlowConfig) -> list[str]:
    """Only the names a component lists under ``toolset``.

    Deliberately narrower than :func:`_declared_tool_names`: a deterministic step resolves its own
    scalar ``tool_name``, which is not necessarily a tool an agent in the same flow is granted, so
    it is not a safe toolset to hand a synthesized catalog agent.
    """
    return [
        name
        for component in config.components
        for name in _iter_entry_names(component.get("toolset"))
    ]


def _is_runtime_injected(tool_name: str) -> bool:
    """Whether a name belongs to a tool family registered at runtime rather than statically.

    MCP tools are supplied per-session by Rails and so are absent from a statically built registry. Only flows that opt
    into MCP auto-injection may use them.
    """
    return tool_name.startswith(MCP_TOOL_NAME_PREFIXES)


def _make_config(components: list[dict], environment: str = "ambient") -> FlowConfig:
    """Build a minimal valid ``FlowConfig`` for tests that need a specific component shape.

    ``environment`` is taken as ``str`` because callers parametrize over ``FLOW_ENVIRONMENTS``,
    which is derived from the model at runtime and so is not a static ``Literal`` to mypy.
    """
    return FlowConfig(
        flow=FlowConfigMetadata(entry_point="a_component"),
        components=components,
        routers=[],
        environment=cast(Any, environment),
        version="v1",
    )


def _unresolved_tool_names(
    config: FlowConfig, tools_registry: ToolsRegistry
) -> list[tuple[str, str]]:
    """Return ``(component_name, tool_name)`` for each named tool that resolves to nothing.

    Exactly one name is excused: a runtime-injected tool in a flow whose ``environment`` opts into
    MCP auto-injection, which is supplied per session and so is expected to be absent from a
    statically built registry.

    Everything else is a tool that exists nowhere.
    """
    allows_mcp_tools = config.environment in MCP_AUTO_INJECT_ENVIRONMENTS

    return [
        (component_name, tool_name)
        for component_name, tool_name in _iter_declared_tool_names(config)
        if tools_registry.get(tool_name) is None
        and not (allows_mcp_tools and _is_runtime_injected(tool_name))
    ]


def _registry_flow_id(config_path: Path) -> str:
    return _config_id(config_path).split("/")[0]


@pytest.fixture(scope="module", name="tools_registry_for_flow")
def tools_registry_for_flow_fixture() -> Callable[[str], ToolsRegistry]:
    """Build the dry-run registry as one flow sees it, once per flow id.

    A tool limited to a flow through ``allowed_flows`` is in the registry only for that flow, so the registry a flow's
    config is checked against must carry the flow's own Flow Registry id.
    """
    registries: dict[str, ToolsRegistry] = {}

    def for_flow(registry_flow_id: str) -> ToolsRegistry:
        if registry_flow_id not in registries:
            registries[registry_flow_id] = _make_validation_tools_registry(
                registry_flow_id=registry_flow_id
            )
        return registries[registry_flow_id]

    return for_flow


@pytest.mark.parametrize("env_value", [None, "false", "true"])
def test_validation_registry_resolves_the_support_kb_tool_whatever_the_deployment(
    monkeypatch, env_value
):
    """A deployment that did not opt in to the tool must still validate ``support_assistant/1.0.1``."""
    if env_value is None:
        monkeypatch.delenv("AIGW_SUPPORT_KB_SEARCH__ENABLED", raising=False)
    else:
        monkeypatch.setenv("AIGW_SUPPORT_KB_SEARCH__ENABLED", env_value)

    registry = _make_validation_tools_registry(registry_flow_id="support_assistant")

    assert registry.get("gitlab_support_kb_search") is not None


@pytest.fixture(scope="module", name="tools_registry")
def tools_registry_fixture() -> ToolsRegistry:
    """The registry the dry-run flow validator builds: all privileges, all capabilities, no I/O.

    Reused across every config so the tool instances are constructed once. Membership in this
    registry is the definition of "this tool exists" — see
    ``test_v1_config_tool_names_are_defined_in_the_registry``.
    """
    return _make_validation_tools_registry()


class TestValidateFlowConfigs:
    @pytest.mark.parametrize(
        "config_path",
        V1_CONFIGS,
        ids=_config_id,
    )
    def test_v1_configs(self, config_path: Path):
        self._test_flow_config(config_path)

    @pytest.mark.parametrize(
        "config_path",
        V1_CONFIGS,
        ids=_config_id,
    )
    def test_v1_config_toolset_entries_are_well_formed(self, config_path: Path):
        """Every ``toolset`` entry must be a syntactically valid tool identifier.

        A comma-less YAML flow sequence::

            toolset: [
              read_file
              grep
            ]

        is folded by YAML into a *single* string, ``"read_file grep"``. ``ToolsRegistry.toolset``
        then skips the unrecognised name without raising, so the agent silently starts with no
        tools at all. Nothing else catches this: ``components`` is typed as ``list[dict]`` with no
        per-entry schema, and ``chat-partial`` configs bypass dry-run validation entirely.

        This asserts only on the *shape* of each name.
        ``test_v1_config_tool_names_are_defined_in_the_registry`` checks the names themselves.
        """
        malformed = [
            name
            for name in _declared_tool_names(_load_flow_config(config_path))
            if not TOOL_NAME_PATTERN.fullmatch(name)
        ]

        assert not malformed, (
            f"{_config_id(config_path)} declares malformed tool names: "
            f"{malformed}. Tool names must match {TOOL_NAME_PATTERN.pattern}. An entry containing "
            f"spaces usually means the toolset was written as a comma-less YAML flow sequence "
            f"(`toolset: [a\\n b]`), which folds into one string — use a block sequence instead."
        )

    def test_at_least_one_config_declares_include(self):
        """Guard the parametrisation below: an empty list would silently cover nothing."""
        assert V1_CATALOG_ITEM_CONFIGS

    @pytest.mark.parametrize(
        "config_path",
        V1_CATALOG_ITEM_CONFIGS,
        ids=lambda p: f"{p.parent.name}/{p.stem}",
    )
    def test_v1_configs_bind_catalog_items(
        self, config_path: Path, workspace_agents_flag
    ):
        """Items reach the graph: one component per item, claimed by one coordinator.

        Compiling proves the components build, not that they were attached. A config
        that lost its wildcard `subagents` entry drops the items and still compiles
        unless its prompt happens to read `has_workspace_agents`.
        """
        config = _load_flow_config(config_path)
        items = CatalogItems(
            workspace_agents=[
                WorkspaceAgent(
                    name="tester", description="Runs tests.", prompt="Be terse."
                )
            ]
        )
        authored = {component["name"] for component in config.components}

        bound = bind_catalog_items(
            config.components, config.include, items, Mock(spec=ToolsRegistry)
        )

        synthesized = [c["name"] for c in bound if c["name"] not in authored]
        assert len(synthesized) == 1

        coordinators = [
            c["name"]
            for c in bound
            if {"name": synthesized[0]} in (c.get("subagents") or [])
        ]
        assert len(coordinators) == 1

    @pytest.mark.parametrize(
        "config_path",
        V1_CATALOG_ITEM_CONFIGS,
        ids=lambda p: f"{p.parent.name}/{p.stem}",
    )
    def test_v1_configs_compile_with_catalog_items(
        self, config_path: Path, workspace_agents_flag
    ):
        """A config declaring `include` must also compile with items attached.

        ``test_v1_configs`` only ever builds the authored components. The synthesized
        subagents and the promoted supervisor exist only once a request carries items,
        so a flow whose prompt cannot build them would otherwise reach production
        unbuilt.
        """
        # Tools the config already declares, so resolution is exercised against names
        # this flow is known to allow.
        config = _load_flow_config(config_path)
        toolset = _declared_toolset_names(config)[:1]
        items = CatalogItems(
            workspace_agents=[
                WorkspaceAgent(
                    name="tester",
                    description="Runs tests.",
                    toolset=toolset,
                    prompt="Be terse.",
                ),
                WorkspaceAgent(
                    name="reviewer",
                    description="Reviews changes.",
                    prompt="Be picky.",
                ),
            ]
        )

        DryRunFlowValidator(
            config=config,
            prompt_registry=_make_local_prompt_registry(),
            # Spec'd: a bare Mock fails Router's pydantic field, so a config with
            # a conditional router could not reach compilation at all.
            internal_event_client=Mock(spec=InternalEventsClient),
            catalog_items=items,
        ).validate()

    @pytest.mark.parametrize(
        "config_path",
        V1_FLOW_BUILDER_CONFIGS,
        ids=_config_id,
    )
    def test_v1_config_edges_from_the_built_routers_match_the_config(
        self, config_path: Path
    ):
        """The loop check reads the built routers, so they must declare the edges the config wrote.

        ``declared_edges`` reads the raw router entries. If the two disagree for a shipped flow, the
        ``RECURSION_LIMIT`` floor could drop without an error.
        """
        config = _load_flow_config(config_path)

        with patch(f"{_GRAPH_BUILDER}._edges", wraps=_edges) as spy:
            DryRunFlowValidator(
                config=config,
                prompt_registry=_make_local_prompt_registry(),
                internal_event_client=Mock(spec=InternalEventsClient),
            ).validate()

        (built_routers,) = spy.call_args.args
        assert _edges(built_routers) == declared_edges(config.routers)

    @pytest.mark.parametrize(
        "config_path",
        V1_CONFIGS,
        ids=_config_id,
    )
    def test_v1_config_tool_names_are_defined_in_the_registry(
        self,
        config_path: Path,
        tools_registry_for_flow: Callable[[str], ToolsRegistry],
    ):
        """Every tool a config names must be a tool that actually exists.

        ``ToolsRegistry.toolset`` skips a name it does not recognise instead of raising, so a
        misspelled tool is dropped at flow-build time with no error and no warning — the flow ships
        and runs, just without that capability. That is how ``security_review`` ran for months
        declaring ``blob_search`` when the registered name is ``gitlab_blob_search``
        (gitlab-org/gitlab#627166), and how a since-removed flow came to declare a
        ``gitlab_api_post`` that was never written (#2802, fixed by !6789 — this sweep is what
        found it).

        Nothing else catches this class of typo. ``DeterministicStepComponent`` does raise on an
        unresolvable ``tool_name``, but ``AgentComponent`` performs no declared-vs-resolved check,
        and dry-run validation does not compare declared names against the registry.

        The registry here is the one ``DryRunFlowValidator`` uses: every agent privilege granted
        and every client capability enabled, with the flow's own registry id so a tool limited to
        that flow is kept, so an unresolved name means "no such tool anywhere", never "this tool
        was not granted to this flow".
        """
        unresolved = _unresolved_tool_names(
            _load_flow_config(config_path),
            tools_registry_for_flow(_registry_flow_id(config_path)),
        )

        offenders = ", ".join(
            f"{tool_name!r} (component {component_name!r})"
            for component_name, tool_name in unresolved
        )

        assert not unresolved, (
            f"{_config_id(config_path)} names tools that are not defined in the registry: "
            f"{offenders}. "
            f"Each is silently dropped at flow-build time, so the component runs without it. "
            f"Fix the spelling to match the tool's registered `name`. If instead this is an "
            f"MCP tool registered at runtime, add its prefix to MCP_TOOL_NAME_PREFIXES — and "
            f"note that only flows whose environment is one of "
            f"{sorted(MCP_AUTO_INJECT_ENVIRONMENTS)} may use one."
        )

    @staticmethod
    def _test_flow_config(config_path: Path):
        registry = _make_local_prompt_registry()
        validator = FlowValidator(prompt_registry=registry)

        error = None
        try:
            # Loaded the way the registry loads it, so validation sees the identity a registry file carries at
            # runtime. A config written outside this repository has none, and is validated from text instead.
            flow_id, version = _config_id(config_path).split("/")
            data = yaml.safe_load(config_path.read_text())
            # Through the schema, which picks the class for the environment: a chat-partial config may omit `flow`
            # and `routers`, which only its partial class allows.
            validator.validate_config(
                load_config_file(data["version"], config_path, flow_id, version)
            )
        except (
            MissingInputVariablesError,
            ExtraInputVariablesError,
            ValueError,
        ) as exc:
            error = exc

        if error is not None:
            pytest.fail(f"validate_flow raised:\n{error}", pytrace=False)


class TestRuntimeInjectedToolExemption:
    """Direct coverage for the escape hatch that lets MCP tool names go unresolved.

    The sweep exercises this branch only through whichever shipped configs happen to declare
    ``orbit_*`` tools today — currently ``orbit_agent`` and ``analytics_agent``. If those configs
    are renamed, retired, or moved to a different environment, the branch would keep passing while
    testing nothing. These synthetic configs pin the contract regardless of what ships.
    """

    UNKNOWN_MCP_TOOL = "orbit_query_graph"
    UNKNOWN_PLAIN_TOOL = "read_fil"
    DEFINED_TOOL = "read_file"

    @staticmethod
    def _config(environment: str, tool_name: str) -> FlowConfig:
        return _make_config(
            [{"name": "a_component", "toolset": [tool_name]}], environment=environment
        )

    @pytest.mark.parametrize("environment", sorted(MCP_AUTO_INJECT_ENVIRONMENTS))
    def test_mcp_name_is_excused_in_a_flow_that_injects_mcp_tools(
        self, tools_registry: ToolsRegistry, environment: str
    ):
        config = self._config(environment, self.UNKNOWN_MCP_TOOL)

        assert _unresolved_tool_names(config, tools_registry) == []

    @pytest.mark.parametrize("environment", sorted(NON_MCP_ENVIRONMENTS))
    def test_mcp_name_is_still_flagged_in_a_flow_that_does_not(
        self, tools_registry: ToolsRegistry, environment: str
    ):
        """The exemption is scoped to the environment, not granted to the prefix globally."""
        config = self._config(environment, self.UNKNOWN_MCP_TOOL)

        assert _unresolved_tool_names(config, tools_registry) == [
            ("a_component", self.UNKNOWN_MCP_TOOL)
        ]

    @pytest.mark.parametrize("environment", sorted(FLOW_ENVIRONMENTS))
    def test_ordinary_typo_is_flagged_in_every_environment(
        self, tools_registry: ToolsRegistry, environment: str
    ):
        """Opting into MCP injection must not exempt a flow's non-MCP tool names."""
        config = self._config(environment, self.UNKNOWN_PLAIN_TOOL)

        assert _unresolved_tool_names(config, tools_registry) == [
            ("a_component", self.UNKNOWN_PLAIN_TOOL)
        ]

    @pytest.mark.parametrize("environment", sorted(FLOW_ENVIRONMENTS))
    def test_a_real_tool_is_never_flagged(
        self, tools_registry: ToolsRegistry, environment: str
    ):
        """Positive control: the check must not simply flag everything it is shown."""
        config = self._config(environment, self.DEFINED_TOOL)

        assert _unresolved_tool_names(config, tools_registry) == []

    def test_environment_sets_are_derived_from_the_model(self):
        """The split must stay exhaustive, or a whole environment goes untested in silence.

        Both halves are asserted non-empty because both are parametrize sources in this class: an
        empty one collects zero cases and reports as a pass, so the set emptying out is precisely
        the failure this guard has to catch.
        """
        assert MCP_AUTO_INJECT_ENVIRONMENTS
        assert NON_MCP_ENVIRONMENTS
        assert MCP_AUTO_INJECT_ENVIRONMENTS <= FLOW_ENVIRONMENTS
        assert NON_MCP_ENVIRONMENTS | MCP_AUTO_INJECT_ENVIRONMENTS == FLOW_ENVIRONMENTS

    @pytest.mark.parametrize(
        ("tool_name", "expected"),
        [
            pytest.param("orbit_query_graph", True, id="mcp_prefix"),
            pytest.param("orbit_", True, id="bare_prefix"),
            pytest.param("read_file", False, id="ordinary_tool"),
            pytest.param("gitlab_api_post", False, id="unknown_ordinary_tool"),
            pytest.param("my_orbit_tool", False, id="prefix_must_be_leading"),
            pytest.param("Orbit_query_graph", False, id="prefix_is_case_sensitive"),
        ],
    )
    def test_is_runtime_injected(self, tool_name: str, expected: bool):
        assert _is_runtime_injected(tool_name) is expected


class TestExperimentalFlowConfigGraphs:
    """Structural checks for the ``experimental`` configs, which nothing else covers.

    ``TestValidateFlowConfigs`` sweeps ``v1`` only — ``V1_CONFIGS`` globs the v1
    ``DIRECTORY_PATH``, and ``experimental`` has its own. It also cannot simply be pointed at
    ``experimental``: ``FlowValidator.validate_dict`` dispatches the dry run on
    ``case V1FlowConfig()``, and ``experimental.FlowConfig`` is a *sibling* of that class
    (both extend ``BaseFlowConfig``), not a subclass, so every experimental config would take
    ``case _`` and raise ``NotImplementedError``.

    Experimental configs therefore get Pydantic validation plus ``flow_factory``'s
    prompt-security scan and nothing more. ``components`` is typed ``list[dict]`` with no
    per-entry schema, so neither invariant below is checked anywhere:

    * ``flow.entry_point`` naming a component that exists — ``Flow._compile`` does
      ``components[self._config.flow.entry_point]``
    * routers naming components that exist — ``Flow._build_routers`` does
      ``components[router_config["from"]]``

    Both are a ``KeyError`` at flow-compile time, which in production means the flow fails when
    a user triggers it.
    """

    @pytest.mark.parametrize(
        "config_path",
        EXPERIMENTAL_CONFIGS,
        ids=lambda p: f"{p.parent.name}/{p.stem}",
    )
    def test_entry_point_names_a_declared_component(self, config_path: Path):
        config = yaml.safe_load(config_path.read_text()) or {}
        entry_point = (config.get("flow") or {}).get("entry_point")
        declared = _component_names(config)

        assert entry_point in declared, (
            f"{config_path.parent.name}/{config_path.stem} has entry_point "
            f"{entry_point!r}, which is not a declared component. Declared: "
            f"{sorted(declared)}."
        )

    @pytest.mark.parametrize(
        "config_path",
        EXPERIMENTAL_CONFIGS,
        ids=lambda p: f"{p.parent.name}/{p.stem}",
    )
    def test_routers_reference_declared_components(self, config_path: Path):
        config = yaml.safe_load(config_path.read_text()) or {}
        declared = _component_names(config)
        reachable = declared | {TERMINAL_COMPONENT}

        dangling: list[str] = []
        for router in config.get("routers") or []:
            if router.get("from") not in declared:
                dangling.append(f"from={router.get('from')!r}")
            dangling.extend(
                f"to={target!r}"
                for target in _router_targets(router)
                if target not in reachable
            )

        assert not dangling, (
            f"{config_path.parent.name}/{config_path.stem} has routers referencing "
            f"unknown components: {dangling}. Valid targets: {sorted(reachable)}."
        )


class TestNoCredentialsInFlowCommands:
    """Regression guard for #2778 — a credential must never reach a shell command as data.

    Three configs carried a ``git_setup`` step that built
    ``https://oauth:${DUO_WORKFLOW_GIT_HTTP_PASSWORD}@host/path.git`` and ran
    ``git remote set-url origin`` with it, writing the DAP OAuth token into ``.git/config``
    and surfacing it in ``git remote -v``.

    The fix keeps ``git_setup`` but hands the token over through a host-scoped
    ``credential.<url>.helper`` instead, which stores the variable *reference*. So the rule is
    not "never name a credential" — it is "never put one in a URL, and name one nowhere except
    a credential helper".
    """

    @pytest.mark.parametrize("config_path", ALL_CONFIGS, ids=_qualified_config_id)
    def test_no_credential_in_a_url(self, config_path: Path):
        offenders = [
            f"{name}: {value}"
            for name, value in _deterministic_step_commands(
                yaml.safe_load(config_path.read_text()) or {}
            )
            if CREDENTIAL_IN_URL_PATTERN.search(value)
        ]

        assert not offenders, (
            f"{_qualified_config_id(config_path)} interpolates a credential into a URL: "
            f"{offenders}. This writes the token into .git/config. Set a credential-free "
            f"remote and install a credential.<url>.helper instead."
        )

    @pytest.mark.parametrize("config_path", ALL_CONFIGS, ids=_qualified_config_id)
    def test_credentials_are_named_only_inside_a_credential_helper(
        self, config_path: Path
    ):
        offenders = [
            f"{name}: {value}"
            for name, value in _deterministic_step_commands(
                yaml.safe_load(config_path.read_text()) or {}
            )
            if CREDENTIAL_VAR_PATTERN.search(value)
            and not CREDENTIAL_HELPER_PATTERN.search(value)
        ]

        assert not offenders, (
            f"{_qualified_config_id(config_path)} names a credential outside a credential "
            f"helper: {offenders}. Let git fetch it via credential.<url>.helper rather than "
            f"handling the value in the command."
        )


class TestCredentialPatterns:
    """Direct coverage for the two regexes above.

    The sweeps only ever see what ships today, so once the configs are clean both would keep passing if a pattern
    stopped matching anything at all. These pin them against the actual pre-fix payload, which is the case that matters.
    """

    # Verbatim from ``git_setup`` before #2778 was fixed.
    PRE_FIX_COMMAND = (
        'proto="${DUO_WORKFLOW_GIT_HTTP_BASE_URL:?DUO_WORKFLOW_GIT_HTTP_BASE_URL is not set}"; '
        'proto="${proto%%://*}"; host="${DUO_WORKFLOW_GIT_HTTP_BASE_URL#*://}"; '
        'repo_url="${proto}://oauth:${DUO_WORKFLOW_GIT_HTTP_PASSWORD:?DUO_WORKFLOW_GIT_HTTP_PASSWORD is not set}'
        '@${host%/}/${GITLAB_PROJECT_PATH:?GITLAB_PROJECT_PATH is not set}.git"; '
        'git remote set-url origin "${repo_url}"'
    )

    # The replacement: a user-only remote plus a host-scoped helper behind an empty-value reset.
    POST_FIX_COMMAND = (
        'base="${DUO_WORKFLOW_GIT_HTTP_BASE_URL:?DUO_WORKFLOW_GIT_HTTP_BASE_URL is not set}"; '
        'base="${base%/}"; proto="${base%%://*}"; rest="${base#*://}"; host="${rest%%/*}"; '
        'git remote set-url origin "${proto}://oauth@${rest}/${GITLAB_PROJECT_PATH:?GITLAB_PROJECT_PATH is not set}.git"; '
        'git config "http.${proto}://${host}.proactiveAuth" basic; '
        'git config --replace-all "credential.${proto}://${host}.helper" ""; '
        'git config --add "credential.${proto}://${host}.helper" '
        '\'!f() { [ "$1" = get ] || exit 0; '
        '[ -n "${DUO_WORKFLOW_GIT_HTTP_PASSWORD}" ] || exit 1; '
        'echo username=oauth; echo "password=${DUO_WORKFLOW_GIT_HTTP_PASSWORD}"; }; f\''
    )

    def test_pre_fix_payload_is_caught(self):
        """The spaces in ``${VAR:?VAR is not set}`` sit inside the userinfo half, so a naive ``://[^@]*:[^@]*@`` shape
        match is not enough."""
        assert CREDENTIAL_IN_URL_PATTERN.search(self.PRE_FIX_COMMAND)

    def test_post_fix_command_is_clean(self):
        assert not CREDENTIAL_IN_URL_PATTERN.search(self.POST_FIX_COMMAND)

    def test_post_fix_command_names_its_credential_inside_a_helper(self):
        assert CREDENTIAL_VAR_PATTERN.search(self.POST_FIX_COMMAND)
        assert CREDENTIAL_HELPER_PATTERN.search(self.POST_FIX_COMMAND)

    def test_pre_fix_payload_has_no_helper_to_excuse_it(self):
        assert CREDENTIAL_VAR_PATTERN.search(self.PRE_FIX_COMMAND)
        assert not CREDENTIAL_HELPER_PATTERN.search(self.PRE_FIX_COMMAND)

    @pytest.mark.parametrize(
        "command",
        [
            pytest.param('curl -H "PRIVATE-TOKEN: $GITLAB_TOKEN" "$url"', id="header"),
            pytest.param("export SECRET_KEY=${MY_SECRET}", id="export"),
        ],
    )
    def test_credential_outside_a_helper_is_flagged(self, command: str):
        """The helper exemption must not become a blanket licence to name a credential."""
        assert CREDENTIAL_VAR_PATTERN.search(command)
        assert not CREDENTIAL_HELPER_PATTERN.search(command)

    def test_ordinary_url_is_not_flagged(self):
        assert not CREDENTIAL_IN_URL_PATTERN.search(
            'git clone "https://gitlab.com/${GITLAB_PROJECT_PATH}.git"'
        )

    def test_user_only_url_is_not_flagged(self):
        """A username without a password is not a credential, and ``git_setup`` relies on one."""
        assert not CREDENTIAL_IN_URL_PATTERN.search(
            'git remote set-url origin "https://oauth@gitlab.com/${GITLAB_PROJECT_PATH}.git"'
        )


GIT_SETUP_CONFIGS = [
    config_path
    for config_path in ALL_CONFIGS
    if any(
        name == "git_setup"
        for name, _ in _deterministic_step_commands(
            yaml.safe_load(config_path.read_text()) or {}
        )
    )
]

JOB_TOKEN = "JOB-TOKEN"
OAUTH_TOKEN = "OAUTH-TOKEN"
PROJECT_PATH = "group/proj"

# The CI_JOB_TOKEN helper the runner writes when FF_GIT_URLS_WITHOUT_TOKENS is on
# (gitlab-runner shells/abstract.go, SetupGitCredHelper).
RUNNER_JOB_TOKEN_HELPER = (
    '!f(){ if [ "$1" = "get" ] ; then echo "password=${CI_JOB_TOKEN}" ; fi ; } ; f'
)


def _git(repo: Path, *args: str, stdin: str | None = None) -> str:
    return subprocess.run(
        ["git", *args],
        cwd=repo,
        input=stdin,
        check=True,
        capture_output=True,
        text=True,
    ).stdout


def _install_runner_git_config(repo: Path, base: str, runner: str) -> None:
    """Reproduce the git config the runner leaves in the build directory before the flow starts."""
    proto, rest = base.split("://", 1)
    plain_url = f"{base}/{PROJECT_PATH}.git"
    job_token_base = f"{proto}://gitlab-ci-token:{JOB_TOKEN}@{rest}"
    ext_conf = str(repo.parent / ".gitlab-runner.ext.conf")

    if runner == "pre-18.6":
        _git(repo, "remote", "add", "origin", f"{job_token_base}/{PROJECT_PATH}.git")
        return

    def ext(*args: str) -> None:
        _git(repo, "config", "-f", ext_conf, *args)

    if runner == "18.6+":
        # FF_GIT_URLS_WITHOUT_TOKENS off, the default: a host-wide insteadOf puts the job token
        # back into any credential-free URL for the host (setupExternalGitConfig).
        ext("--add", f"url.{job_token_base}/{PROJECT_PATH}.git.insteadOf", plain_url)
        ext("--add", f"url.{job_token_base}.insteadOf", base)
    else:
        # FF_GIT_URLS_WITHOUT_TOKENS on: a reset, then the job-token helper, at the host scope.
        ext("--add", f"credential.{base}.helper", "")
        ext("--add", f"credential.{base}.helper", RUNNER_JOB_TOKEN_HELPER)
        ext(f"credential.{base}.username", "gitlab-ci-token")

    _git(repo, "config", "include.path", ext_conf)
    _git(repo, "remote", "add", "origin", plain_url)


@pytest.mark.skipif(shutil.which("git") is None, reason="needs a real git")
class TestGitSetupAgainstRunnerConfig:
    """``git_setup`` must authenticate as the DWS OAuth token under every runner git setup.

    The runner configures git before the flow runs, and that config outranks anything a flow
    step appends to ``.git/config``. On runner 18.6+ a credential-free ``origin`` is rewritten
    back to ``CI_JOB_TOKEN``, and with FF_GIT_URLS_WITHOUT_TOKENS the runner's job-token helper
    answers first. The job token cannot push, so either one breaks the flow.
    """

    @pytest.mark.parametrize(
        "base", ["https://gitlab.test", "https://gitlab.test/gitlab/"]
    )
    @pytest.mark.parametrize(
        "runner", ["pre-18.6", "18.6+", "ff-git-urls-without-tokens"]
    )
    @pytest.mark.parametrize("config_path", GIT_SETUP_CONFIGS, ids=_qualified_config_id)
    def test_pushes_with_the_oauth_token(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        config_path: Path,
        runner: str,
        base: str,
    ):
        command = dict(
            _deterministic_step_commands(yaml.safe_load(config_path.read_text()))
        )["git_setup"]
        for name in (
            "GIT_CONFIG_COUNT",
            "GIT_CONFIG_PARAMETERS",
            "GIT_DIR",
            "GIT_WORK_TREE",
        ):
            monkeypatch.delenv(name, raising=False)
        for name, value in {
            "HOME": str(tmp_path),
            "GIT_CONFIG_NOSYSTEM": "1",
            "GIT_CONFIG_GLOBAL": os.devnull,
            "GIT_TERMINAL_PROMPT": "0",
            "CI_JOB_TOKEN": JOB_TOKEN,
            "DUO_WORKFLOW_GIT_HTTP_BASE_URL": base,
            "GITLAB_PROJECT_PATH": PROJECT_PATH,
            "DUO_WORKFLOW_GIT_HTTP_PASSWORD": OAUTH_TOKEN,
        }.items():
            monkeypatch.setenv(name, value)
        repo = tmp_path / "repo"
        repo.mkdir()
        _git(repo, "init", "-q")
        _install_runner_git_config(repo, base.rstrip("/"), runner)

        subprocess.run(["sh", "-c", command], cwd=repo, check=True)

        # get-url applies insteadOf rewrites, so this is the URL git actually talks to.
        push_url = _git(repo, "remote", "get-url", "--push", "origin").strip()
        credential = _git(repo, "credential", "fill", stdin=f"url={push_url}\n\n")

        assert JOB_TOKEN not in push_url and OAUTH_TOKEN not in push_url, push_url
        assert "username=oauth\n" in credential, credential
        assert f"password={OAUTH_TOKEN}\n" in credential, credential
        assert OAUTH_TOKEN not in (repo / ".git" / "config").read_text()


def _component(config: FlowConfig, name: str) -> dict:
    return next(
        component for component in config.components if component["name"] == name
    )


class TestFixPipelineConfigVersions:
    @pytest.mark.parametrize("version", ["1.0.0", "1.0.1", "1.0.2"])
    def test_existing_versions_keep_original_bootstrap(self, version: str):
        config = FlowConfig.from_yaml_config("fix_pipeline", version)
        context_component = _component(config, "fix_pipeline_context")

        assert config.flow.entry_point == "fetch_failing_bridge_jobs"
        assert all(
            component["name"] != "fetch_failing_jobs" for component in config.components
        )
        assert context_component["prompt_version"] == "^1.0.0"
        assert all(
            input_["as"] != "failing_jobs" for input_ in context_component["inputs"]
        )

    @pytest.mark.parametrize("version", ["1.0.3", "1.0.4"])
    def test_patch_version_uses_deterministic_failing_jobs_bootstrap(
        self, version: str
    ):
        config = FlowConfig.from_yaml_config("fix_pipeline", version)
        context_component = _component(config, "fix_pipeline_context")

        assert config.flow.entry_point == "fetch_failing_jobs"
        assert _component(config, "fetch_failing_jobs")["tool_name"] == (
            "get_pipeline_failing_jobs"
        )
        assert {
            "from": "context:fetch_failing_jobs.tool_responses",
            "as": "failing_jobs",
        } in context_component["inputs"]
        assert {
            "from": "fetch_failing_jobs",
            "to": "fetch_failing_bridge_jobs",
        } in config.routers

    @pytest.mark.parametrize(
        ("version", "expected_prompt_version"),
        [("1.0.3", "2.0.0"), ("1.0.4", "2.0.1")],
    )
    def test_flow_versions_pin_context_prompt_exactly(
        self, version: str, expected_prompt_version: str
    ):
        """Each flow version must resolve to one prompt version.

        A caret range would let a newer prompt leak into an older flow, so per-version LLM call counts could no longer
        be attributed to the flow version that produced them.
        """
        context_component = _component(
            FlowConfig.from_yaml_config("fix_pipeline", version),
            "fix_pipeline_context",
        )

        assert context_component["prompt_version"] == expected_prompt_version

    @pytest.mark.parametrize(
        ("prompt", "expected_categories_version"),
        [
            (
                "ai_gateway/prompts/definitions/fix_pipeline_context/system/2.0.1.jinja",
                "1.0.1",
            ),
            (
                "ai_gateway/prompts/definitions/fix_pipeline_context/system/2.0.0.jinja",
                "1.0.0",
            ),
            (
                "ai_gateway/prompts/definitions/fix_pipeline_context/system/1.0.0.jinja",
                "1.0.0",
            ),
            (
                "ai/features/pipeline/fix_pipeline/prompts/experiment/system/1.0.0.jinja",
                "1.0.1",
            ),
        ],
    )
    def test_failure_categories_partial_is_versioned_per_prompt(
        self, prompt: str, expected_categories_version: str
    ):
        """The partial is shared, so a new revision must be cut rather than edited in place."""
        include = f"fix_pipeline_failure_categories/{expected_categories_version}.jinja"

        assert include in Path(prompt).read_text()

    @pytest.mark.parametrize(
        ("prompt_version", "has_failing_jobs"),
        [("^1.0.0", False), ("2.0.0", True), ("2.0.1", True)],
    )
    def test_prompt_versions_have_expected_contract(
        self, prompt_version: str, has_failing_jobs: bool
    ):
        variables = _make_local_prompt_registry().get_required_variables(
            "fix_pipeline_context", prompt_version=prompt_version
        )

        assert ("failing_jobs" in variables) is has_failing_jobs


class TestDeclaredToolNames:
    """Direct coverage for ``_declared_tool_names``.

    The sweep above only ever sees the entry forms that shipped configs happen to use. No config
    currently uses the single-key mapping form, so the ``isinstance(entry, dict)`` branch — and the
    malformed-name path for mapping keys — would otherwise never execute, and a regression in either
    would go unnoticed until a config started using that form.
    """

    @pytest.mark.parametrize(
        "components,expected",
        [
            pytest.param(
                [{"toolset": ["read_file", "grep"]}],
                ["read_file", "grep"],
                id="string_entries",
            ),
            pytest.param(
                [{"toolset": [{"read_file": {"max_bytes": 1024}}, {"grep": {}}]}],
                ["read_file", "grep"],
                id="mapping_entries",
            ),
            pytest.param(
                [{"toolset": ["read_file", {"grep": {"flags": "-i"}}]}],
                ["read_file", "grep"],
                id="mixed_entries",
            ),
            pytest.param(
                [{"toolset": ["read_file"]}, {"toolset": [{"grep": {}}]}],
                ["read_file", "grep"],
                id="across_components",
            ),
            pytest.param([{"name": "no_toolset_key"}], [], id="toolset_absent"),
            pytest.param([{"toolset": None}], [], id="toolset_null"),
            pytest.param([], [], id="no_components"),
            pytest.param(
                [{"tool_name": "get_pipeline_failing_jobs"}],
                ["get_pipeline_failing_jobs"],
                id="deterministic_step_tool_name",
            ),
            pytest.param([{"tool_name": None}], [], id="tool_name_null"),
            pytest.param(
                [{"pre_approved_tools": ["todo_write", {"grep": {"flags": "-i"}}]}],
                ["todo_write", "grep"],
                id="pre_approved_tools",
            ),
            pytest.param(
                [{"pre_approved_tools": None}], [], id="pre_approved_tools_null"
            ),
            pytest.param(
                [
                    {
                        "toolset": ["read_file"],
                        "pre_approved_tools": ["todo_write"],
                        "tool_name": "grep",
                    }
                ],
                ["read_file", "todo_write", "grep"],
                id="all_three_key_paths",
            ),
        ],
    )
    def test_collects_names_from_every_key_path(self, components, expected):
        assert _declared_tool_names(_make_config(components)) == expected

    @pytest.mark.parametrize(
        ("document", "missing"),
        [
            pytest.param("", "flow", id="empty_document"),
            pytest.param("components: null\n", "flow", id="components_null"),
            pytest.param(
                "flow: {}\nrouters: []\nenvironment: ambient\nversion: v1\n",
                "components",
                id="components_absent",
            ),
        ],
    )
    def test_malformed_documents_are_rejected_by_the_model(
        self, tmp_path: Path, document: str, missing: str
    ):
        """A config that cannot be a flow fails loudly at parse time.

        Previously these produced an empty tool list and the sweep passed vacuously. Routing
        through ``FlowConfig`` turns them into a validation error naming the missing field.
        """
        config_path = tmp_path / "flow.yml"
        config_path.write_text(document)

        with pytest.raises(ValidationError) as excinfo:
            _load_flow_config(config_path)

        assert missing in str(excinfo.value)

    @pytest.mark.parametrize(
        "entry",
        [
            pytest.param("read_file grep", id="folded_string_entry"),
            pytest.param({"read_file grep": {}}, id="folded_mapping_key"),
        ],
    )
    def test_folded_entries_are_detected_as_malformed(self, entry):
        """A comma-less flow sequence folds into one space-separated name, in either entry form."""
        names = _declared_tool_names(_make_config([{"toolset": [entry]}]))

        assert [name for name in names if not TOOL_NAME_PATTERN.fullmatch(name)] == [
            "read_file grep"
        ]

    @pytest.mark.parametrize(
        "entry",
        [
            pytest.param("read_file", id="string_entry"),
            pytest.param({"read_file": {"max_bytes": 1024}}, id="mapping_entry"),
        ],
    )
    def test_well_formed_entries_are_not_flagged(self, entry):
        names = _declared_tool_names(_make_config([{"toolset": [entry]}]))

        assert names == ["read_file"]
        assert all(TOOL_NAME_PATTERN.fullmatch(name) for name in names)


class TestFixPipelineConfig:
    @staticmethod
    def _config() -> FlowConfig:
        return FlowConfig.from_yaml_config("fix_pipeline", "1.0.2")

    def test_merge_request_author_id_is_optional(self):
        config = self._config()
        schema = config.input_json_schemas_by_category()["merge_request"]

        assert schema["properties"]["author_id"] == {
            "type": "string",
            "description": "ID of the Merge Request author",
        }
        assert "author_id" not in schema["required"]

    def test_create_new_mr_receives_merge_request_author_id(self):
        config = self._config()
        component = next(
            component
            for component in config.components
            if component["name"] == "fix_pipeline_create_new_mr"
        )

        assert {
            "from": "context:inputs.merge_request.author_id",
            "as": "merge_request_author_id",
            "optional": True,
        } in component["inputs"]

    def test_changed_prompts_use_exact_versions(self):
        config = self._config()
        components = {component["name"]: component for component in config.components}

        assert components["fix_pipeline_create_new_mr"]["prompt_version"] == "1.0.2"
        assert components["fix_pipeline_new_mr_comment"]["prompt_version"] == "1.0.2"

    def test_new_mr_comment_reuses_existing_context_without_user_lookup(self):
        config = self._config()
        component = next(
            component
            for component in config.components
            if component["name"] == "fix_pipeline_new_mr_comment"
        )

        assert component["toolset"] == ["create_merge_request_note"]
        assert {
            "from": "context:inputs.merge_request.url",
            "as": "merge_request_url",
            "optional": True,
        } in component["inputs"]
        assert not any(
            component_input["as"] == "session_owner_id"
            for component_input in component["inputs"]
        )

    @pytest.mark.parametrize("version", ["1.0.0", "1.0.1"])
    def test_historical_flows_pin_changed_prompts(self, version: str):
        config = FlowConfig.from_yaml_config("fix_pipeline", version)
        components = {component["name"]: component for component in config.components}

        assert components["fix_pipeline_create_new_mr"]["prompt_version"] == "1.0.0"
        assert components["fix_pipeline_new_mr_comment"]["prompt_version"] == "1.0.0"
