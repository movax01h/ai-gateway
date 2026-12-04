"""Guard for the auto mode classifier in the shipped developer flows: only 2.1.0-interactive and 4.0.0 review promoted
calls."""

from pathlib import Path
from typing import Optional
from unittest.mock import Mock, patch

import pytest

from ai_gateway.prompts.registry import LocalPromptRegistry
from duo_workflow_service.agent_platform.constants import AUTO_MODE_CLASSIFIER_FLOWS
from duo_workflow_service.agent_platform.utils.validation import FlowValidator
from duo_workflow_service.agent_platform.v1.catalog import CatalogItems
from duo_workflow_service.agent_platform.v1.catalog.items.workspace_agent import (
    WorkspaceAgent,
)
from duo_workflow_service.agent_platform.v1.components.agent.component import (
    AgentComponentBase,
)
from duo_workflow_service.agent_platform.v1.components.agent.tool_approval_classifier import (
    TOOL_APPROVAL_REVIEWER_NAME,
    ToolApprovalBackendName,
    ToolApprovalClassifier,
)
from duo_workflow_service.agent_platform.v1.flows.flow_config import (
    load_config,
    load_config_file,
)
from duo_workflow_service.agent_platform.v1.flows.validation import (
    DryRunFlowValidator,
)
from duo_workflow_service.components.tools_registry import ToolsRegistry
from lib.feature_flags.context import FeatureFlag, current_feature_flag_context
from lib.internal_events.client import InternalEventsClient

CONFIG_DIR = Path(__file__).parent.parent / "config"
REVIEWED_VERSION = "2.1.0-interactive"
# Takes over from 2.1.0-interactive while `duo_cli_developer_4` is on.
DEVELOPER_4_VERSION = "4.0.0"
WORKSPACE_AGENT = "workspace/agents/tester"


def _registry() -> LocalPromptRegistry:
    return LocalPromptRegistry.from_local_yaml(
        prompt_template_factories={},
        model_factories={},
        internal_event_client=Mock(),
        model_limits=Mock(),
        custom_models_enabled=False,
    )


def _validate(
    validate,
    *,
    flags: tuple[FeatureFlag, ...] = (FeatureFlag.DUO_AUTO_MODE_CLASSIFIER,),
    mcp_tool_names: tuple[str, ...] = (),
) -> dict[str, Optional[ToolApprovalClassifier]]:
    """Run ``validate`` with ``flags`` on, and return the classifier each component built, by component name.

    ``validate`` gets a ``FlowValidator``; :func:`_build_registry_flow` ignores it.
    """
    built: dict[str, Optional[ToolApprovalClassifier]] = {}
    original = AgentComponentBase._build_tool_approval_classifier

    def _record(self):
        classifier = original(self)
        built[self.name] = classifier
        return classifier

    token = current_feature_flag_context.set({flag.value for flag in flags})
    try:
        with (
            patch.object(
                AgentComponentBase, "_build_tool_approval_classifier", _record
            ),
            patch.object(
                ToolsRegistry, "mcp_tool_names", return_value=list(mcp_tool_names)
            ),
        ):
            validate(FlowValidator(prompt_registry=_registry()))
    finally:
        current_feature_flag_context.reset(token)
    return built


def _validate_registry_flow(version: str, **kwargs) -> dict:
    """Validate a shipped developer flow as the registry loads it, with its registry identity."""
    config = load_config_file(CONFIG_DIR / f"{version}.yml", "developer", version)
    return _validate(lambda validator: validator.validate_config(config), **kwargs)


def _build_registry_flow(
    version: str, *, workspace_agents: tuple[str, ...] = (), **kwargs
) -> dict:
    """Build a shipped developer flow as the registry loads it, with ``workspace_agents`` as the request's templates.

    Through the dry run rather than ``FlowValidator``, which skips building a chat-partial flow such as 4.0.0.
    """
    config = load_config("developer", version).to_config()
    items = CatalogItems(
        workspace_agents=[
            WorkspaceAgent(name=name, description="Runs tests.", prompt="Be terse.")
            for name in workspace_agents
        ]
    )

    def build(_validator):
        DryRunFlowValidator(
            config=config,
            prompt_registry=_registry(),
            internal_event_client=Mock(spec=InternalEventsClient),
            catalog_items=items,
        ).validate()

    return _validate(build, **kwargs)


def test_only_2_1_0_interactive_and_4_0_0_are_in_scope():
    assert {
        version
        for flow_id, version in AUTO_MODE_CLASSIFIER_FLOWS
        if flow_id == "developer"
    } == {REVIEWED_VERSION, DEVELOPER_4_VERSION}


@pytest.mark.parametrize("mcp_tool_names", [(), ("create_file_with_contents",)])
def test_the_developer_and_its_review_subagent_review_with_decisions_then_the_reviewer(
    mcp_tool_names,
):
    """A chat flow adds MCP tools to its components, but never to the read-only reviewer, which still builds."""
    built = _validate_registry_flow(REVIEWED_VERSION, mcp_tool_names=mcp_tool_names)

    for name in ("developer_agent", "review_agent"):
        classifier = built[name]
        assert classifier is not None, name
        assert classifier.backend_name == ToolApprovalBackendName.OPENAI_DECISIONS
        assert classifier.fallback_name == ToolApprovalBackendName.LLM
    # The reviewer, compiled inside each review backend, gets none of its own.
    assert built[TOOL_APPROVAL_REVIEWER_NAME] is None


def test_the_flag_off_builds_no_classifier():
    built = _validate_registry_flow(REVIEWED_VERSION, flags=())

    assert built
    assert all(classifier is None for classifier in built.values())
    assert TOOL_APPROVAL_REVIEWER_NAME not in built


def test_2_0_0_interactive_builds_no_classifier():
    """The IDE runs it: its promoted calls go to the approval card while the flag is on."""
    built = _validate_registry_flow("2.0.0-interactive")

    assert built
    assert all(classifier is None for classifier in built.values())


def test_an_inline_copy_of_2_1_0_interactive_builds_no_classifier():
    """A flow from outside the registry, such as an AI Catalog flow, can't opt in by copying the developer flow."""
    yaml_text = (CONFIG_DIR / f"{REVIEWED_VERSION}.yml").read_text()

    built = _validate(lambda validator: validator.validate(yaml_text))

    assert built
    assert all(classifier is None for classifier in built.values())


def test_the_flow_config_names_no_classifier_or_reviewer():
    """Auto mode owns the classifier: the flow config holds none of its settings and no reviewer component."""
    yaml_text = (CONFIG_DIR / f"{REVIEWED_VERSION}.yml").read_text()

    assert "tool_approval_classifier" not in yaml_text
    assert TOOL_APPROVAL_REVIEWER_NAME not in yaml_text


def test_developer_4_0_0_reviews_with_decisions_then_the_reviewer():
    built = _build_registry_flow(DEVELOPER_4_VERSION)

    classifier = built["developer_agent"]
    assert classifier is not None
    assert classifier.backend_name == ToolApprovalBackendName.OPENAI_DECISIONS
    assert classifier.fallback_name == ToolApprovalBackendName.LLM
    assert built[TOOL_APPROVAL_REVIEWER_NAME] is None


@pytest.mark.parametrize("version", [REVIEWED_VERSION, DEVELOPER_4_VERSION])
def test_a_workspace_template_subagent_gets_the_reviewer(version):
    """A subagent synthesized from the user's workspace agent template reviews its promoted calls too, and so does the
    developer agent that coordinates it."""
    built = _build_registry_flow(
        version,
        workspace_agents=("tester",),
        flags=(
            FeatureFlag.DUO_AUTO_MODE_CLASSIFIER,
            FeatureFlag.DAP_WORKSPACE_AGENTS,
        ),
    )

    # Workspace agents make developer_agent a supervisor, and it keeps its own review.
    assert built.get("developer_agent") is not None
    classifier = built[WORKSPACE_AGENT]
    assert classifier is not None
    assert classifier.backend_name == ToolApprovalBackendName.OPENAI_DECISIONS
    assert classifier.fallback_name == ToolApprovalBackendName.LLM


def test_developer_4_0_0_with_the_flag_off_builds_no_classifier():
    built = _build_registry_flow(DEVELOPER_4_VERSION, flags=())

    assert built
    assert all(classifier is None for classifier in built.values())
