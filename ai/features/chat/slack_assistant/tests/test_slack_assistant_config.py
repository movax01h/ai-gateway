"""Guards for the shipped slack_assistant flow configs.

Rails sends the Slack reply rules as an ``agent_platform_client_context`` envelope. Each step from envelope to prompt
fails silently: an undeclared category is skipped, an optional binding with a wrong path resolves to ``None``, and a
bound variable the template never renders is dropped. These tests run the envelope through all three.

1.0.0 keeps the native write tools for instances whose Rails pins ``^1.0.0`` and sends no GitLab MCP server. 2.0.0
writes work items and merge requests through the GitLab MCP server and keeps the native note tools.
"""

import json
from typing import cast
from unittest.mock import MagicMock

import pytest

from ai_gateway.prompts.base import jinja2_formatter
from duo_workflow_service.agent_platform.constants import CHAT_PARTIAL_ENVIRONMENT
from duo_workflow_service.agent_platform.v1.flows.base import Flow
from duo_workflow_service.agent_platform.v1.flows.flow_config import FlowConfig
from duo_workflow_service.agent_platform.v1.flows.tools_config import (
    parse_component_tools,
)
from duo_workflow_service.agent_platform.v1.flows.validation import (
    _make_validation_tools_registry,
)
from duo_workflow_service.agent_platform.v1.state import FlowState
from duo_workflow_service.agent_platform.v1.state.base import IOKey
from duo_workflow_service.workflows.type_definitions import AdditionalContext

VERSIONS = ["1.0.0", "2.0.0"]

CLIENT_CONTEXT = (
    "You were mentioned in a Slack conversation.\n<formatting>Use <@U...>.</formatting>"
)

# The shape Rails' Envelope.to_wire sends: content is a JSON object, metadata carries the version.
RAILS_ENVELOPE = AdditionalContext(
    category="agent_platform_client_context",
    content=json.dumps({"content": CLIENT_CONTEXT}),
    metadata={"version": "1.0.0"},
)


def _agent(config: FlowConfig) -> dict:
    return next(c for c in config.components if c["name"] == "slack_agent")


def _rendered_user_prompt(
    version: str, additional_context: list[AdditionalContext]
) -> str:
    config = FlowConfig.from_yaml_config("slack_assistant", version)
    agent = _agent(config)

    # Only the input processing is under test, so skip Flow.__init__ and its container wiring.
    flow = Flow.__new__(Flow)
    flow._config = config
    flow.log = MagicMock()
    # Only the keys the bindings read; the rest of FlowState is irrelevant here.
    state = cast(
        FlowState,
        {
            "context": {
                "goal": "the goal",
                "current_date": "2026-10-05",
                "inputs": flow._process_additional_context(additional_context),
            }
        },
    )

    variables: dict = {}
    for key in IOKey.parse_keys(agent["inputs"]):
        variables.update(key.template_variable_from_state(state))

    assert config.prompts is not None
    prompt = next(p for p in config.prompts if p.prompt_id == agent["prompt_id"])
    user = prompt.legacy_prompt_template["user"]
    assert isinstance(user, str)
    return jinja2_formatter(user, **variables)


@pytest.mark.parametrize("version", VERSIONS)
@pytest.mark.parametrize(
    ("additional_context", "expected_block"),
    [
        ([RAILS_ENVELOPE], f"<client_context>\n{CLIENT_CONTEXT}\n</client_context>"),
        ([], None),
    ],
    ids=["with_client_context", "without_client_context"],
)
def test_client_context_reaches_the_user_prompt(
    version, additional_context, expected_block
):
    rendered = _rendered_user_prompt(version, additional_context)

    if expected_block:
        assert expected_block in rendered
    else:
        assert "<client_context>" not in rendered
    assert rendered.rstrip().endswith("the goal")


@pytest.mark.parametrize("version", VERSIONS)
def test_slack_read_tools_are_pre_approved(version):
    config = FlowConfig.from_yaml_config("slack_assistant", version)

    # Workhorse prefixes each MCP tool with its server key, so Slack's tools arrive as `slack_slack_*`.
    assert _agent(config)["pre_approved_tools"] == [
        "slack_slack_search_public",
        "slack_slack_search_channels",
        "slack_slack_read_channel",
        "slack_slack_read_thread",
    ]
    # A chat-partial component clears pre_approved_tools.
    assert config.environment != CHAT_PARTIAL_ENVIRONMENT


def test_a_rails_pin_of_1_keeps_the_native_write_tools():
    config = FlowConfig.from_yaml_config("slack_assistant", "^1.0.0")

    assert config.resolved_version == "1.0.0"
    assert {
        "create_work_item",
        "create_work_item_note",
        "create_merge_request_note",
        "update_work_item",
        "update_merge_request",
    } <= set(_agent(config)["toolset"])


def test_2_0_0_selects_slack_and_gitlab_tools_by_server_and_name():
    agent = _agent(FlowConfig.from_yaml_config("slack_assistant", "^2.0.0"))
    selectors = parse_component_tools(agent)
    assert selectors is not None

    assert {selector.server: selector.names for selector in selectors}["slack"] == [
        "slack_search_public",
        "slack_search_channels",
        "slack_read_channel",
        "slack_read_thread",
        "slack_read_file",
    ]
    assert "toolset" not in agent


def test_2_0_0_selects_the_orbit_tools_that_1_0_0_gets_from_its_chat_toolset():
    agent = _agent(FlowConfig.from_yaml_config("slack_assistant", "^2.0.0"))
    selectors = parse_component_tools(agent)
    assert selectors is not None

    assert {selector.server: selector.names for selector in selectors}["orbit"] == [
        "list_commands",
        "invoke_command",
    ]


def test_2_0_0_writes_work_items_and_merge_requests_through_the_gitlab_mcp_server():
    agent = _agent(FlowConfig.from_yaml_config("slack_assistant", "^2.0.0"))
    selectors = parse_component_tools(agent)
    assert selectors is not None
    names = {selector.server: selector.names for selector in selectors}["gitlab"]
    registry = _make_validation_tools_registry()

    assert [name for name in names if registry.get(name) is not None] == [
        "gitlab_api_get",
        "gitlab_graphql",
        "create_work_item_note",
        "create_merge_request_note",
        "todo_write",
        "start_flow",
        "web_search",
    ]
    assert [name for name in names if registry.get(name) is None] == [
        "save_work_item",
        "save_merge_request",
    ]
