"""The shared mention rule must reach both ambient and interactive sessions."""

import pytest

from ai_gateway.prompts.base import jinja_env
from duo_workflow_service.agent_platform.v1.flows.flow_config import FlowConfig


def _assert_mention_guidance(rendered):
    guidelines = rendered.split("# Guidelines\n", 1)[1].split("\n# ", 1)[0]
    mention_rules = [line for line in guidelines.splitlines() if "@username" in line]

    assert len(mention_rules) == 1
    rule = mention_rules[0].lower()
    assert "bare @username" in rule
    assert "only" in rule and "notify" in rule
    assert "referring" in rule
    assert "backticks (`@username`)" in rule


@pytest.mark.parametrize("version", ["2.0.0", "2.0.0-goal", "3.0.0"])
def test_ambient_developer_inherits_mention_guidance(version):
    config = FlowConfig.from_yaml_config("developer", version)
    assert config.prompts is not None
    prompt = next(p for p in config.prompts if p.prompt_id == "developer_agent_prompt")
    system = prompt.legacy_prompt_template["system"]

    _assert_mention_guidance(jinja_env.from_string(system[0]).render())


@pytest.mark.parametrize("plan_enabled", [False, True], ids=["build", "plan"])
def test_interactive_developer_inherits_mention_guidance(plan_enabled):
    rendered = jinja_env.get_template(
        "developer_agent_prompt/system/1.0.0.jinja"
    ).render(plan_enabled=plan_enabled)

    _assert_mention_guidance(rendered)
