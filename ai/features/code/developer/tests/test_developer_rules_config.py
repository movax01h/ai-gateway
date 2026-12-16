"""The developer flows that opt in to rules render memory in its own section after AGENTS.md."""

import re
from pathlib import Path

import pytest
import yaml
from jinja2 import ChoiceLoader, DictLoader

from ai_gateway.prompts.base import jinja_env
from ai_gateway.prompts.config.template import Template
from lib.version import resolve_version

_CONFIGS = Path(__file__).parents[1] / "config"
_REGISTRY_PROMPT_BASE = (
    Path(__file__).parents[2] / "developer_agent_prompt" / "prompts" / "base"
)
_AGENTS_MD = "Run bin/rspec for tests."
_RULES = {
    "agents_md": [_AGENTS_MD],
    "user_memory": ["Prefers short answers."],
}
_OPTED_IN = ["2.0.0-interactive", "2.1.0-interactive", "3.0.0", "4.0.0"]


def _session_context(version: str) -> str:
    """The developer agent's last system message, which holds the per-session context."""
    flow = yaml.safe_load((_CONFIGS / f"{version}.yml").read_text())
    prompt = next(
        (
            p
            for p in flow.get("prompts", [])
            if p["prompt_id"] == "developer_agent_prompt"
        ),
        None,
    )
    if prompt is None:
        # The interactive flows select the registry prompt by version; resolve it as the registry does.
        developer_agent = next(
            c for c in flow["components"] if c["name"] == "developer_agent"
        )
        prompt_version = resolve_version(
            [p.stem for p in _REGISTRY_PROMPT_BASE.glob("*.yml")],
            developer_agent["prompt_version"],
        )
        base = yaml.safe_load(
            (_REGISTRY_PROMPT_BASE / f"{prompt_version}.yml").read_text()
        )
        return base["prompt_template"]["system"][-1]
    if "template" in prompt:
        return list(Template(**prompt["template"]).system_texts)[-1]
    return prompt["prompt_template"]["system"][-1]


@pytest.mark.parametrize("version", _OPTED_IN)
def test_memory_renders_after_agents_md(version):
    rendered = jinja_env.from_string(_session_context(version)).render(
        today="2026-12-14", rules=_RULES
    )

    assert rendered.count("<AGENTS.md>") == 1
    agents_md = rendered.split("<AGENTS.md>", 1)[1].split("</AGENTS.md>", 1)[0]
    assert agents_md.strip() == _AGENTS_MD
    assert "<user_memory>\n    Prefers short answers.\n</user_memory>" in rendered
    assert rendered.index("</AGENTS.md>") < rendered.index("The session owner")


def _reading_agents_dot_md(text: str):
    """The same system text, with its session context reading AGENTS.md from `agents_dot_md` as before `rules`."""
    match = re.search(r"developer/common/session_context/[\d.]+\.jinja", text)
    assert match and jinja_env.loader
    name = match.group(0)
    source = jinja_env.loader.get_source(jinja_env, name)[0]
    before = source.replace("rules/base/1.0.0.jinja", "agents_dot_md/base/1.0.0.jinja")
    assert before != source
    loader = ChoiceLoader([DictLoader({name: before}), jinja_env.loader])
    return jinja_env.overlay(loader=loader).from_string(text)


@pytest.mark.parametrize("version", _OPTED_IN)
def test_without_memory_renders_as_before(version):
    session_context = jinja_env.from_string(_session_context(version))
    before = _reading_agents_dot_md(_session_context(version)).render(
        today="2026-12-14", agents_dot_md=_AGENTS_MD
    )

    rendered = session_context.render(
        today="2026-12-14", rules={"agents_md": [_AGENTS_MD], "user_memory": []}
    )

    assert rendered == before
    assert "<AGENTS.md>" in rendered
    assert "The session owner" not in rendered
