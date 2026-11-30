# pylint: disable=file-naming-for-tests
"""Tests for the user template of the newest classify_goal_tier version, the model routing classifier."""

from pathlib import Path

import pytest
import yaml

from ai_gateway.prompts.base import jinja2_formatter

# The router asks for "^1.0.0", so the newest 1.x file is the one served. Older versions are
# released and frozen, so only the newest one is tested.
_DEFINITIONS = sorted(
    (
        Path(__file__).resolve().parents[2]
        / "ai_gateway/prompts/definitions/classify_goal_tier/base"
    ).glob("*.yml"),
    key=lambda path: tuple(int(part) for part in path.stem.split(".")),
)[-1:]


@pytest.fixture(
    name="definition", scope="module", params=_DEFINITIONS, ids=lambda path: path.stem
)
def definition_fixture(request) -> dict:
    return yaml.safe_load(request.param.read_text())


@pytest.fixture(name="template", scope="module")
def template_fixture(definition) -> str:
    return definition["prompt_template"]["user"]


def test_leaves_room_for_thinking_before_the_answer(definition):
    # The classifier model thinks before answering, and thinking shares this budget.
    # A budget sized only for the one-word answer returns empty text, and 256 tokens
    # still ran out on a quarter of long requests.
    assert definition["model"]["params"]["max_tokens"] >= 1024


def test_renders_the_goal_without_a_hint(template):
    rendered = jinja2_formatter(
        template, goal="Add pagination", hint_tag=None, hint_keyword=None
    )

    assert "<request>\nAdd pagination\n</request>" in rendered
    assert "Hint:" not in rendered
    assert rendered.endswith("small, medium, large, or unsure.")


def test_renders_the_keyword_hint(template):
    rendered = jinja2_formatter(
        template, goal="Fix the typo", hint_tag="small", hint_keyword="typo"
    )

    assert 'the request mentions "typo", which usually means small.' in rendered
