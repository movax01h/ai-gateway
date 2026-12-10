# pylint: disable=file-naming-for-tests
"""Tests for the user template of the newest classify_goal_tier version, the model routing classifier."""

import re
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
    assert "one word: small, medium, or large." in rendered


def test_renders_the_keyword_hint(template):
    rendered = jinja2_formatter(
        template, goal="Fix the typo", hint_tag="small", hint_keyword="typo"
    )

    assert 'the request mentions "typo", which usually means small.' in rendered


def test_renders_the_context_apart_from_the_request(template):
    rendered = jinja2_formatter(
        template,
        goal="Implement this issue",
        context="Fix scheduler deadlock",
        hint_tag=None,
        hint_keyword=None,
    )

    assert "<request>\nImplement this issue\n</request>" in rendered
    assert "<context>\nFix scheduler deadlock\n</context>" in rendered
    assert "not the task" in " ".join(rendered.split())


def test_omits_the_context_block_without_context(template):
    rendered = jinja2_formatter(
        template, goal="Add pagination", context="", hint_tag=None, hint_keyword=None
    )

    assert "<context>" not in rendered


@pytest.fixture(name="rendered", scope="module")
def rendered_fixture(template) -> str:
    # Collapse the hard-wrapped lines so the assertions don't depend on where they wrap.
    return " ".join(
        jinja2_formatter(
            template, goal="Add pagination", hint_tag=None, hint_keyword=None
        ).split()
    )


@pytest.mark.parametrize(
    "expected",
    [
        "If you are torn between two tiers, or the request and its context do not state exactly what the task is, "
        "pick medium.",
        "If you were torn between two tiers, name both; otherwise give only the reason.",
        "Answer on the first line with one word: small, medium, or large. "
        "On the second line, say in one short sentence",
    ],
)
def test_picks_medium_when_torn(rendered, expected):
    assert expected in rendered


def test_offers_only_the_three_tiers(template):
    # Tier definitions are the "name: description" lines above the request block.
    definitions = template.split("<request>")[0]
    tiers = re.findall(r"^(\w+): ", definitions, flags=re.MULTILINE)

    assert tiers == ["small", "medium", "large"]


@pytest.mark.parametrize("removed", ["not sure", "pick small.", "smaller"])
def test_does_not_send_uncertain_cases_to_a_smaller_tier(rendered, removed):
    assert removed not in rendered
