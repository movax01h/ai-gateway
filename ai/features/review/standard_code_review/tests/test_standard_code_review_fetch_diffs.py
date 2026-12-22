"""Guards for ``standard_code_review/3.0.0-dev.yml``, where the reviewer fetches the diffs itself.

``3.0.0-dev`` is ``1.0.0`` with the diffs left out of the reviewer's context and a tool that returns them in batches
and holds the review back until every changed file's diff was fetched. These tests hold the two versions together while both are
served, and check that nothing serves the new one unless it is asked for by exact version.
"""

from typing import Any
from unittest.mock import patch

import pytest

from ai_gateway.prompts import feature_roots
from ai_gateway.prompts.base import jinja_env
from ai_gateway.response_schemas import ResponseSchemaRegistry
from duo_workflow_service.agent_platform.v1.flows import flow_config
from duo_workflow_service.agent_platform.v1.flows.flow_config import FlowConfig
from lib.version import resolve_version

FLOW = "standard_code_review"
VERSION = "3.0.0-dev"
PROMPT_VERSION = "3.0.0-dev"
SCHEMA_VERSION = "3.0.0-dev"
DIFF_TOOL = "get_review_file_diff"


@pytest.fixture(name="discover_flow_configs", autouse=True)
def discover_flow_configs_fixture():
    with patch.dict(flow_config._FEATURE_FLOW_ROOTS):
        flow_config.discover_feature_flow_configs()
        yield


@pytest.fixture(name="feature_prompts")
def feature_prompts_fixture():
    with patch.dict(feature_roots._FEATURE_PROMPT_ROOTS):
        feature_roots.discover_feature_prompts()
        yield


def _config(version: str = VERSION) -> FlowConfig:
    return FlowConfig.from_yaml_config(FLOW, version)


def _components(version: str = VERSION) -> dict[str, dict]:
    return {component["name"]: component for component in _config(version).components}


def _render(version: str, **variables: Any) -> str:
    template = jinja_env.get_template(
        f"standard_code_review_reviewer/system/{version}.jinja"
    )
    return template.render(duo_code_review_bot_name="GitLabDuo", **variables)


def test_only_the_fetch_and_review_steps_differ_from_the_shipped_flow():
    shipped, fetching = _components("1.0.0"), _components()

    assert list(fetching) == list(shipped)
    for name, component in shipped.items():
        if name not in ("fetch_mr_data", "review"):
            assert fetching[name] == component
    assert _config().routers == _config("1.0.0").routers
    assert _config().flow == _config("1.0.0").flow


def test_fetch_step_leaves_the_diffs_out_and_keeps_every_other_input():
    shipped, fetching = (
        _components("1.0.0")["fetch_mr_data"],
        _components()["fetch_mr_data"],
    )
    omit_diffs = {"from": "true", "as": "omit_diffs", "literal": True}

    assert omit_diffs in fetching["inputs"]
    assert [i for i in fetching["inputs"] if i != omit_diffs] == shipped["inputs"]
    assert {**fetching, "inputs": None} == {**shipped, "inputs": None}


def test_review_step_differs_in_its_prompt_schema_and_diff_tool_alone():
    shipped, fetching = _components("1.0.0")["review"], _components()["review"]

    assert fetching["prompt_version"] == PROMPT_VERSION
    assert fetching["response_schema_version"] == SCHEMA_VERSION
    assert DIFF_TOOL in fetching["toolset"]
    assert [tool for tool in fetching["toolset"] if tool != DIFF_TOOL] == shipped[
        "toolset"
    ]

    changed = ("prompt_version", "response_schema_version", "toolset")
    assert {k: v for k, v in fetching.items() if k not in changed} == {
        k: v for k, v in shipped.items() if k not in changed
    }


def test_the_shipped_flow_never_resolves_to_the_dev_prompt_or_schema():
    shipped = _components("1.0.0")["review"]

    assert (
        resolve_version(
            ["1.0.0", PROMPT_VERSION, "2.0.0-dev"], shipped["prompt_version"]
        )
        == "1.0.0"
    )
    assert (
        resolve_version(
            ["1.0.0", "2.0.0", SCHEMA_VERSION], shipped["response_schema_version"]
        )
        == "2.0.0"
    )


def test_findings_schema_keeps_the_shipped_fields():
    registry = ResponseSchemaRegistry()
    shipped = registry.get("code_review_findings", "^2.0.0")
    plain = registry.get("code_review_findings", SCHEMA_VERSION)

    assert plain.model_json_schema().keys() == shipped.model_json_schema().keys()
    assert (
        plain.model_json_schema()["properties"].keys()
        == shipped.model_json_schema()["properties"].keys()
    )
    assert "<line" not in str(plain.model_json_schema())


@pytest.mark.usefixtures("feature_prompts")
def test_prompt_sends_the_reviewer_to_the_diff_tool_on_a_first_review():
    system = _render(PROMPT_VERSION, last_reviewed_head_sha=None)

    assert DIFF_TOOL in system
    assert "<file_diff" not in system
    assert "lines_since_last_review" not in system


@pytest.mark.usefixtures("feature_prompts")
def test_prompt_points_a_re_review_at_the_listed_lines():
    system = _render(PROMPT_VERSION, last_reviewed_head_sha="abc123")

    assert "`<lines_since_last_review>` block" in system
    assert "they mean a line on that list" in system
    # The shared re-review rules are the shipped ones, unchanged.
    for shared in (
        "code_review/common/code_review_scope_handling/1.0.0.jinja",
        "code_review/common/code_review_previous_review/1.0.0.jinja",
        "code_review/common/code_review_previous_review_rules/1.0.0.jinja",
    ):
        assert (
            jinja_env.get_template(shared).render(
                duo_code_review_bot_name="GitLabDuo", last_reviewed_head_sha="abc123"
            )
            in system
        )
