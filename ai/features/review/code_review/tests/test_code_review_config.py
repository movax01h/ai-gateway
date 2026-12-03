"""Guards for the shipped code_review flow configs (RFH #5233 regression).

See https://gitlab.com/gitlab-com/request-for-help/-/work_items/5233

If build_review_context fails to resolve a real merge_request_iid, the flow must abort instead of silently continuing to
a forced placeholder publish.

Parametrizes over every shipped config rather than a hardcoded list, so promoting a new version cannot skip the guards.
"""

from pathlib import Path
from unittest.mock import patch

import pytest

from duo_workflow_service.agent_platform.v1.flows import flow_config
from duo_workflow_service.agent_platform.v1.flows.flow_config import FlowConfig
from lib.version import resolve_version

FLOW = "code_review"

_EXPLORE_PROMPT_VERSIONS_DIR = (
    Path(__file__).parent.parent.parent / "explore_directories_for_prescan/prompts/base"
)


@pytest.fixture(name="discover_flow_configs", autouse=True)
def discover_flow_configs_fixture():
    # The flow lives under ai/features/, which the service registers at startup.
    # Restore the registry so tests that list flow configs never see these roots.
    with patch.dict(flow_config._FEATURE_FLOW_ROOTS):
        flow_config.discover_feature_flow_configs()
        yield


def shipped_versions() -> list[str]:
    """Every version shipped for the flow, taken from the config filenames."""
    config_dir = Path(__file__).parent.parent / "config"
    return sorted(path.stem for path in config_dir.glob("*.yml"))


def shipped_4_x_versions() -> list[str]:
    """Every 4.x version.

    Rails requests ^4.0.0, so a guard for the 4.x flow must hold in each one.
    """
    return [version for version in shipped_versions() if version.startswith("4.")]


def _explore_step(config: FlowConfig) -> dict:
    return next(
        c for c in config.components if c.get("name") == "explore_relevant_directories"
    )


def test_shipped_versions_are_discovered():
    """A bad glob would silently parametrize the guards below into nothing."""
    assert shipped_versions(), f"no shipped configs found for {FLOW}"


@pytest.mark.parametrize("version", shipped_versions())
class TestCodeReviewAbortsOnUnresolvedMergeRequest:
    def _build_review_context_router(self, config: FlowConfig) -> dict:
        return next(
            r for r in config.routers if r.get("from") == "build_review_context"
        )

    def test_routes_on_execution_result_not_unconditionally(self, version):
        config = FlowConfig.from_yaml_config("code_review", version)
        router = self._build_review_context_router(config)
        assert "to" not in router, (
            "build_review_context must not route unconditionally - a failed "
            "MR-context lookup would otherwise reach post_duo_code_review "
            "with no real merge_request_iid (RFH #5233)"
        )
        assert (
            router["condition"]["input"]
            == "context:build_review_context.execution_result"
        )

    def test_success_continues_and_failure_aborts(self, version):
        config = FlowConfig.from_yaml_config("code_review", version)
        routes = self._build_review_context_router(config)["condition"]["routes"]
        assert routes["success"] == "fetch_mr_diffs"
        assert routes["default_route"] == "abort"


@pytest.mark.parametrize("version", shipped_4_x_versions())
def test_unpublished_review_aborts_the_flow(version):
    """A publish step that fails without posting must not end as a success.

    See https://gitlab.com/gitlab-org/modelops/applied-ml/code-suggestions/ai-assist/-/work_items/2789
    """
    config = FlowConfig.from_yaml_config(FLOW, version)
    router = next(r for r in config.routers if r.get("from") == "publish_review")

    assert router["condition"]["input"] == "context:publish_review.execution_result"
    assert router["condition"]["routes"] == {
        "success": "end",
        "default_route": "abort",
    }


@pytest.mark.parametrize("version", shipped_versions())
def test_explore_step_reads_the_checkout(version):
    """list_repository_tree without a ref reads the default branch, not the merge request."""
    config = FlowConfig.from_yaml_config(FLOW, version)

    assert _explore_step(config)["toolset"] == ["find_files"]


def test_3_0_0_reads_the_merge_request_from_the_resource_context():
    config = FlowConfig.from_yaml_config(FLOW, "3.0.0")
    sources = {
        i["from"]
        for c in config.components
        for i in c.get("inputs", [])
        if i["as"] == "merge_request_iid"
    }
    [category] = [
        i for i in config.flow.inputs if i.category == "agent_platform_resource_context"
    ]

    assert sources == {
        "context:inputs.agent_platform_resource_context.merge_request_id"
    }
    assert not category.input_schema["merge_request_id"].optional


@pytest.mark.parametrize("version", shipped_4_x_versions())
def test_4_x_publishes_schema_validated_findings(version):
    config = FlowConfig.from_yaml_config(FLOW, version)
    components = {c["name"]: c for c in config.components}
    review, publish = components["review"], components["publish_review"]
    publish_inputs = {i["as"]: i for i in publish["inputs"]}
    review_inputs = {i["as"]: i for i in review["inputs"]}

    assert review["prompt_version"] == "^3.0.0"
    assert review["response_schema_id"] == "code_review_findings"
    assert review["toolset"] == []
    assert publish["tool_name"] == "post_duo_code_review_findings"
    assert not publish_inputs["findings"].get("optional", False)
    assert (
        publish_inputs["min_confidence"]["from"]
        == review_inputs["min_confidence"]["from"]
    )


@pytest.mark.parametrize(
    ("flow_version", "expected_version", "expected_prompt_version"),
    [
        # Rails requests ^4.0.0, so it gets the directory step that takes the file paths.
        ("^4.0.0", "4.1.0", "2.0.0"),
        # The older flows request ^1.0.0 of the prompt, which never resolves to 2.0.0.
        ("4.0.0", "4.0.0", "1.1.0"),
        ("^3.0.0", "3.0.0", "1.1.0"),
    ],
)
def test_explore_step_version_resolution(
    flow_version: str, expected_version: str, expected_prompt_version: str
):
    config = FlowConfig.from_yaml_config(FLOW, flow_version)
    prompt_versions = [f.stem for f in _EXPLORE_PROMPT_VERSIONS_DIR.glob("*.yml")]

    assert config.resolved_version == expected_version
    assert (
        resolve_version(prompt_versions, _explore_step(config)["prompt_version"])
        == expected_prompt_version
    )


def test_4_1_0_explores_directories_from_the_changed_file_paths():
    """The directory step reads only the file paths, so it does not take the diffs."""
    config = FlowConfig.from_yaml_config(FLOW, "4.1.0")
    inputs = {i["as"]: i["from"] for i in _explore_step(config)["inputs"]}

    assert inputs == {
        "project_id": "context:project_id",
        "changed_files": "context:fetch_mr_metadata.tool_responses",
    }


def test_4_1_0_fetches_the_file_paths_before_the_explore_step():
    config = FlowConfig.from_yaml_config(FLOW, "4.1.0")
    targets = {r["from"]: r.get("to") for r in config.routers}

    assert targets["fetch_mr_diffs"] == "fetch_mr_metadata"
    assert targets["fetch_mr_metadata"] == "explore_relevant_directories"


def test_4_1_0_lists_the_renamed_only_files_for_the_explore_step():
    """A file that is only renamed has no diff, so the list omits it unless the flow asks."""
    config = FlowConfig.from_yaml_config(FLOW, "4.1.0")
    fetch = next(c for c in config.components if c.get("name") == "fetch_mr_metadata")
    flags = {i["as"]: i["from"] for i in fetch["inputs"] if i.get("literal")}

    assert flags == {"lightweight": "true", "include_renamed_files": "true"}
