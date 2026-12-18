# pylint: disable=file-naming-for-tests
"""Guards for the standard_code_review_reviewer prompt definitions.

Managed Claude models served through LiteLLM run at xhigh effort (gitlab#637410), except Opus 5.5, which runs at high
(gitlab#630138). They resolve to the ``claude`` or ``claude_opus_5_5`` family version, and LiteLLM reads
``provider_params.litellm.reasoning_effort``. Self-hosted models resolve to ``base``, which must not set an effort they
may not support.

``2.0.0-dev`` adds the checkout surface. On a merge request it must read exactly as ``1.0.0`` does, and on a checkout
it must name only the tools that read the checkout's own history.
"""

from pathlib import Path
from typing import Any
from unittest.mock import Mock, patch

import pytest
import yaml

from ai_gateway.model_selection import ModelSelectionConfig
from ai_gateway.prompts import feature_roots
from ai_gateway.prompts.base import jinja_env
from ai_gateway.prompts.config.base import PromptConfig
from ai_gateway.prompts.registry import LocalPromptRegistry

_REVIEW_DIR = Path(__file__).parent.parent.parent
_PROMPTS_DIRS = [_REVIEW_DIR / "standard_code_review_reviewer" / "prompts"]
_CLAUDE_YAML_FILES = sorted(
    f for d in _PROMPTS_DIRS for f in (d / "claude").glob("*.yml")
)
_OPUS_YAML_FILES = sorted(
    f for d in _PROMPTS_DIRS for f in (d / "claude_opus_5_5").glob("*.yml")
)
_BASE_YAML_FILES = sorted(f for d in _PROMPTS_DIRS for f in (d / "base").glob("*.yml"))


def _load(yaml_file: Path) -> PromptConfig:
    return PromptConfig.model_validate(yaml.safe_load(yaml_file.read_text()))


@pytest.mark.parametrize("prompts_dir", _PROMPTS_DIRS, ids=lambda d: d.parent.name)
def test_reviewer_has_claude_and_base_yaml(prompts_dir: Path) -> None:
    assert list((prompts_dir / "claude").glob("*.yml")), (
        f"no claude YAML under {prompts_dir}"
    )
    assert list((prompts_dir / "base").glob("*.yml")), (
        f"no base YAML under {prompts_dir}"
    )


@pytest.mark.parametrize(
    "yaml_file",
    _CLAUDE_YAML_FILES,
    ids=[f"{f.parents[2].name}/{f.name}" for f in _CLAUDE_YAML_FILES],
)
def test_claude_reviewer_runs_at_xhigh_effort(yaml_file: Path) -> None:
    config = _load(yaml_file)

    assert config.model.provider_params is not None
    assert config.model.provider_params.litellm is not None
    assert config.model.provider_params.litellm.reasoning_effort == "xhigh"


@pytest.mark.parametrize(
    "yaml_file",
    _OPUS_YAML_FILES,
    ids=[f"{f.parents[2].name}/{f.name}" for f in _OPUS_YAML_FILES],
)
def test_opus_reviewer_runs_at_high_effort(yaml_file: Path) -> None:
    config = _load(yaml_file)

    assert config.model.provider_params is not None
    assert config.model.provider_params.litellm is not None
    assert config.model.provider_params.litellm.reasoning_effort == "high"


@pytest.mark.parametrize("prompts_dir", _PROMPTS_DIRS, ids=lambda d: d.parent.name)
def test_opus_reviewer_has_every_claude_version(prompts_dir: Path) -> None:
    # A version missing here would leave Opus on an older prompt than the other Claude models.
    claude = {f.name for f in (prompts_dir / "claude").glob("*.yml")}
    opus = {f.name for f in (prompts_dir / "claude_opus_5_5").glob("*.yml")}

    assert opus == claude


@pytest.mark.usefixtures("feature_prompts")
@pytest.mark.parametrize(
    ("identifier", "expected_dir"),
    [
        ("claude_opus_5_5", "claude_opus_5_5"),
        ("claude_opus_5_5_vertex", "claude_opus_5_5"),
        ("claude_opus_5_5_bedrock", "claude_opus_5_5"),
        ("claude_sonnet_5_5_vertex", "claude"),
    ],
)
def test_reviewer_prompt_folder_per_model(identifier: str, expected_dir: str) -> None:
    definitions = ModelSelectionConfig(default_models_override={}).get_llm_definitions()
    registry = LocalPromptRegistry(
        prompt_template_factories={},
        model_factories={},
        internal_event_client=Mock(),
        model_limits=Mock(),
        custom_models_enabled=False,
    )

    resolved = registry._resolve_id(
        "standard_code_review_reviewer", definitions[identifier].family
    )

    assert resolved.name == expected_dir


@pytest.mark.parametrize(
    "yaml_file",
    _BASE_YAML_FILES,
    ids=[f"{f.parents[2].name}/{f.name}" for f in _BASE_YAML_FILES],
)
def test_base_reviewer_sets_no_effort(yaml_file: Path) -> None:
    assert _load(yaml_file).model.provider_params is None


API_TOOLS = ("get_repository_file", "list_commits", "get_commit_diff", "gitlab_api_get")
LOCAL_HISTORY_TOOLS = ("list_local_commits", "get_local_commit_diff")
ABSENT = object()


@pytest.fixture(name="feature_prompts")
def feature_prompts_fixture():
    with patch.dict(feature_roots._FEATURE_PROMPT_ROOTS):
        feature_roots.discover_feature_prompts()
        yield


def _render(part: str, version: str, **variables: Any) -> str:
    template = jinja_env.get_template(
        f"standard_code_review_reviewer/{part}/{version}.jinja"
    )
    return template.render(
        project_id=1,
        current_date="2026-11-24",
        mr_data="<input></input>",
        existing_discussions=None,
        duo_code_review_bot_name="GitLabDuo",
        **variables,
    )


@pytest.mark.usefixtures("feature_prompts")
@pytest.mark.parametrize("part", ["system", "user"])
@pytest.mark.parametrize("surface", [ABSENT, None, "merge_request"])
@pytest.mark.parametrize("last_reviewed_head_sha", [None, "abc123"])
def test_merge_request_review_reads_as_it_did_before_the_checkout_surface(
    part: str, surface: Any, last_reviewed_head_sha: str | None
) -> None:
    variables: dict[str, Any] = {
        "merge_request_iid": 7,
        "last_reviewed_head_sha": last_reviewed_head_sha,
    }
    before = _render(part, "1.0.0", **variables)
    if surface is not ABSENT:
        variables["surface"] = surface

    assert _render(part, "2.0.0-dev", **variables) == before


@pytest.mark.usefixtures("feature_prompts")
def test_checkout_review_names_the_local_history_tools_only() -> None:
    system = _render(
        "system",
        "2.0.0-dev",
        surface="checkout",
        merge_request_iid=None,
        last_reviewed_head_sha=None,
    )

    assert all(f"`{tool}`" in system for tool in LOCAL_HISTORY_TOOLS)
    assert not any(tool in system for tool in API_TOOLS)


@pytest.mark.usefixtures("feature_prompts")
def test_checkout_review_has_no_merge_request_to_name() -> None:
    user = _render(
        "user",
        "2.0.0-dev",
        surface="checkout",
        merge_request_iid=None,
        last_reviewed_head_sha=None,
    )

    assert "Merge Request IID" not in user
    assert user.startswith("Project ID: 1\nCurrent Date: 2026-11-24\n")
