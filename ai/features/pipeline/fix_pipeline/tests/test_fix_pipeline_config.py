from pathlib import Path
from unittest.mock import Mock

import pytest

from ai_gateway.prompts.registry import LocalPromptRegistry
from duo_workflow_service.agent_platform.v1.flows.flow_config import FlowConfig

_PROMPTS_DIR = Path(__file__).resolve().parents[1] / "prompts"


def _make_local_prompt_registry() -> LocalPromptRegistry:
    return LocalPromptRegistry.from_local_yaml(
        prompt_template_factories={},
        model_factories={},
        internal_event_client=Mock(),
        model_limits=Mock(),
        custom_models_enabled=False,
    )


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
            ("context/system/2.0.1.jinja", "1.0.1"),
            ("context/system/2.0.0.jinja", "1.0.0"),
            ("context/system/1.0.0.jinja", "1.0.0"),
            ("experiment/system/1.0.0.jinja", "1.0.1"),
        ],
    )
    def test_failure_categories_partial_is_versioned_per_prompt(
        self, prompt: str, expected_categories_version: str
    ):
        """The partial is shared, so a new revision must be cut rather than edited in place."""
        include = f"fix_pipeline_failure_categories/{expected_categories_version}.jinja"

        assert include in (_PROMPTS_DIR / prompt).read_text()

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
