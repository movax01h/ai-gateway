# These tests cover a YAML file, so there is no module to name the file after.
# pylint: disable=file-naming-for-tests
"""Guards on the ``skill_analyzer`` feature setting shipped in unit_primitives.yml.

GitLab Rails sends this feature setting for the Skill Analyzer flow when the flow's ``ai_feature`` is
``skill_analyzer``. The flow then runs Sonnet 4.6, and Haiku 4.5 for its ``small`` steps, and a namespace can't choose
another model.
"""

import json
from unittest.mock import AsyncMock, MagicMock, patch

import grpc
import pytest
from gitlab_cloud_connector import CloudConnectorUser, UserClaims

from ai_gateway.model_selection import ModelSelectionConfig
from duo_workflow_service.interceptors.authentication_interceptor import current_user
from duo_workflow_service.interceptors.model_metadata_interceptor import (
    ModelMetadataInterceptor,
)
from lib.context import current_model_metadata_with_size_context

_FEATURE_SETTING = "skill_analyzer"
_SONNET = "claude_sonnet_4_6_vertex"
_HAIKU = "claude_haiku_4_5_20251001_vertex"
# The default model of the shared `duo_agent_platform` feature setting, which this feature doesn't allow.
_OTHER_MODEL = "claude_sonnet_5_5_vertex"
_CHOSEN_OTHER_MODEL = {
    "provider": "gitlab",
    "feature_setting": _FEATURE_SETTING,
    "identifier": _OTHER_MODEL,
}


@pytest.fixture(name="selection_config", scope="module")
def selection_config_fixture() -> ModelSelectionConfig:
    # No overrides, so the assertions are about the shipped file and not a local `.env`.
    return ModelSelectionConfig(default_models_override={})


@pytest.fixture(name="shipped_config")
def shipped_config_fixture(selection_config):
    """Make every reader of ``ModelSelectionConfig.instance()`` see the shipped file, not a local override."""
    with patch.object(ModelSelectionConfig, "instance", return_value=selection_config):
        yield selection_config


def test_default_model_is_sonnet_4_6(selection_config):
    setting = selection_config.get_unit_primitive_config_map()[_FEATURE_SETTING]
    assert setting.default_model_identifiers == [_SONNET]


def test_only_the_default_model_is_selectable(selection_config):
    setting = selection_config.get_unit_primitive_config_map()[_FEATURE_SETTING]
    assert setting.selectable_models == [_SONNET]
    assert not setting.beta_models
    assert not setting.dev


@pytest.mark.parametrize("flow", ["skill_analyzer", "skillguard_scan"])
def test_flows_map_lists_skill_analyzer(selection_config, flow):
    assert selection_config.get_flow_features()[flow] == (_FEATURE_SETTING,)


def _call_details(model_metadata: dict) -> MagicMock:
    details = MagicMock()
    details.invocation_metadata = [
        (
            ModelMetadataInterceptor.X_GITLAB_AGENT_PLATFORM_MODEL_METADATA,
            json.dumps(model_metadata),
        )
    ]
    return details


@pytest.fixture(name="cloud_user")
def cloud_user_fixture():
    # Start from no models, so the assertions only see what the interceptor sets.
    models_token = current_model_metadata_with_size_context.set(None)
    user_token = current_user.set(
        CloudConnectorUser(True, claims=UserClaims(gitlab_realm="saas"))
    )
    yield
    current_user.reset(user_token)
    current_model_metadata_with_size_context.reset(models_token)


async def _intercept(model_metadata: dict):
    """Run the interceptor; return its result and the models the call sees."""
    seen = {}

    async def continuation(_):
        seen["models"] = current_model_metadata_with_size_context.get()
        return "continued"

    result = await ModelMetadataInterceptor().intercept_service(
        continuation, _call_details(model_metadata)
    )
    return result, seen.get("models")


@pytest.mark.asyncio
@pytest.mark.usefixtures(
    "shipped_config", "cloud_gateway", "cloud_user", "feature_allowlist_mode"
)
class TestRequest:
    # GitLab.com runs the Duo Workflow Service in `fallback` mode, its default.
    @pytest.mark.parametrize("feature_allowlist_mode", ["fallback"], indirect=True)
    async def test_a_request_without_a_model_runs_the_pinned_models(self):
        # The model metadata header that GitLab Rails sends for the flow when no model is chosen.
        result, models = await _intercept(
            {"provider": "gitlab", "feature_setting": _FEATURE_SETTING}
        )

        assert result == "continued"
        assert models.default.llm_definition.gitlab_identifier == _SONNET
        assert {
            tag: metadata.llm_definition.gitlab_identifier
            for tag, metadata in models.by_tag.items()
        } == {"small": _HAIKU, "large": _SONNET}

    @pytest.mark.parametrize("feature_allowlist_mode", ["fallback"], indirect=True)
    async def test_fallback_mode_serves_sonnet_4_6_instead_of_a_chosen_model(self):
        result, models = await _intercept(_CHOSEN_OTHER_MODEL)

        assert result == "continued"
        assert models.default.llm_definition.gitlab_identifier == _SONNET

    @pytest.mark.parametrize("feature_allowlist_mode", ["enforce"], indirect=True)
    async def test_enforce_mode_refuses_a_chosen_model(self):
        continuation = AsyncMock()
        handler = await ModelMetadataInterceptor().intercept_service(
            continuation, _call_details(_CHOSEN_OTHER_MODEL)
        )
        context = AsyncMock()

        await handler.unary_unary(None, context)

        continuation.assert_not_called()
        context.abort.assert_awaited_once_with(
            grpc.StatusCode.PERMISSION_DENIED,
            f"Model '{_OTHER_MODEL}' is not available for '{_FEATURE_SETTING}'",
        )
