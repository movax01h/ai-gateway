import json
from typing import Optional
from unittest.mock import AsyncMock, MagicMock, patch

import grpc
import pytest
from gitlab_cloud_connector import CloudConnectorUser, UserClaims
from structlog.testing import capture_logs

from ai_gateway.config import get_config
from ai_gateway.model_metadata import DEFAULT_MODEL_REF_PREFIX
from ai_gateway.model_selection import ModelBoundaryRefusal, ModelSelectionConfig
from ai_gateway.model_selection.boundary import allows_model
from ai_gateway.model_selection.model_selection_config import ChatLiteLLMDefinition
from duo_workflow_service.entities.state import (
    get_current_model_max_context_token_limit,
)
from duo_workflow_service.interceptors.authentication_interceptor import current_user
from duo_workflow_service.interceptors.model_metadata_interceptor import (
    ModelMetadataInterceptor,
    bound_tag_models,
)
from lib.context import (
    current_model_metadata_context,
    current_model_metadata_with_size_context,
)
from lib.context.model import (
    model_boundary_ctx,
    model_boundary_default_swap_ctx,
    model_boundary_note_ctx,
    model_boundary_refusal_ctx,
    model_boundary_reroute_ctx,
)
from lib.jwt.model_boundary import parse_model_boundary
from tests.model_selection.reroute_target import first_other_variant


@pytest.fixture(name="mock_user")
def mock_user_fixture():
    return CloudConnectorUser(True, claims=UserClaims(gitlab_realm="test-realm"))


@pytest.mark.asyncio
async def test_model_metadata_interceptor_sets_metadata(mock_user):
    """Test that the interceptor processes model metadata correctly."""
    current_user.set(mock_user)
    interceptor = ModelMetadataInterceptor()

    handler_call_details = MagicMock()
    handler_call_details.invocation_metadata = [
        (
            "x-gitlab-agent-platform-model-metadata",
            json.dumps(
                {
                    "model": "claude-3-5-sonnet-20240620",
                    "version": "1.0",
                    "provider": "gitlab",
                }
            ),
        ),
        ("other-header", "other-value"),
    ]

    continuation = AsyncMock(return_value="mocked_response")

    fake_model_keys = MagicMock()
    fake_model_keys.model_dump.return_value = {"fireworks_provider_api_key": "fw"}
    fake_config = MagicMock()
    fake_config.model_keys = fake_model_keys
    fake_config.fireworks_api_base_url = "https://fw"

    with (
        patch(
            "duo_workflow_service.interceptors.model_metadata_interceptor.get_config",
            return_value=fake_config,
        ),
        patch(
            "duo_workflow_service.interceptors.model_metadata_interceptor.create_model_metadata_by_tag"
        ) as mock_create,
        patch(
            "duo_workflow_service.interceptors.model_metadata_interceptor.current_model_metadata_context"
        ) as mock_context,
        patch(
            "duo_workflow_service.interceptors.model_metadata_interceptor.current_model_metadata_with_size_context"
        ) as mock_size_context,
    ):
        mock_metadata_by_size = MagicMock()
        mock_create.return_value = mock_metadata_by_size

        result = await interceptor.intercept_service(continuation, handler_call_details)

        # provider_keys/fireworks_api_base_url are backfilled from server config since
        # this payload didn't supply its own (see the "provider stickiness" fix).
        mock_create.assert_called_once_with(
            {
                "model": "claude-3-5-sonnet-20240620",
                "version": "1.0",
                "provider": "gitlab",
                "provider_keys": {"fireworks_provider_api_key": "fw"},
                "fireworks_api_base_url": "https://fw",
            }
        )
        mock_context.set.assert_called_once_with(mock_metadata_by_size.default)
        mock_size_context.set.assert_called_once_with(mock_metadata_by_size)
        continuation.assert_called_once_with(handler_call_details)
        assert result == "mocked_response"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "header",
    [
        pytest.param("null", id="null"),
        pytest.param("5", id="number"),
        pytest.param("true", id="boolean"),
        pytest.param('"provider"', id="string"),
        pytest.param('["provider"]', id="array"),
    ],
)
async def test_model_metadata_interceptor_non_object_json_skips_context_setting(
    mock_user, header
):
    """JSON that is not an object fails in create_model_metadata_by_tag with ValueError.

    Both context vars must remain unset and the request must still continue.
    """
    current_user.set(mock_user)
    interceptor = ModelMetadataInterceptor()

    handler_call_details = MagicMock()
    handler_call_details.invocation_metadata = [
        ("x-gitlab-agent-platform-model-metadata", header),
    ]

    continuation = AsyncMock(return_value="mocked_response")

    with (
        patch(
            "duo_workflow_service.interceptors.model_metadata_interceptor.current_model_metadata_context"
        ) as mock_context,
        patch(
            "duo_workflow_service.interceptors.model_metadata_interceptor.current_model_metadata_with_size_context"
        ) as mock_size_context,
    ):
        result = await interceptor.intercept_service(continuation, handler_call_details)

        mock_context.set.assert_not_called()
        mock_size_context.set.assert_not_called()
        continuation.assert_called_once_with(handler_call_details)
        assert result == "mocked_response"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "invocation_metadata,_test_case,expected_header_present",
    [
        ([("other-header", "other-value")], "no_metadata_header", False),
        (
            [
                ("x-gitlab-agent-platform-model-metadata", ""),
                ("other-header", "other-value"),
            ],
            "empty_metadata",
            False,
        ),
        (
            [
                ("x-gitlab-agent-platform-model-metadata", "invalid-json{"),
                ("other-header", "other-value"),
            ],
            "invalid_json",
            True,
        ),
    ],
)
async def test_model_metadata_interceptor_no_processing_scenarios(
    invocation_metadata, _test_case, expected_header_present
):
    """Test that the interceptor handles cases where no model metadata processing occurs."""
    interceptor = ModelMetadataInterceptor()

    handler_call_details = MagicMock()
    handler_call_details.invocation_metadata = invocation_metadata

    continuation = AsyncMock(return_value="mocked_response")

    with (
        patch(
            "duo_workflow_service.interceptors.model_metadata_interceptor.create_model_metadata_by_tag"
        ) as mock_create,
        patch(
            "duo_workflow_service.interceptors.model_metadata_interceptor.current_model_metadata_context"
        ) as mock_context,
        patch(
            "duo_workflow_service.interceptors.model_metadata_interceptor.current_model_metadata_with_size_context"
        ) as mock_size_context,
        patch(
            "duo_workflow_service.interceptors.model_metadata_interceptor.log"
        ) as mock_log,
    ):
        result = await interceptor.intercept_service(continuation, handler_call_details)

        mock_create.assert_not_called()
        mock_context.set.assert_not_called()
        mock_size_context.set.assert_not_called()
        continuation.assert_called_once_with(handler_call_details)
        assert result == "mocked_response"

        mock_log.warning.assert_called_once()
        _, log_kwargs = mock_log.warning.call_args
        assert log_kwargs["header_present"] is expected_header_present
        # The raw header may carry provider API keys, so it must never be logged.
        assert "invalid-json{" not in str(log_kwargs)


@pytest.mark.asyncio
async def test_gitlab_provider_with_feature_setting_uses_build_default(mock_user):
    """Gitlab-provider payload with feature_setting routes through build_default_feature_setting_metadata."""
    current_user.set(mock_user)
    interceptor = ModelMetadataInterceptor()

    handler_call_details = MagicMock()
    handler_call_details.invocation_metadata = [
        (
            "x-gitlab-agent-platform-model-metadata",
            json.dumps(
                {
                    "provider": "gitlab",
                    "feature_setting": "duo_agent_platform_agentic_chat",
                }
            ),
        ),
    ]

    continuation = AsyncMock(return_value="ok")
    fake_default = MagicMock()
    fake_by_tag = {"small": MagicMock()}

    fake_model_keys = MagicMock()
    fake_model_keys.model_dump.return_value = {"fireworks_provider_api_key": "fw"}
    fake_config = MagicMock()
    fake_config.model_keys = fake_model_keys
    fake_config.fireworks_api_base_url = "https://fw"

    with (
        patch(
            "duo_workflow_service.interceptors.model_metadata_interceptor.get_config",
            return_value=fake_config,
        ),
        patch(
            "duo_workflow_service.interceptors.model_metadata_interceptor.build_default_feature_setting_metadata",
            return_value=fake_default,
        ) as mock_build,
        patch(
            "duo_workflow_service.interceptors.model_metadata_interceptor.build_model_metadata_by_tag",
            return_value=fake_by_tag,
        ) as mock_build_by_tag,
        patch(
            "duo_workflow_service.interceptors.model_metadata_interceptor.ModelMetadataByTag"
        ) as mock_by_size_cls,
        patch(
            "duo_workflow_service.interceptors.model_metadata_interceptor.current_model_metadata_context"
        ) as mock_context,
        patch(
            "duo_workflow_service.interceptors.model_metadata_interceptor.current_model_metadata_with_size_context"
        ) as mock_size_context,
    ):
        fake_by_size = MagicMock()
        fake_by_size.default = fake_default
        mock_by_size_cls.return_value = fake_by_size

        result = await interceptor.intercept_service(continuation, handler_call_details)

        mock_build.assert_called_once_with(
            feature_setting="duo_agent_platform_agentic_chat",
            identifier=None,
            model_keys={"fireworks_provider_api_key": "fw"},
            fireworks_api_base_url="https://fw",
            user=mock_user,
            effort=None,
        )
        mock_build_by_tag.assert_called_once_with(
            "duo_agent_platform_agentic_chat",
            provider_keys={"fireworks_provider_api_key": "fw"},
            fireworks_api_base_url="https://fw",
        )
        mock_by_size_cls.assert_called_once_with(
            default=fake_default,
            by_tag=fake_by_tag,
            feature_setting="duo_agent_platform_agentic_chat",
        )
        mock_context.set.assert_called_once_with(fake_default)
        mock_size_context.set.assert_called_once_with(fake_by_size)
        continuation.assert_called_once_with(handler_call_details)
        assert result == "ok"


@pytest.mark.asyncio
async def test_gitlab_provider_without_identifier_or_feature_setting_falls_through(
    mock_user,
):
    """Gitlab-provider payload without identifier/feature_setting skips the new branch."""
    current_user.set(mock_user)
    interceptor = ModelMetadataInterceptor()

    handler_call_details = MagicMock()
    handler_call_details.invocation_metadata = [
        ("x-gitlab-agent-platform-model-metadata", json.dumps({"provider": "gitlab"})),
    ]

    continuation = AsyncMock(return_value="ok")

    with (
        patch(
            "duo_workflow_service.interceptors.model_metadata_interceptor.build_default_feature_setting_metadata"
        ) as mock_build,
        patch(
            "duo_workflow_service.interceptors.model_metadata_interceptor.create_model_metadata_by_tag"
        ) as mock_create,
    ):
        mock_create.return_value = MagicMock()
        await interceptor.intercept_service(continuation, handler_call_details)

        mock_build.assert_not_called()
        mock_create.assert_called_once()


@pytest.mark.asyncio
async def test_stickiness_replay_of_fireworks_model_still_gets_a_working_key(mock_user):
    """Regression test for provider-stickiness replay.

    GitLab Rails echoes back a previously checkpointed model_metadata blob verbatim on
    workflow resume. That blob has `provider: "fireworks_ai"` directly (not
    `provider: "gitlab"` + identifier) and, per the checkpoint fix, carries no `api_key`/
    `provider_keys` at all. Without the backfill, this would resolve to a
    FireworksModelMetadata with no API key and fail Fireworks auth with a 401 on every
    resumed turn. The interceptor must backfill provider_keys/fireworks_api_base_url from
    server config so the replayed model still authenticates.
    """
    current_user.set(mock_user)
    interceptor = ModelMetadataInterceptor()

    # Shape of a real checkpoint replay: no provider_keys, no api_key, no endpoint —
    # exactly what a FireworksModelMetadata serializes to after excluding api_key.
    handler_call_details = MagicMock()
    handler_call_details.invocation_metadata = [
        (
            "x-gitlab-agent-platform-model-metadata",
            json.dumps(
                {
                    "provider": "fireworks_ai",
                    "name": "kimi_k2_6_fireworks",
                    "model_identifier": "accounts/gitlab/deployments/z6hbhxrt",
                }
            ),
        ),
    ]

    continuation = AsyncMock(return_value="ok")

    fireworks_def = ChatLiteLLMDefinition(
        gitlab_identifier="kimi_k2_6_fireworks",
        name="Kimi K2.6 - Fireworks",
        max_context_tokens=256000,
        family=["kimi"],
        params={
            "model": "accounts/gitlab/deployments/z6hbhxrt",
            "custom_llm_provider": "fireworks_ai",
        },
    )

    fake_model_keys = MagicMock()
    fake_model_keys.model_dump.return_value = {"fireworks_provider_api_key": "fw"}
    fake_config = MagicMock()
    fake_config.model_keys = fake_model_keys
    fake_config.fireworks_api_base_url = "https://api.fireworks.ai/inference/v1"

    with (
        patch(
            "duo_workflow_service.interceptors.model_metadata_interceptor.get_config",
            return_value=fake_config,
        ),
        patch(
            "ai_gateway.model_selection.ModelSelectionConfig.instance"
        ) as mock_instance,
        patch(
            "duo_workflow_service.interceptors.model_metadata_interceptor.current_model_metadata_context"
        ) as mock_context,
        patch(
            "duo_workflow_service.interceptors.model_metadata_interceptor.current_model_metadata_with_size_context"
        ),
    ):
        mock_instance.return_value.get_model.return_value = fireworks_def

        result = await interceptor.intercept_service(continuation, handler_call_details)

        resolved = mock_context.set.call_args[0][0]
        assert resolved.provider == "fireworks_ai"
        assert resolved.to_params()["api_key"] == "fw"
        assert (
            resolved.to_params()["api_base"] == "https://api.fireworks.ai/inference/v1"
        )
        continuation.assert_called_once_with(handler_call_details)
        assert result == "ok"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("identifier", "expected_limit"),
    [
        ("bedrock/eu.anthropic.claude-sonnet-4-6", 1_000_000),
        ("vertex_ai/claude-sonnet-4-6@default", 1_000_000),
        ("anthropic/claude-sonnet-4-6", 1_000_000),
        # No match: the `claude_3` family limit applies
        (
            "bedrock/converse/arn:aws:bedrock:eu-west-1:123:application-inference-profile/x",
            200_000,
        ),
        ("custom_openai/claude-sonnet-4-6", 200_000),
    ],
)
async def test_self_hosted_identifier_sets_matched_context_limit(
    monkeypatch, mock_user, identifier, expected_limit
):
    """A self-hosted request gets the context window of the matched models.yml entry.

    Uses the real ModelSelectionConfig and context vars, from the header to the limit that DWS reads. Self-hosted models
    reach only a gateway that serves custom models.
    """
    monkeypatch.setattr(get_config().custom_models, "enabled", True)
    current_user.set(mock_user)
    interceptor = ModelMetadataInterceptor()

    handler_call_details = MagicMock()
    handler_call_details.invocation_metadata = [
        (
            "x-gitlab-agent-platform-model-metadata",
            json.dumps(
                {
                    "provider": "openai",
                    "name": "claude_3",
                    "endpoint": "https://example.com",
                    "api_key": "key",
                    "identifier": identifier,
                }
            ),
        ),
    ]

    fake_config = MagicMock()
    fake_config.model_keys.model_dump.return_value = {}
    fake_config.fireworks_api_base_url = ""

    with patch(
        "duo_workflow_service.interceptors.model_metadata_interceptor.get_config",
        return_value=fake_config,
    ):
        await interceptor.intercept_service(AsyncMock(), handler_call_details)

    assert get_current_model_max_context_token_limit() == expected_limit


AGENT_PLATFORM = "duo_agent_platform"
AGENTIC_CHAT = "duo_agent_platform_agentic_chat"
METHOD = "/DuoWorkflow/ExecuteWorkflow"
NOT_ALLOWED_FOR_AGENT_PLATFORM = {
    "provider": "gitlab",
    "identifier": "codestral_2508_fireworks",
    "feature_setting": AGENT_PLATFORM,
}


def _agent_platform_default() -> str:
    return (
        ModelSelectionConfig.instance()
        .get_unit_primitive_config_map()[AGENT_PLATFORM]
        .default_model_identifiers[0]
    )


def _call_details(model_metadata: dict) -> MagicMock:
    details = MagicMock()
    details.method = METHOD
    details.invocation_metadata = [
        ("x-gitlab-agent-platform-model-metadata", json.dumps(model_metadata))
    ]
    return details


async def _intercept(model_metadata: dict):
    """Run the interceptor with the real config; return its result and the metadata the call sees."""
    seen = {}

    async def continuation(_):
        seen["default"] = current_model_metadata_context.get()
        seen["by_tag"] = current_model_metadata_with_size_context.get()
        return "continued"

    result = await ModelMetadataInterceptor().intercept_service(
        continuation, _call_details(model_metadata)
    )
    return result, seen


@pytest.fixture(name="cloud_gateway")
def cloud_gateway_fixture(monkeypatch, mock_user):
    """Run as GitLab's own gateway: a gateway that serves custom models skips the allowlist check."""
    monkeypatch.setattr(get_config().custom_models, "enabled", False)
    token = current_user.set(mock_user)
    yield
    current_user.reset(token)


@pytest.mark.asyncio
@pytest.mark.usefixtures("cloud_gateway", "feature_allowlist_mode")
class TestFeatureAllowlist:
    @pytest.mark.parametrize("feature_allowlist_mode", ["log"], indirect=True)
    async def test_log_mode_serves_the_model_and_logs_the_mismatch(self):
        assert (
            "codestral_2508_fireworks"
            not in ModelSelectionConfig.instance()
            .get_unit_primitive_config_map()[AGENT_PLATFORM]
            .allowed_model_identifiers
        )

        with capture_logs() as logs:
            result, seen = await _intercept(NOT_ALLOWED_FOR_AGENT_PLATFORM)

        assert result == "continued"
        assert seen["default"].llm_definition.gitlab_identifier == (
            "codestral_2508_fireworks"
        )
        assert [
            (entry["reason"], entry["surface"], entry["method"])
            for entry in logs
            if entry["event"] == "Model allowlist mismatch"
        ] == [("model_not_allowed", "dws", METHOD)]

    @pytest.mark.parametrize("feature_allowlist_mode", ["fallback"], indirect=True)
    async def test_fallback_mode_serves_the_feature_default(self):
        result, seen = await _intercept(NOT_ALLOWED_FOR_AGENT_PLATFORM)

        assert result == "continued"
        assert seen["default"].llm_definition.gitlab_identifier == (
            _agent_platform_default()
        )
        assert seen["by_tag"].default is seen["default"]

    @pytest.mark.parametrize("feature_allowlist_mode", ["fallback"], indirect=True)
    async def test_fallback_mode_leaves_an_unknown_feature_on_the_prompt_default(
        self,
    ):
        result, seen = await _intercept(
            {
                "provider": "gitlab",
                "identifier": "codestral_2508_fireworks",
                "feature_setting": "no_such_feature",
            }
        )

        assert result == "continued"
        assert seen == {"default": None, "by_tag": None}

    @pytest.mark.parametrize("feature_allowlist_mode", ["enforce"], indirect=True)
    async def test_enforce_mode_rejects_the_call(self):
        continuation = AsyncMock()
        handler = await ModelMetadataInterceptor().intercept_service(
            continuation, _call_details(NOT_ALLOWED_FOR_AGENT_PLATFORM)
        )
        context = AsyncMock()

        await handler.unary_unary(None, context)

        continuation.assert_not_called()
        context.abort.assert_awaited_once_with(
            grpc.StatusCode.PERMISSION_DENIED,
            "Model 'codestral_2508_fireworks' is not available for 'duo_agent_platform'",
        )

    @pytest.mark.parametrize("feature_allowlist_mode", ["enforce"], indirect=True)
    @pytest.mark.parametrize(
        "with_feature_setting",
        [
            pytest.param(True, id="allowed-model"),
            pytest.param(False, id="resume-replay-without-feature"),
        ],
    )
    async def test_enforce_mode_serves_an_allowed_model(self, with_feature_setting):
        model_metadata = (
            {
                "provider": "gitlab",
                "identifier": _agent_platform_default(),
                "feature_setting": AGENT_PLATFORM,
            }
            if with_feature_setting
            else {"provider": "gitlab", "name": _agent_platform_default()}
        )

        result, seen = await _intercept(model_metadata)

        assert result == "continued"
        assert seen["default"].llm_definition.gitlab_identifier == (
            _agent_platform_default()
        )

    @pytest.mark.parametrize("feature_allowlist_mode", ["enforce"], indirect=True)
    async def test_enforce_mode_keeps_an_identifier_without_a_feature_with_a_note(
        self,
    ):
        with capture_logs() as logs:
            result, seen = await _intercept(
                {"provider": "gitlab", "identifier": "codestral_2508_fireworks"}
            )

        assert result == "continued"
        assert seen["default"].llm_definition.gitlab_identifier == (
            "codestral_2508_fireworks"
        )
        assert seen["by_tag"].default is seen["default"]
        assert [
            (entry["reason"], entry["surface"], entry["method"])
            for entry in logs
            if entry["event"] == "Model allowlist note"
        ] == [("missing_feature_setting", "dws", METHOD)]

    @pytest.mark.parametrize(
        "feature_allowlist_mode", ["log", "fallback", "enforce"], indirect=True
    )
    async def test_serves_the_feature_default_for_the_load_balanced_default(self):
        defaults = (
            ModelSelectionConfig.instance()
            .get_unit_primitive_config_map()[AGENTIC_CHAT]
            .default_model_identifiers
        )
        # `/v1/models/definitions` lists the load-balanced default for a feature with several default models.
        assert len(defaults) > 1

        with capture_logs() as logs:
            result, seen = await _intercept(
                {
                    "provider": "gitlab",
                    "identifier": f"{DEFAULT_MODEL_REF_PREFIX}{AGENTIC_CHAT}",
                    "feature_setting": AGENTIC_CHAT,
                }
            )

        assert result == "continued"
        assert seen["default"].llm_definition.gitlab_identifier in defaults
        # Model routing can rewrite the default, as for a request without an identifier.
        assert seen["by_tag"].feature_setting == AGENTIC_CHAT
        assert [entry for entry in logs if entry["log_level"] == "warning"] == []

    @pytest.mark.parametrize("feature_allowlist_mode", ["enforce"], indirect=True)
    async def test_enforce_mode_rejects_a_provider_the_gateway_does_not_serve(self):
        continuation = AsyncMock()
        handler = await ModelMetadataInterceptor().intercept_service(
            continuation,
            _call_details(
                {
                    "provider": "anthropic",
                    "name": _agent_platform_default(),
                    "feature_setting": AGENT_PLATFORM,
                }
            ),
        )
        context = AsyncMock()

        await handler.unary_unary(None, context)

        continuation.assert_not_called()
        context.abort.assert_awaited_once_with(
            grpc.StatusCode.PERMISSION_DENIED,
            "This gateway does not serve models from provider 'anthropic'",
        )


@pytest.mark.asyncio
@pytest.mark.usefixtures("cloud_gateway")
@pytest.mark.parametrize("effort", ["high", "turbo"])
async def test_effort_level_applies_only_to_the_picked_model(effort):
    """The level reaches the picked model as sent, and never the tag models."""
    result, seen = await _intercept(
        {
            "provider": "gitlab",
            "feature_setting": AGENT_PLATFORM,
            "identifier": "claude_sonnet_5_5",
            "effort": effort,
        }
    )

    assert result == "continued"
    assert seen["default"].llm_definition.gitlab_identifier == "claude_sonnet_5_5"
    assert seen["default"].effort == effort
    assert all(model.effort is None for model in seen["by_tag"].by_tag.values())


@pytest.mark.asyncio
async def test_self_hosted_model_keeps_any_effort_level(monkeypatch, mock_user):
    """Self-hosted entries list no levels, so the level reaches the customer's provider as sent."""
    monkeypatch.setattr(get_config().custom_models, "enabled", True)
    token = current_user.set(mock_user)
    try:
        result, seen = await _intercept(
            {
                "provider": "openai",
                "name": "claude_3",
                "endpoint": "https://example.com",
                "api_key": "key",
                "identifier": "anthropic/claude-sonnet-4-6",
                "effort": "turbo",
            }
        )
    finally:
        current_user.reset(token)

    assert result == "continued"
    assert seen["default"].is_custom_model
    assert seen["default"].effort == "turbo"


MMI_BOUNDARY_CHAT = "duo_agent_platform_agentic_chat"


MMI_BOUNDARY_EXECUTE = "/DuoWorkflow/ExecuteWorkflow"


MMI_BOUNDARY_PICK = "claude_haiku_5_5"


MMI_BOUNDARY_SMALL_TAG_MODEL = "claude_haiku_4_5_20251001_vertex"


MMI_BOUNDARY_ACME = {"set_by": "acme", "policy_version": 7}


MMI_BOUNDARY_SELF_HOSTED = {
    "provider": "openai",
    "name": "claude_3",
    "endpoint": "https://example.com",
    "api_key": "key",
    "identifier": "custom_openai/claude-sonnet-4-6",
}


MMI_BOUNDARY_AMAZON_Q = {
    "provider": "amazon_q",
    "name": "amazon_q",
    "role_arn": "arn:aws:iam::123456789012:role/q",
}


def _mmi_boundary_claim(*levels, **overrides):
    return {
        "v": 1,
        "gitlab_hosted_models_allowed": True,
        "self_hosted_models_allowed": True,
        "levels": list(levels),
        **overrides,
    }


def _mmi_boundary_boundary(claim):
    model_boundary_ctx.set(parse_model_boundary(claim))


def _mmi_boundary_details(model_metadata, method=MMI_BOUNDARY_EXECUTE):
    details = MagicMock()
    details.method = method
    details.invocation_metadata = [
        ("x-gitlab-agent-platform-model-metadata", json.dumps(model_metadata))
    ]
    return details


async def _mmi_boundary_intercept(model_metadata, method=MMI_BOUNDARY_EXECUTE):
    seen = {}

    async def continuation(_):
        seen["default"] = current_model_metadata_context.get()
        seen["by_tag"] = current_model_metadata_with_size_context.get()
        seen["refusal"] = model_boundary_refusal_ctx.get()
        return "continued"

    result = await ModelMetadataInterceptor().intercept_service(
        continuation, _mmi_boundary_details(model_metadata, method)
    )
    return result, seen


def _mmi_boundary_pick(identifier=MMI_BOUNDARY_PICK):
    return {
        "provider": "gitlab",
        "identifier": identifier,
        "feature_setting": MMI_BOUNDARY_CHAT,
    }


def _mmi_boundary_identifier(metadata):
    return metadata.llm_definition.gitlab_identifier


class _PlainCloudGateway:
    @pytest.fixture
    def cloud_gateway(self, monkeypatch):
        """Run as GitLab's own gateway.

        Unlike the module's ``cloud_gateway``, it leaves the user to the test.
        """
        monkeypatch.setattr(get_config().custom_models, "enabled", False)


class _BoundaryContext(_PlainCloudGateway):
    @pytest.fixture(autouse=True)
    def reset_context(self):
        tokens = [
            model_boundary_ctx.set(None),
            model_boundary_reroute_ctx.set(None),
            model_boundary_refusal_ctx.set(None),
            current_model_metadata_context.set(None),
            current_model_metadata_with_size_context.set(None),
        ]
        current_user.set(
            CloudConnectorUser(True, claims=UserClaims(gitlab_realm="saas"))
        )
        yield
        for var, token in zip(
            (
                model_boundary_ctx,
                model_boundary_reroute_ctx,
                model_boundary_refusal_ctx,
                current_model_metadata_context,
                current_model_metadata_with_size_context,
            ),
            tokens,
        ):
            var.reset(token)


class TestModelMetadataInterceptorBoundary(_BoundaryContext):
    """The model boundary in ModelMetadataInterceptor: the default model, a pick and a replayed model.

    The tag models wait for the flow (TestBoundTagModels).
    """

    @pytest.mark.usefixtures("cloud_gateway", "feature_allowlist_mode")
    @pytest.mark.asyncio
    class TestModelBoundary:
        async def test_no_boundary_changes_nothing(self):
            result, seen = await _mmi_boundary_intercept(_mmi_boundary_pick())

            assert result == "continued"
            assert _mmi_boundary_identifier(seen["default"]) == MMI_BOUNDARY_PICK
            assert (
                _mmi_boundary_identifier(seen["by_tag"].by_tag["small"])
                == MMI_BOUNDARY_SMALL_TAG_MODEL
            )
            assert seen["refusal"] is None

        async def test_an_allowed_pick_and_its_tags_run(self):
            _mmi_boundary_boundary(
                _mmi_boundary_claim({**MMI_BOUNDARY_ACME, "models": ["gpt_6_astra"]})
            )

            result, seen = await _mmi_boundary_intercept(_mmi_boundary_pick())

            assert result == "continued"
            assert _mmi_boundary_identifier(seen["default"]) == MMI_BOUNDARY_PICK
            assert set(seen["by_tag"].by_tag) == {
                "small",
                "large",
                "tool_approval_review",
            }
            assert seen["refusal"] is None

        async def test_a_blocked_pick_refuses_the_run_and_is_never_replaced(self):
            _mmi_boundary_boundary(
                _mmi_boundary_claim(
                    {
                        **MMI_BOUNDARY_ACME,
                        "models": ["claude_haiku_5_5"],
                        "reasons": {"claude_haiku_5_5": "cost"},
                    }
                )
            )

            result, seen = await _mmi_boundary_intercept(_mmi_boundary_pick())

            assert result == "continued"
            assert seen["default"] is None and seen["by_tag"] is None
            refusal = seen["refusal"]
            assert isinstance(refusal, ModelBoundaryRefusal)
            assert refusal.body() == {
                "error": "model_not_allowed",
                "rule": "boundary.model",
                "set_by": "acme",
                "policy_version": 7,
                "requested_model": MMI_BOUNDARY_PICK,
                "message": refusal.message,
            }
            _assert_names(refusal.message, "acme", "Claude Haiku 5.5")

        async def test_the_pick_is_refused_before_the_allowlist_could_replace_it(
            self, monkeypatch
        ):
            monkeypatch.setattr(
                get_config().model_selection, "feature_allowlist_mode_dws", "fallback"
            )
            _mmi_boundary_boundary(
                _mmi_boundary_claim(
                    {**MMI_BOUNDARY_ACME, "models": ["claude_haiku_5_5"]}
                )
            )

            _, seen = await _mmi_boundary_intercept(_mmi_boundary_pick())

            assert seen["default"] is None
            assert seen["refusal"].rule == "boundary.model"

        async def test_a_blocked_tag_model_waits_for_the_flow(self):
            # Agentic Chat asks for no tag, so blocking its small tag model must not stop it here.
            _mmi_boundary_boundary(
                _mmi_boundary_claim(
                    {**MMI_BOUNDARY_ACME, "models": ["claude_haiku_4_5"]}
                )
            )

            result, seen = await _mmi_boundary_intercept(
                {
                    "provider": "gitlab",
                    "identifier": "claude_sonnet_5_5",
                    "feature_setting": MMI_BOUNDARY_CHAT,
                }
            )

            assert result == "continued"
            assert seen["refusal"] is None
            assert _mmi_boundary_identifier(seen["default"]) == "claude_sonnet_5_5"
            assert (
                _mmi_boundary_identifier(seen["by_tag"].by_tag["small"])
                == MMI_BOUNDARY_SMALL_TAG_MODEL
            )

        async def test_a_blocked_default_refuses_the_run(self):
            # A replay of a previously used model, as Rails sends it on resume, is the default here.
            _mmi_boundary_boundary(
                _mmi_boundary_claim(
                    {**MMI_BOUNDARY_ACME, "models": ["claude_sonnet_5_5"]}
                )
            )

            _, seen = await _mmi_boundary_intercept(
                {"provider": "gitlab", "name": "claude_sonnet_5_5"}
            )

            assert seen["default"] is None
            assert seen["refusal"].requested_model == "claude_sonnet_5_5"
            assert seen["refusal"].rule == "boundary.model"

        async def test_a_replayed_model_on_resume_is_checked(self):
            _mmi_boundary_boundary(
                _mmi_boundary_claim({**MMI_BOUNDARY_ACME, "families": ["Claude"]})
            )

            _, seen = await _mmi_boundary_intercept(
                {
                    "provider": "gitlab",
                    "name": MMI_BOUNDARY_PICK,
                    "api_key": "",
                    "endpoint": None,
                }
            )

            assert seen["default"] is None
            assert seen["refusal"].rule == "boundary.family"

        async def test_a_provider_block_reroutes_inside_the_base_model_and_records_it(
            self,
        ):
            _mmi_boundary_boundary(
                _mmi_boundary_claim({**MMI_BOUNDARY_ACME, "providers": ["Anthropic"]})
            )

            result, seen = await _mmi_boundary_intercept(_mmi_boundary_pick())

            assert result == "continued"
            assert seen["refusal"] is None
            served = seen["default"]
            assert served.llm_definition.base_model == "claude_haiku_5_5"
            assert served.llm_definition.provider != "Anthropic"
            reroute = model_boundary_reroute_ctx.get()
            assert reroute.requested_model == MMI_BOUNDARY_PICK
            assert reroute.served_model == _mmi_boundary_identifier(served)
            assert reroute.set_by == "acme"

        async def test_a_rerouted_pick_keeps_its_effort_level(self):
            _mmi_boundary_boundary(
                _mmi_boundary_claim({**MMI_BOUNDARY_ACME, "providers": ["Anthropic"]})
            )

            result, seen = await _mmi_boundary_intercept(
                {**_mmi_boundary_pick(), "effort": "high"}
            )

            assert result == "continued"
            assert seen["default"].llm_definition.provider != "Anthropic"
            assert seen["default"].effort == "high"

        # Claude Opus 5 offers max on Anthropic and Vertex; its Bedrock variant stops at xhigh.
        @pytest.mark.parametrize(
            ("effort", "kept"),
            [
                pytest.param("xhigh", "xhigh", id="supported-carries-over"),
                pytest.param("max", None, id="unsupported-dropped"),
                pytest.param(None, None, id="none-stays-none"),
            ],
        )
        async def test_a_rerouted_pick_keeps_a_level_the_variant_offers(
            self, effort, kept
        ):
            _mmi_boundary_boundary(
                _mmi_boundary_claim(
                    {
                        **MMI_BOUNDARY_ACME,
                        "providers": ["Anthropic", "Gemini Enterprise Agent Platform"],
                    }
                )
            )

            result, seen = await _mmi_boundary_intercept(
                {**_mmi_boundary_pick("claude_opus_5"), "effort": effort}
            )

            assert result == "continued"
            assert _mmi_boundary_identifier(seen["default"]) == "claude_opus_5_bedrock"
            assert seen["default"].effort == kept

        async def test_a_default_pick_drops_a_level_its_variant_does_not_offer(self):
            _mmi_boundary_boundary(
                _mmi_boundary_claim(
                    {
                        **MMI_BOUNDARY_ACME,
                        "providers": ["Anthropic", "Gemini Enterprise Agent Platform"],
                    }
                )
            )

            feature = ModelSelectionConfig.instance().get_resolved_unit_primitive_config_map()[
                MMI_BOUNDARY_CHAT
            ]
            # Pin the fallback, so the test does not depend on which Bedrock model is first in the list.
            with patch.object(feature, "selectable_models", ["claude_opus_5_bedrock"]):
                result, seen = await _mmi_boundary_intercept(
                    {
                        "provider": "gitlab",
                        "feature_setting": MMI_BOUNDARY_CHAT,
                        "effort": "max",
                    }
                )

            assert result == "continued"
            ran = seen["default"].llm_definition
            assert _mmi_boundary_identifier(seen["default"]) == "claude_opus_5_bedrock"
            assert allows_model(ran)
            assert seen["default"].effort is None

        async def test_without_a_boundary_a_default_pick_keeps_the_level(self):
            model_boundary_ctx.set(None)

            _, seen = await _mmi_boundary_intercept(
                {
                    "provider": "gitlab",
                    "feature_setting": MMI_BOUNDARY_CHAT,
                    "effort": "max",
                }
            )

            assert seen["default"].effort == "max"

        async def test_a_malformed_claim_denies_everything(self):
            model_boundary_ctx.set(parse_model_boundary({"v": 2}))

            _, seen = await _mmi_boundary_intercept(_mmi_boundary_pick())

            assert seen["default"] is None
            assert seen["refusal"].rule == "boundary.malformed"

        async def test_gitlab_hosted_models_off_refuses(self):
            _mmi_boundary_boundary(
                _mmi_boundary_claim(
                    {"set_by": "instance", "policy_version": 3},
                    gitlab_hosted_models_allowed=False,
                )
            )

            _, seen = await _mmi_boundary_intercept(_mmi_boundary_pick())

            assert seen["refusal"].rule == "boundary.gitlab_hosted"
            assert seen["refusal"].set_by == "instance"

        async def test_an_unknown_catalog_entry_refuses_under_a_block(self):
            _mmi_boundary_boundary(
                _mmi_boundary_claim({**MMI_BOUNDARY_ACME, "models": ["gpt_6_astra"]})
            )

            result, seen = await _mmi_boundary_intercept(
                _mmi_boundary_pick("no_such_model")
            )

            assert result == "continued"
            assert seen["default"] is None
            assert seen["refusal"].rule == "boundary.model"
            assert seen["refusal"].requested_model == "no_such_model"

        async def test_an_unknown_catalog_entry_falls_back_as_today_without_a_boundary(
            self,
        ):
            result, seen = await _mmi_boundary_intercept(
                _mmi_boundary_pick("no_such_model")
            )

            assert result == "continued"
            assert seen == {"default": None, "by_tag": None, "refusal": None}

        async def test_other_methods_abort_with_the_refusal_json(self):
            _mmi_boundary_boundary(
                _mmi_boundary_claim(
                    {**MMI_BOUNDARY_ACME, "models": ["claude_haiku_5_5"]}
                )
            )
            continuation = AsyncMock()

            handler = await ModelMetadataInterceptor().intercept_service(
                continuation,
                _mmi_boundary_details(
                    _mmi_boundary_pick(), method="/DuoWorkflow/GenerateToken"
                ),
            )
            context = AsyncMock()
            await handler.unary_unary(None, context)

            continuation.assert_not_called()
            code, details = context.abort.await_args.args
            assert code == grpc.StatusCode.PERMISSION_DENIED
            body = json.loads(details)
            assert body["error"] == "model_not_allowed"
            assert body["rule"] == "boundary.model"
            assert body["set_by"] == "acme"
            assert body["requested_model"] == MMI_BOUNDARY_PICK

        async def test_other_methods_log_the_refusal(self):
            _mmi_boundary_boundary(
                _mmi_boundary_claim(
                    {**MMI_BOUNDARY_ACME, "models": ["claude_haiku_5_5"]}
                )
            )

            with capture_logs() as logs:
                await ModelMetadataInterceptor().intercept_service(
                    AsyncMock(),
                    _mmi_boundary_details(
                        _mmi_boundary_pick(), method="/DuoWorkflow/GenerateToken"
                    ),
                )

            [entry] = [
                e for e in logs if e["event"] == "Model boundary refused the request"
            ]
            assert entry["model_boundary_outcome"] == "refused"
            assert entry["model_boundary_rule"] == "boundary.model"
            assert entry["model_boundary_set_by"] == "acme"
            assert (
                entry["model_boundary_policy_version"]
                == MMI_BOUNDARY_ACME["policy_version"]
            )
            assert entry["model_boundary_requested_model"] == MMI_BOUNDARY_PICK
            assert entry["method"] == "/DuoWorkflow/GenerateToken"

        async def test_other_methods_abort_for_an_unknown_catalog_entry_under_a_block(
            self,
        ):
            _mmi_boundary_boundary(
                _mmi_boundary_claim({**MMI_BOUNDARY_ACME, "models": ["gpt_6_astra"]})
            )
            continuation = AsyncMock()

            handler = await ModelMetadataInterceptor().intercept_service(
                continuation,
                _mmi_boundary_details(
                    _mmi_boundary_pick("no_such_model"),
                    method="/DuoWorkflow/GenerateToken",
                ),
            )
            context = AsyncMock()
            await handler.unary_unary(None, context)

            continuation.assert_not_called()
            code, details = context.abort.await_args.args
            assert code == grpc.StatusCode.PERMISSION_DENIED
            body = json.loads(details)
            assert body["rule"] == "boundary.model"
            assert body["requested_model"] == "no_such_model"

        async def test_a_self_hosted_model_is_refused_when_the_boundary_turns_them_off(
            self, monkeypatch
        ):
            monkeypatch.setattr(get_config().custom_models, "enabled", True)
            _mmi_boundary_boundary(
                _mmi_boundary_claim(
                    {"set_by": "instance", "policy_version": 3},
                    self_hosted_models_allowed=False,
                )
            )

            result, seen = await _mmi_boundary_intercept(MMI_BOUNDARY_SELF_HOSTED)

            assert result == "continued"
            assert seen["default"] is None
            assert seen["refusal"].rule == "boundary.self_hosted"
            assert seen["refusal"].set_by == "instance"
            assert seen["refusal"].requested_model == "custom_openai/claude-sonnet-4-6"

        async def test_a_self_hosted_model_the_boundary_allows_runs_as_sent_with_no_note(
            self, monkeypatch
        ):
            monkeypatch.setattr(get_config().custom_models, "enabled", True)
            _mmi_boundary_boundary(
                _mmi_boundary_claim(
                    {**MMI_BOUNDARY_ACME, "models": ["claude_sonnet_5_5"]}
                )
            )

            result, seen = await _mmi_boundary_intercept(MMI_BOUNDARY_SELF_HOSTED)

            assert result == "continued"
            assert seen["refusal"] is None
            assert seen["default"].is_custom_model
            assert seen["default"].identifier == "custom_openai/claude-sonnet-4-6"
            assert model_boundary_note_ctx.get() is None

        async def test_amazon_q_runs_outside_the_boundary(self):
            _mmi_boundary_boundary(
                _mmi_boundary_claim(
                    {"set_by": "instance", "policy_version": 3},
                    gitlab_hosted_models_allowed=False,
                    self_hosted_models_allowed=False,
                )
            )

            result, seen = await _mmi_boundary_intercept(MMI_BOUNDARY_AMAZON_Q)

            assert result == "continued"
            assert seen["refusal"] is None
            assert seen["default"].provider == "amazon_q"
            assert model_boundary_note_ctx.get() is None


GITLAB = "https://gitlab.example.com"


SET_ASIDE = "x-gitlab-model-boundary-set-aside"


RUN_VARS = (
    model_boundary_ctx,
    model_boundary_reroute_ctx,
    model_boundary_default_swap_ctx,
    model_boundary_refusal_ctx,
    model_boundary_note_ctx,
    current_model_metadata_context,
    current_model_metadata_with_size_context,
)


def _instance_token(issuer=GITLAB, realm="saas"):
    current_user.set(
        CloudConnectorUser(True, claims=UserClaims(gitlab_realm=realm, issuer=issuer))
    )


async def _run(model_metadata, *extra, tags=None):
    """Run ModelMetadataInterceptor on an ExecuteWorkflow call and return what the run saw.

    With ``tags``, the run binds those tag models first, as a flow that asks for them does.
    """
    seen = {}

    async def continuation(_):
        if tags is not None:
            bound_tag_models(tags, current_user.get())
        default = current_model_metadata_context.get()
        seen["note"] = model_boundary_note_ctx.get()
        seen["default"] = default
        seen["ran"] = default and default.llm_definition.gitlab_identifier
        seen["refusal"] = model_boundary_refusal_ctx.get()
        seen["reroute"] = model_boundary_reroute_ctx.get()
        seen["by_tag"] = current_model_metadata_with_size_context.get()
        return "continued"

    details = MagicMock()
    details.method = METHOD
    details.invocation_metadata = [
        ("x-gitlab-agent-platform-model-metadata", json.dumps(model_metadata)),
        *extra,
    ]
    await ModelMetadataInterceptor().intercept_service(continuation, details)
    return seen


class _RunContext(_PlainCloudGateway):
    """Fresh context variables and an instance token for each test.

    A subclass sets the token's realm and whether CustomersDot is configured.
    """

    REALM = "saas"
    CUSTOMERS_DOT: Optional[str] = None

    @pytest.fixture(autouse=True)
    def reset_context(self, monkeypatch):
        monkeypatch.setenv("DUO_WORKFLOW_AUTH__OIDC_GITLAB_URL", GITLAB)
        if self.CUSTOMERS_DOT:
            monkeypatch.setenv(
                "DUO_WORKFLOW_AUTH__OIDC_CUSTOMER_PORTAL_URL", self.CUSTOMERS_DOT
            )
        else:
            monkeypatch.delenv(
                "DUO_WORKFLOW_AUTH__OIDC_CUSTOMER_PORTAL_URL", raising=False
            )
        monkeypatch.delenv("AIGW_CUSTOMER_PORTAL_URL", raising=False)
        tokens = [var.set(None) for var in RUN_VARS]
        _instance_token(realm=self.REALM)
        yield
        for var, token in zip(RUN_VARS, tokens):
            var.reset(token)


NOTE_HAIKU_BEDROCK = "claude_haiku_4_5_20251001_bedrock"


def _note_claim(*levels):
    return {
        "v": 1,
        "gitlab_hosted_models_allowed": True,
        "self_hosted_models_allowed": True,
        "levels": list(levels),
    }


def _note_boundary(*levels):
    model_boundary_ctx.set(parse_model_boundary(_note_claim(*levels)))


def _note_pick(identifier):
    return {
        "provider": "gitlab",
        "identifier": identifier,
        "feature_setting": AGENTIC_CHAT,
    }


NOTE_DEFAULT = {"provider": "gitlab", "feature_setting": AGENTIC_CHAT}


def _note_ran(seen):
    return seen["default"].llm_definition.gitlab_identifier


def _note_ran_allowed(seen, *blocked):
    """The display name of the model that ran, which the boundary allows and isn't one of the blocked bases."""
    ran = seen["default"].llm_definition
    assert allows_model(ran)
    assert ran.base_model not in blocked
    return ran.name.split(" - ")[0]


class TestModelMetadataInterceptorNote(_RunContext):
    """The Agentic Chat note: what ModelMetadataInterceptor decides the run shows when the boundary changed what
    ran.

    The three sentences are pinned character for character, on .com levels and with "This instance". The note reports
    the model that runs, from where it was finally chosen. Rails' set-aside value decides nothing: it is read only
    beside a token no client holds, only for a request that names no model, and only when the catalog knows it and this
    boundary blocks it.
    """

    @pytest.fixture(autouse=True)
    def use_catalog(self, request):
        """The catalog; parametrize indirectly with Agentic Chat's default pool, for a single default."""
        pool = getattr(request, "param", None)
        config = ModelSelectionConfig(
            default_models_override={AGENTIC_CHAT: pool} if pool else {}
        )
        with patch.object(ModelSelectionConfig, "instance", return_value=config):
            yield

    @pytest.mark.usefixtures("cloud_gateway", "feature_allowlist_mode")
    @pytest.mark.asyncio
    class TestReroute:
        async def test_names_the_model_and_provider_that_ran_and_the_level(self):
            _note_boundary(
                {"set_by": "acme", "policy_version": 1},
                {
                    "set_by": "acme/platform",
                    "policy_version": 2,
                    "providers": ["Bedrock"],
                },
            )

            ran = first_other_variant(NOTE_HAIKU_BEDROCK, AGENTIC_CHAT, {"Bedrock"})

            seen = await _run(_note_pick(NOTE_HAIKU_BEDROCK))

            assert _note_ran(seen) == ran.gitlab_identifier
            _assert_names(
                seen["note"],
                "Claude Haiku 4.5",
                ran.provider,
                "acme/platform",
                "Bedrock",
            )

        async def test_names_this_instance(self):
            _note_boundary(
                {"set_by": "instance", "policy_version": 3, "providers": ["Bedrock"]}
            )

            seen = await _run(_note_pick(NOTE_HAIKU_BEDROCK))

            _assert_names(
                seen["note"],
                "Claude Haiku 4.5",
                "Anthropic",
                "This instance",
                "Bedrock",
            )

        async def test_a_tag_models_reroute_is_not_the_runs(self):
            # Only the small tag model's provider is blocked; the pick runs as named.
            _note_boundary(
                {
                    "set_by": "acme",
                    "policy_version": 1,
                    "providers": ["Gemini Enterprise Agent Platform"],
                }
            )

            seen = await _run(_note_pick("claude_haiku_5_5"))

            assert seen["refusal"] is None
            assert _note_ran(seen) == "claude_haiku_5_5"
            assert seen["note"] is None

    @pytest.mark.usefixtures("cloud_gateway", "feature_allowlist_mode")
    @pytest.mark.asyncio
    class TestGitLabDefaultBlocked:
        @pytest.mark.parametrize("use_catalog", [["claude_sonnet_4_6"]], indirect=True)
        async def test_a_single_default(self):
            _note_boundary(
                {
                    "set_by": "acme",
                    "policy_version": 1,
                    "models": ["claude_sonnet_4_6"],
                    "reasons": {"claude_sonnet_4_6": "cost"},
                }
            )

            seen = await _run(NOTE_DEFAULT)

            ran = _note_ran_allowed(seen, "claude_sonnet_4_6")
            _assert_names(seen["note"], ran, "acme", "Claude Sonnet 4.6")

        @pytest.mark.parametrize(
            "use_catalog", [["claude_sonnet_4_6", "claude_opus_4_7"]], indirect=True
        )
        async def test_a_whole_pool_names_its_first_member(self):
            _note_boundary(
                {
                    "set_by": "instance",
                    "policy_version": 3,
                    "models": ["claude_sonnet_4_6", "claude_opus_4_7"],
                }
            )

            seen = await _run(NOTE_DEFAULT)

            ran = _note_ran_allowed(seen, "claude_sonnet_4_6", "claude_opus_4_7")
            _assert_names(seen["note"], ran, "This instance", "Claude Sonnet 4.6")

        @pytest.mark.parametrize(
            "use_catalog", [["claude_sonnet_4_6", "claude_opus_4_7"]], indirect=True
        )
        async def test_part_of_a_pool_is_still_the_gitlab_default(self):
            _note_boundary(
                {"set_by": "acme", "policy_version": 1, "models": ["claude_sonnet_4_6"]}
            )

            seen = await _run(NOTE_DEFAULT)

            assert _note_ran(seen) == "claude_opus_4_7"
            assert seen["note"] is None

    @pytest.mark.usefixtures("cloud_gateway", "feature_allowlist_mode")
    @pytest.mark.asyncio
    class TestConfiguredModelSetAside:
        BLOCKS_HAIKU = {
            "set_by": "acme",
            "policy_version": 1,
            "models": ["claude_haiku_5_5"],
            "reasons": {"claude_haiku_5_5": "cost"},
        }

        async def test_names_the_default_that_ran_and_the_configured_model(self):
            _note_boundary(self.BLOCKS_HAIKU)

            seen = await _run(NOTE_DEFAULT, (SET_ASIDE, "claude_haiku_5_5"))

            assert _note_ran(seen) == "claude_sonnet_5_5_vertex"
            _assert_names(
                seen["note"],
                "Claude Sonnet 5.5",
                "acme",
                "Claude Haiku 5.5",
                "Agentic Chat",
            )

        async def test_names_this_instance(self):
            _note_boundary({**self.BLOCKS_HAIKU, "set_by": "instance"})

            seen = await _run(NOTE_DEFAULT, (SET_ASIDE, "claude_haiku_5_5"))

            _assert_names(
                seen["note"],
                "Claude Sonnet 5.5",
                "This instance",
                "Claude Haiku 5.5",
                "Agentic Chat",
            )

        async def test_a_customers_dot_token_counts(self, monkeypatch):
            monkeypatch.setenv(
                "DUO_WORKFLOW_AUTH__OIDC_CUSTOMER_PORTAL_URL",
                "https://customers.gitlab.com",
            )
            _instance_token("https://customers.gitlab.com")
            _note_boundary(self.BLOCKS_HAIKU)

            seen = await _run(NOTE_DEFAULT, (SET_ASIDE, "claude_haiku_5_5"))

            _assert_names(seen["note"], "Claude Sonnet 5.5", "acme", "Claude Haiku 5.5")

        @pytest.mark.parametrize(
            "issuer",
            [
                "gitlab-duo-workflow-service",
                "gitlab-ai-gateway",
                "https://evil.example.com",
            ],
        )
        async def test_a_token_a_client_can_hold_is_ignored(self, issuer):
            _instance_token(issuer)
            _note_boundary(self.BLOCKS_HAIKU)

            seen = await _run(NOTE_DEFAULT, (SET_ASIDE, "claude_haiku_5_5"))

            assert _note_ran(seen) == "claude_sonnet_5_5_vertex"
            assert seen["note"] is None

        @pytest.mark.parametrize(
            "value",
            [
                pytest.param("claude_opus_4_7", id="not-blocked"),
                pytest.param("no_such_model", id="unknown"),
                pytest.param('{"x": "' + "a" * 5000 + '"}', id="malformed"),
                pytest.param("", id="empty"),
            ],
        )
        async def test_a_value_the_boundary_does_not_back_changes_nothing(self, value):
            _note_boundary(self.BLOCKS_HAIKU)

            seen = await _run(NOTE_DEFAULT, (SET_ASIDE, value))

            assert seen["refusal"] is None
            assert _note_ran(seen) == "claude_sonnet_5_5_vertex"
            assert seen["note"] is None

        @pytest.mark.parametrize(
            "levels",
            [
                pytest.param(
                    (
                        {
                            "set_by": "acme",
                            "policy_version": 1,
                            "models": ["claude_haiku_5_5"],
                            "reasons": {"claude_haiku_5_5": "cost"},
                        },
                    ),
                    id="root-group",
                ),
                pytest.param(
                    (
                        {"set_by": "acme", "policy_version": 1},
                        {
                            "set_by": "acme/platform",
                            "policy_version": 2,
                            "models": ["claude_haiku_5_5"],
                        },
                    ),
                    id="subgroup",
                ),
            ],
        )
        async def test_a_request_that_names_a_model_ignores_it(self, levels):
            # The pick is a member of the default pool, so only the request's own pick can tell the note apart.
            _note_boundary(*levels)

            seen = await _run(
                _note_pick("claude_sonnet_5_5"), (SET_ASIDE, "claude_haiku_5_5")
            )

            assert _note_ran(seen) == "claude_sonnet_5_5"
            assert seen["note"] is None

        async def test_another_feature_gets_no_note(self):
            _note_boundary(self.BLOCKS_HAIKU)

            seen = await _run(
                {"provider": "gitlab", "feature_setting": "duo_agent_platform"},
                (SET_ASIDE, "claude_haiku_5_5"),
            )

            assert seen["note"] is None

        async def test_no_boundary_gets_no_note(self):
            seen = await _run(NOTE_DEFAULT, (SET_ASIDE, "claude_haiku_5_5"))

            assert seen["note"] is None

    @pytest.mark.usefixtures("cloud_gateway", "feature_allowlist_mode")
    @pytest.mark.asyncio
    class TestNoNote:
        async def test_a_run_the_boundary_did_not_change(self):
            _note_boundary(
                {"set_by": "acme", "policy_version": 1, "models": ["gpt_6_astra"]}
            )

            seen = await _run(_note_pick("claude_haiku_5_5"))

            assert seen["note"] is None

        async def test_a_refused_run(self):
            _note_boundary(
                {"set_by": "acme", "policy_version": 1, "models": ["claude_haiku_5_5"]}
            )

            seen = await _run(_note_pick("claude_haiku_5_5"))

            assert seen["refusal"] is not None
            assert seen["note"] is None

        async def test_a_note_that_cannot_be_built_is_left_out_and_changes_nothing(
            self,
        ):
            _note_boundary(
                {"set_by": "acme", "policy_version": 1, "models": ["gpt_6_astra"]}
            )

            with (
                patch(
                    "duo_workflow_service.interceptors.model_metadata_interceptor.boundary_note",
                    side_effect=RuntimeError("boom"),
                ),
                capture_logs() as cap_logs,
            ):
                seen = await _run(_note_pick("claude_haiku_5_5"))

            assert seen["note"] is None
            assert seen["refusal"] is None
            assert _note_ran(seen) == "claude_haiku_5_5"
            assert {
                "event": "Model boundary note left out",
                "error": "boom",
                "log_level": "warning",
            } in cap_logs


RAILS_HAIKU = "claude_haiku_4_5_20251001"


RAILS_HAIKU_BEDROCK = "claude_haiku_4_5_20251001_bedrock"


RAILS_HAIKU_VERTEX = "claude_haiku_4_5_20251001_vertex"


RAILS_BLOCKS_BEDROCK = {
    "set_by": "acme/platform",
    "policy_version": 2,
    "providers": ["Bedrock"],
}


def _rails_boundary(*levels):
    model_boundary_ctx.set(
        parse_model_boundary(
            {
                "v": 1,
                "gitlab_hosted_models_allowed": True,
                "self_hosted_models_allowed": True,
                "levels": [{"set_by": "acme", "policy_version": 1}, *levels],
            }
        )
    )


async def _rails_run(identifier, *extra):
    metadata = {"provider": "gitlab", "feature_setting": AGENTIC_CHAT}
    if identifier:
        metadata["identifier"] = identifier
    return await _run(metadata, *extra)


class TestModelMetadataInterceptorRailsReroute(_RunContext):
    """The Agentic Chat note after Rails re-routes an administrator's model to another provider of it.

    Rails names the variant that runs and sends the choice it set aside in the set-aside value. The case 1 note shows
    only when this boundary confirms a provider-only block on that choice, the choice and what runs share a base model,
    and what runs is allowed. The value decides nothing: it never changes which model runs, the refusal or the note's
    other cases, and a token a client can hold never has it read.
    """

    @pytest.fixture(autouse=True)
    def use_catalog(self):
        with patch.object(
            ModelSelectionConfig,
            "instance",
            return_value=ModelSelectionConfig(default_models_override={}),
        ):
            yield

    @pytest.mark.usefixtures("cloud_gateway", "feature_allowlist_mode")
    @pytest.mark.asyncio
    class TestRailsReroute:
        async def test_names_the_model_and_provider_that_run_and_the_level(self):
            _rails_boundary(RAILS_BLOCKS_BEDROCK)

            seen = await _rails_run(RAILS_HAIKU, (SET_ASIDE, RAILS_HAIKU_BEDROCK))

            assert seen["refusal"] is None
            assert seen["ran"] == RAILS_HAIKU
            _assert_names(
                seen["note"],
                "Claude Haiku 4.5",
                "Anthropic",
                "acme/platform",
                "Bedrock",
            )

        async def test_names_this_instance(self):
            _rails_boundary({**RAILS_BLOCKS_BEDROCK, "set_by": "instance"})

            seen = await _rails_run(RAILS_HAIKU, (SET_ASIDE, RAILS_HAIKU_BEDROCK))

            _assert_names(
                seen["note"],
                "Claude Haiku 4.5",
                "Anthropic",
                "This instance",
                "Bedrock",
            )

        async def test_a_customers_dot_token_counts(self, monkeypatch):
            monkeypatch.setenv(
                "DUO_WORKFLOW_AUTH__OIDC_CUSTOMER_PORTAL_URL",
                "https://customers.gitlab.com",
            )
            _instance_token("https://customers.gitlab.com")
            _rails_boundary(RAILS_BLOCKS_BEDROCK)

            seen = await _rails_run(RAILS_HAIKU, (SET_ASIDE, RAILS_HAIKU_BEDROCK))

            _assert_names(
                seen["note"],
                "Claude Haiku 4.5",
                "Anthropic",
                "acme/platform",
                "Bedrock",
            )

        async def test_its_own_reroute_wins(self):
            # Rails named a variant this boundary also blocks, so the Duo Workflow Service moves it and says so itself.
            _rails_boundary(
                {
                    **RAILS_BLOCKS_BEDROCK,
                    "providers": ["Bedrock", "Gemini Enterprise Agent Platform"],
                }
            )

            seen = await _rails_run(
                RAILS_HAIKU_VERTEX, (SET_ASIDE, RAILS_HAIKU_BEDROCK)
            )

            assert seen["ran"] == RAILS_HAIKU
            _assert_names(
                seen["note"],
                "Claude Haiku 4.5",
                "Anthropic",
                "acme/platform",
                "Gemini Enterprise Agent Platform",
            )

    @pytest.mark.usefixtures("cloud_gateway", "feature_allowlist_mode")
    @pytest.mark.asyncio
    class TestTheValueDecidesNothing:
        @pytest.mark.parametrize(
            ("boundary", "value"),
            [
                pytest.param(RAILS_BLOCKS_BEDROCK, "no_such_model", id="unknown"),
                pytest.param(
                    RAILS_BLOCKS_BEDROCK, '{"x": "' + "a" * 5000 + '"}', id="malformed"
                ),
                pytest.param(RAILS_BLOCKS_BEDROCK, "", id="empty"),
                pytest.param(
                    RAILS_BLOCKS_BEDROCK, RAILS_HAIKU, id="the-model-that-runs"
                ),
                pytest.param(
                    RAILS_BLOCKS_BEDROCK,
                    "claude_opus_5_bedrock",
                    id="another-base-model",
                ),
                pytest.param(
                    {**RAILS_BLOCKS_BEDROCK, "providers": ["Fireworks"]},
                    RAILS_HAIKU_BEDROCK,
                    id="not-blocked",
                ),
            ],
        )
        async def test_a_value_the_boundary_does_not_back_gives_no_note(
            self, boundary, value
        ):
            _rails_boundary(boundary)

            seen = await _rails_run(RAILS_HAIKU, (SET_ASIDE, value))

            assert seen["refusal"] is None
            assert seen["ran"] == RAILS_HAIKU
            assert seen["note"] is None

        async def test_a_family_block_on_the_choice_gives_no_case_1_note(self):
            # Every variant of the choice is blocked, so Rails could not have re-routed it; the named model is refused.
            _rails_boundary(
                {**RAILS_BLOCKS_BEDROCK, "providers": [], "families": ["Claude"]}
            )

            seen = await _rails_run(RAILS_HAIKU, (SET_ASIDE, RAILS_HAIKU_BEDROCK))

            assert seen["refusal"] is not None
            assert seen["note"] is None

        async def test_the_value_never_changes_what_runs(self):
            _rails_boundary(RAILS_BLOCKS_BEDROCK)

            with_value = await _rails_run(RAILS_HAIKU, (SET_ASIDE, RAILS_HAIKU_BEDROCK))
            model_boundary_note_ctx.set(None)
            without = await _rails_run(RAILS_HAIKU)

            assert with_value["ran"] == without["ran"] == RAILS_HAIKU
            assert with_value["refusal"] is None and without["refusal"] is None
            assert without["note"] is None

        @pytest.mark.parametrize(
            "issuer",
            [
                "gitlab-duo-workflow-service",
                "gitlab-ai-gateway",
                "https://evil.example.com",
            ],
        )
        async def test_a_token_a_client_can_hold_is_ignored(self, issuer):
            _instance_token(issuer)
            _rails_boundary(RAILS_BLOCKS_BEDROCK)

            seen = await _rails_run(RAILS_HAIKU, (SET_ASIDE, RAILS_HAIKU_BEDROCK))

            assert seen["ran"] == RAILS_HAIKU
            assert seen["note"] is None

        async def test_no_boundary_gets_no_note(self):
            seen = await _rails_run(RAILS_HAIKU, (SET_ASIDE, RAILS_HAIKU_BEDROCK))

            assert seen["ran"] == RAILS_HAIKU
            assert seen["note"] is None


SELF_HOSTED_CUSTOMERS_DOT = "https://customers.gitlab.com"


SELF_HOSTED_SET_ASIDE = (SET_ASIDE, "self-hosted")


SELF_HOSTED_DEFAULT = {"provider": "gitlab", "feature_setting": AGENTIC_CHAT}


class TestModelMetadataInterceptorSelfHostedNote(_RunContext):
    """The fourth Agentic Chat note through ModelMetadataInterceptor.

    Rails' reserved set-aside value for a self-hosted model reaches the note only beside a token no client holds, and
    never changes what runs.
    """

    REALM = "self-managed"
    CUSTOMERS_DOT = SELF_HOSTED_CUSTOMERS_DOT

    @pytest.fixture(autouse=True)
    def self_hosted_off(self, reset_context):  # pylint: disable=unused-argument
        model_boundary_ctx.set(
            parse_model_boundary(
                {
                    "v": 1,
                    "gitlab_hosted_models_allowed": True,
                    "self_hosted_models_allowed": False,
                    "levels": [{"set_by": "instance", "policy_version": 2}],
                }
            )
        )
        config = ModelSelectionConfig(default_models_override={})
        with patch.object(ModelSelectionConfig, "instance", return_value=config):
            yield

    @pytest.mark.usefixtures("cloud_gateway", "feature_allowlist_mode")
    @pytest.mark.asyncio
    class TestSelfHostedSetAside:
        @pytest.mark.parametrize("issuer", [GITLAB, SELF_HOSTED_CUSTOMERS_DOT])
        async def test_a_token_no_client_holds_gets_the_note(self, issuer):
            _instance_token(issuer, realm="self-managed")

            seen = await _run(SELF_HOSTED_DEFAULT, SELF_HOSTED_SET_ASIDE)

            assert seen["ran"] == "claude_sonnet_5_5_vertex"
            _assert_names(seen["note"], "Claude Sonnet 5.5", "Self-hosted")

        @pytest.mark.parametrize(
            "issuer", ["gitlab-duo-workflow-service", "gitlab-ai-gateway"]
        )
        async def test_a_dws_issued_token_gets_no_note(self, issuer):
            _instance_token(issuer, realm="self-managed")

            seen = await _run(SELF_HOSTED_DEFAULT, SELF_HOSTED_SET_ASIDE)

            assert seen["ran"] == "claude_sonnet_5_5_vertex"
            assert seen["note"] is None

        async def test_the_value_changes_nothing_that_runs(self):
            with_value = await _run(SELF_HOSTED_DEFAULT, SELF_HOSTED_SET_ASIDE)
            model_boundary_note_ctx.set(None)
            without = await _run(SELF_HOSTED_DEFAULT)

            assert with_value["ran"] == without["ran"] == "claude_sonnet_5_5_vertex"
            assert with_value["refusal"] is None and without["refusal"] is None
            assert without["note"] is None


async def _bound_tags_run(tags, identifier="claude_sonnet_5_5"):
    seen = {}

    async def continuation(_):
        try:
            bound_tag_models(tags, current_user.get())
        except ModelBoundaryRefusal as refusal:
            seen["refusal"] = refusal
        seen["by_tag"] = current_model_metadata_with_size_context.get()
        return "continued"

    await ModelMetadataInterceptor().intercept_service(
        continuation,
        _mmi_boundary_details(
            {
                "provider": "gitlab",
                "identifier": identifier,
                "feature_setting": MMI_BOUNDARY_CHAT,
            }
        ),
    )
    return seen


def _assert_names(text, *names):
    for name in names:
        assert name in text, (name, text)


class TestBoundTagModels(_BoundaryContext):
    """The tag models a flow can use, checked once the flow is known; any other tag where a step asks for it."""

    @pytest.mark.usefixtures("cloud_gateway", "feature_allowlist_mode")
    @pytest.mark.asyncio
    class TestTagsTheFlowUses:
        async def test_a_tag_model_on_a_blocked_provider_runs_on_another_provider(
            self,
        ):
            _mmi_boundary_boundary(
                _mmi_boundary_claim(
                    {
                        **MMI_BOUNDARY_ACME,
                        "providers": ["Gemini Enterprise Agent Platform"],
                    }
                )
            )

            seen = await _bound_tags_run(frozenset({"small"}))

            assert "refusal" not in seen
            small = _mmi_boundary_identifier(seen["by_tag"].by_tag["small"])
            assert small != MMI_BOUNDARY_SMALL_TAG_MODEL
            assert small.startswith("claude_haiku_4_5_20251001")

        async def test_a_flow_that_asks_for_no_tag_runs_with_its_tag_model_blocked(
            self,
        ):
            _mmi_boundary_boundary(
                _mmi_boundary_claim(
                    {**MMI_BOUNDARY_ACME, "models": ["claude_haiku_4_5"]}
                )
            )

            seen = await _bound_tags_run(frozenset())

            assert "refusal" not in seen
            assert (
                _mmi_boundary_identifier(seen["by_tag"].by_tag["small"])
                == MMI_BOUNDARY_SMALL_TAG_MODEL
            )

        async def test_a_flow_that_asks_for_the_blocked_tag_is_refused_before_it_runs(
            self,
        ):
            _mmi_boundary_boundary(
                _mmi_boundary_claim(
                    {**MMI_BOUNDARY_ACME, "models": ["claude_haiku_4_5"]}
                )
            )

            seen = await _bound_tags_run(frozenset({"small"}))

            refusal = seen["refusal"]
            assert (refusal.rule, refusal.set_by, refusal.policy_version) == (
                "boundary.model",
                "acme",
                7,
            )
            assert refusal.requested_model == MMI_BOUNDARY_SMALL_TAG_MODEL
            _assert_names(refusal.message, "acme", "Claude Haiku 4.5", "Agentic Chat")

        async def test_a_tag_the_flow_did_not_declare_is_refused_where_a_step_asks_for_it(
            self,
        ):
            _mmi_boundary_boundary(
                _mmi_boundary_claim(
                    {**MMI_BOUNDARY_ACME, "models": ["claude_haiku_4_5"]}
                )
            )

            seen = await _bound_tags_run(frozenset({"large"}))

            assert "refusal" not in seen
            assert (
                _mmi_boundary_identifier(seen["by_tag"].get("large"))
                == "claude_sonnet_5_5_vertex"
            )
            with pytest.raises(ModelBoundaryRefusal) as refused:
                seen["by_tag"].get("small")
            # A pinned model leaves the request's tag models without a feature to name.
            assert (refused.value.rule, refused.value.set_by) == (
                "boundary.model",
                "acme",
            )
            _assert_names(refused.value.message, "acme", "Claude Haiku 4.5")
            assert refused.value.requested_model == MMI_BOUNDARY_SMALL_TAG_MODEL

        async def test_no_boundary_changes_no_tag_model(self):
            seen = await _bound_tags_run(frozenset({"small", "large"}))

            assert "refusal" not in seen
            assert {
                tag: _mmi_boundary_identifier(metadata)
                for tag, metadata in seen["by_tag"].by_tag.items()
            } == {
                "small": MMI_BOUNDARY_SMALL_TAG_MODEL,
                "large": "claude_sonnet_5_5_vertex",
                "tool_approval_review": "claude_haiku_5_5_vertex",
            }
            assert (
                _mmi_boundary_identifier(seen["by_tag"].get("small"))
                == MMI_BOUNDARY_SMALL_TAG_MODEL
            )

        async def test_the_reviewer_tag_moves_off_a_blocked_provider(self):
            _mmi_boundary_boundary(
                _mmi_boundary_claim(
                    {
                        **MMI_BOUNDARY_ACME,
                        "providers": ["Gemini Enterprise Agent Platform"],
                    }
                )
            )

            seen = await _bound_tags_run(frozenset({"tool_approval_review", "small"}))

            assert "refusal" not in seen
            reviewer = _mmi_boundary_identifier(
                seen["by_tag"].get(["tool_approval_review", "small"])
            )
            assert reviewer != "claude_haiku_5_5_vertex"
            assert reviewer.startswith("claude_haiku_5_5")

        async def test_a_blocked_reviewer_model_refuses_the_run(self):
            # The reviewer's own model is checked, never swapped for the small tag's.
            _mmi_boundary_boundary(
                _mmi_boundary_claim(
                    {**MMI_BOUNDARY_ACME, "models": ["claude_haiku_5_5"]}
                )
            )

            seen = await _bound_tags_run(frozenset({"tool_approval_review", "small"}))

            refusal = seen["refusal"]
            assert (refusal.rule, refusal.set_by) == ("boundary.model", "acme")
            assert refusal.requested_model == "claude_haiku_5_5_vertex"
            _assert_names(refusal.message, "acme", "Claude Haiku 5.5")

        async def test_a_request_without_model_metadata_has_no_tag_to_check(self):
            _mmi_boundary_boundary(
                _mmi_boundary_claim(
                    {**MMI_BOUNDARY_ACME, "models": ["claude_haiku_4_5"]}
                )
            )

            bound_tag_models(frozenset({"small"}), current_user.get())

            assert current_model_metadata_with_size_context.get() is None


TAG_LOG_EVENT = "Model boundary re-routed a tag model"


def _tag_log_boundary(level):
    model_boundary_ctx.set(
        parse_model_boundary(
            {
                "v": 1,
                "gitlab_hosted_models_allowed": True,
                "self_hosted_models_allowed": True,
                "levels": [level],
            }
        )
    )


async def _tag_log_run(identifier, tags=frozenset({"small", "large"})):
    with capture_logs() as logs:
        seen = await _run(
            {
                "provider": "gitlab",
                "identifier": identifier,
                "feature_setting": AGENTIC_CHAT,
            },
            tags=tags,
        )
    return seen, [entry for entry in logs if entry["event"] == TAG_LOG_EVENT]


class TestModelMetadataInterceptorTagRerouteLog(_RunContext):
    """The log line for a tag model the boundary moves to another provider, which the note does not show.

    The note and the response name the default model only, so this line is the record of a tag model's re-route. It
    holds the server's own names and nothing from the request.
    """

    @pytest.fixture(autouse=True)
    def use_catalog(self):
        with patch.object(
            ModelSelectionConfig,
            "instance",
            return_value=ModelSelectionConfig(default_models_override={}),
        ):
            yield

    @pytest.mark.usefixtures("cloud_gateway", "feature_allowlist_mode")
    @pytest.mark.asyncio
    class TestTagModelRerouteLog:
        async def test_logs_each_tag_model_moved_to_another_provider_once_with_five_fields(
            self,
        ):
            # Agentic Chat's small and large tag models are both on Vertex; the pick runs as named.
            _tag_log_boundary(
                {
                    "set_by": "acme/platform",
                    "policy_version": 4,
                    "providers": ["Gemini Enterprise Agent Platform"],
                }
            )

            seen, lines = await _tag_log_run("claude_haiku_5_5")

            assert {
                tag: metadata.llm_definition.gitlab_identifier
                for tag, metadata in seen["by_tag"].by_tag.items()
            } == {
                "small": "claude_haiku_4_5_20251001",
                "large": "claude_sonnet_5_5",
                # Not a tag of this run, so the boundary leaves it where it is.
                "tool_approval_review": "claude_haiku_5_5_vertex",
            }
            assert lines == [
                {
                    "event": TAG_LOG_EVENT,
                    "log_level": "info",
                    "requested_model": "claude_haiku_4_5_20251001_vertex",
                    "served_model": "claude_haiku_4_5_20251001",
                    "provider": "Anthropic",
                    "set_by": "acme/platform",
                    "policy_version": 4,
                },
                {
                    "event": TAG_LOG_EVENT,
                    "log_level": "info",
                    "requested_model": "claude_sonnet_5_5_vertex",
                    "served_model": "claude_sonnet_5_5",
                    "provider": "Anthropic",
                    "set_by": "acme/platform",
                    "policy_version": 4,
                },
            ]

        async def test_moves_only_the_tags_the_flow_uses(self):
            _tag_log_boundary(
                {
                    "set_by": "acme/platform",
                    "policy_version": 4,
                    "providers": ["Gemini Enterprise Agent Platform"],
                }
            )

            seen, lines = await _tag_log_run("claude_haiku_5_5", frozenset({"large"}))

            assert {
                tag: metadata.llm_definition.gitlab_identifier
                for tag, metadata in seen["by_tag"].by_tag.items()
            } == {
                "small": "claude_haiku_4_5_20251001_vertex",
                "large": "claude_sonnet_5_5",
                "tool_approval_review": "claude_haiku_5_5_vertex",
            }
            assert [line["served_model"] for line in lines] == ["claude_sonnet_5_5"]

        async def test_logs_nothing_when_nothing_is_moved(self):
            _tag_log_boundary(
                {"set_by": "acme", "policy_version": 1, "providers": ["Fireworks"]}
            )

            _, lines = await _tag_log_run("claude_haiku_5_5")

            assert not lines

        async def test_logs_nothing_for_the_default_model_whose_reroute_the_note_reports(
            self,
        ):
            _tag_log_boundary(
                {"set_by": "acme", "policy_version": 1, "providers": ["Bedrock"]}
            )

            seen, lines = await _tag_log_run("claude_haiku_4_5_20251001_bedrock")

            assert not lines
            assert (
                seen["reroute"].requested_model == "claude_haiku_4_5_20251001_bedrock"
            )

        async def test_logs_nothing_without_a_boundary(self):
            _, lines = await _tag_log_run("claude_haiku_5_5")

            assert not lines
