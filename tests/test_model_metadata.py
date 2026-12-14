# pylint: disable=too-many-lines
from types import SimpleNamespace
from unittest import mock
from unittest.mock import Mock, patch

import pytest
from gitlab_cloud_connector import GitLabUnitPrimitive
from pydantic import HttpUrl
from structlog.testing import capture_logs

from ai_gateway.model_metadata import (
    AmazonQModelMetadata,
    FireworksModelMetadata,
    IamRoleNotAllowedError,
    ModelMetadata,
    ModelMetadataByTag,
    build_default_code_completions_metadata,
    build_default_feature_setting_metadata,
    build_fallback_code_completions_metadata,
    completion_context_max_percent_for_model_metadata,
    create_model_metadata,
    create_model_metadata_by_tag,
    drop_default_model_ref,
    resolve_provider_aware_metadata,
)
from ai_gateway.model_selection import (
    ModelBoundaryRefusal,
    ModelSelectionConfig,
    UnitPrimitiveConfig,
)
from ai_gateway.model_selection.model_selection_config import (
    ChatAmazonQDefinition,
    ChatAnthropicDefinition,
    ChatLiteLLMDefinition,
    ChatOpenAIDefinition,
    EmbeddingLiteLLMDefinition,
)
from ai_gateway.model_selection.types import DefaultModelEntry
from lib.aws_assume_role import AssumedRoleCredentials, AssumeRoleError
from lib.context.model import model_boundary_ctx
from lib.jwt.model_boundary import parse_model_boundary


@pytest.fixture(name="gitlab_model1")
def gitlab_model1_fixture():
    return ChatLiteLLMDefinition(
        gitlab_identifier="gitlab_model1",
        name="gitlab_model",
        max_context_tokens=200000,
        family=["mixtral"],
        params={
            "model": "model_family",
        },
        prompt_params={"timeout": 10},
    )


@pytest.fixture(name="gitlab_model2")
def gitlab_model2_fixture():
    return ChatAnthropicDefinition(
        gitlab_identifier="gitlab_model2",
        name="gitlab_model2",
        max_context_tokens=200000,
        params={
            "model": "model_family2",
        },
    )


@pytest.fixture(name="amazon_q_model")
def amazon_q_model_fixture():
    return ChatAmazonQDefinition(
        gitlab_identifier="amazon_q",
        name="amazon_q",
        max_context_tokens=200000,
        family=["amazon_q"],
        params={"model": "amazon_q"},
    )


@pytest.fixture(name="fireworks_model")
def fireworks_model_fixture():
    return ChatLiteLLMDefinition(
        gitlab_identifier="fireworks_ai",
        name="fireworks_ai",
        max_context_tokens=200000,
        family=["codestral"],
        params={
            "model": "test_model",
            "identifier": "accounts/fireworks/models/llama-v3p1-70b-instruct",
        },
    )


@pytest.fixture(name="gitlab_vertex_model")
def gitlab_vertex_model_fixture():
    return ChatLiteLLMDefinition(
        gitlab_identifier="claude_sonnet_4_6_vertex",
        name="Claude Sonnet 4.6 Vertex",
        max_context_tokens=1000000,
        family=["claude"],
        params={
            "model": "claude-sonnet-4-6",
            "custom_llm_provider": "vertex_ai",
        },
        prompt_params={"timeout": 10},
    )


@pytest.fixture(name="gitlab_bedrock_model")
def gitlab_bedrock_model_fixture():
    return ChatLiteLLMDefinition(
        gitlab_identifier="claude_sonnet_4_6_bedrock",
        name="Claude Sonnet 4.6 Bedrock",
        max_context_tokens=1000000,
        family=["claude"],
        params={
            "model": "claude-sonnet-4-6",
            "custom_llm_provider": "bedrock",
        },
        prompt_params={"timeout": 10},
    )


@pytest.fixture(name="gitlab_embedding_model")
def gitlab_embedding_model_fixture():
    return EmbeddingLiteLLMDefinition(
        gitlab_identifier="embedding_model",
        name="Self-Hosted Embedding Models",
        max_context_tokens=200000,
        family=["embedding"],
        params={
            "model": "embedding",
            "custom_llm_provider": "openai",
        },
    )


@pytest.fixture(name="claude_effort_model")
def claude_effort_model_fixture():
    return ChatAnthropicDefinition(
        gitlab_identifier="claude_sonnet_5_5",
        name="Claude Sonnet 5.5",
        max_context_tokens=1_000_000,
        params={"model": "claude-sonnet-5-5"},
        effort_levels=["low", "medium", "high", "xhigh", "max"],
    )


@pytest.fixture(name="mock_models")
def mock_models_fixture(
    gitlab_model1,
    gitlab_model2,
    amazon_q_model,
    fireworks_model,
    gitlab_vertex_model,
    gitlab_bedrock_model,
    gitlab_embedding_model,
    claude_effort_model,
):
    return {
        "gitlab_model1": gitlab_model1,
        "gitlab_model2": gitlab_model2,
        "amazon_q": amazon_q_model,
        "test_model": fireworks_model,
        "claude_sonnet_4_6_vertex": gitlab_vertex_model,
        "claude_sonnet_4_6_bedrock": gitlab_bedrock_model,
        "embedding_model": gitlab_embedding_model,
        "claude_sonnet_5_5": claude_effort_model,
    }


@pytest.fixture(autouse=True)
def get_llm_definitions(mock_models):
    mock_definitions = {
        "duo_chat": UnitPrimitiveConfig(
            feature_setting="duo_chat",
            unit_primitives=[GitLabUnitPrimitive.DUO_CHAT],
            default_models=["gitlab_model1"],
        ),
    }

    def _get_model(name):
        if name in mock_models:
            return mock_models[name]
        raise ValueError(f"Model {name} not found")

    with patch.multiple(
        ModelSelectionConfig,
        get_llm_definitions=mock.Mock(return_value=mock_models),
        get_unit_primitive_config_map=mock.Mock(return_value=mock_definitions),
        get_model=mock.Mock(side_effect=_get_model),
    ):
        yield


def test_create_amazon_q_model_metadata():
    # Arrange
    data = {
        "provider": "amazon_q",
        "name": "amazon_q",
        "role_arn": "arn:aws:iam::123456789012:role/example-role",
    }

    # Act
    result = create_model_metadata(data)

    # Assert
    assert isinstance(result, AmazonQModelMetadata)
    assert result.provider == "amazon_q"
    assert result.name == "amazon_q"
    assert result.role_arn == "arn:aws:iam::123456789012:role/example-role"


@pytest.mark.usefixtures("custom_models_gateway")
def test_create_regular_model_metadata():
    # Arrange
    data = {
        "name": "gitlab_model1",
        "provider": "openai",
        "endpoint": "https://api.openai.com/v1",
        "api_key": "test-key",
        "identifier": "openai/gpt-4",
    }

    # Act
    result = create_model_metadata(data)

    # Assert
    assert isinstance(result, ModelMetadata)
    assert result.name == "gitlab_model1"
    assert result.provider == "openai"
    assert str(result.endpoint) == "https://api.openai.com/v1"
    assert result.api_key == "test-key"
    assert result.identifier == "openai/gpt-4"


@pytest.mark.parametrize(
    ("provider", "expected"),
    [
        ("openai", True),
        ("litellm", True),
        ("gitlab", False),
        ("mistral", False),
        ("fireworks_ai", False),
        ("vertex-ai", False),
        ("anthropic", False),
    ],
)
def test_is_custom_model(provider, expected):
    metadata = create_model_metadata({"name": "gitlab_model1", "provider": provider})

    assert metadata.is_custom_model is expected


class TestCreateModelMetadata:
    def test_create_gitlab_model_metadata_with_identifier(self, gitlab_model1):
        data = {
            "provider": "gitlab",
            "identifier": "gitlab_model1",
        }

        result = create_model_metadata(data)

        assert result.llm_definition == gitlab_model1

    def test_create_gitlab_model_metadata_with_feature_setting(self, gitlab_model1):
        data = {
            "provider": "gitlab",
            "feature_setting": "duo_chat",
        }

        result = create_model_metadata(data)

        assert result.llm_definition == gitlab_model1

    def test_create_gitlab_model_metadata_with_the_load_balanced_default(
        self, gitlab_model1
    ):
        data = {
            "provider": "gitlab",
            "identifier": "__default__duo_chat",
            "feature_setting": "duo_chat",
        }

        result = create_model_metadata(data)

        assert result.llm_definition == gitlab_model1

    def test_create_gitlab_model_metadata_with_identifier_and_feature_setting(
        self, gitlab_model2
    ):
        data = {
            "provider": "gitlab",
            "identifier": "gitlab_model2",
            "feature_setting": "duo_chat",
        }

        result = create_model_metadata(data)

        assert result.llm_definition == gitlab_model2

    def test_required_parameters(self):
        data = {
            "provider": "gitlab",
        }

        with pytest.raises(
            ValueError,
            match=r"Argument error: either identifier or feature_setting must be present.",
        ):
            create_model_metadata(data)

    def test_create_gitlab_model_metadata_non_existing(self):
        data = {
            "provider": "gitlab",
            "identifier": "non_existing_gitlab_model",
        }

        with pytest.raises(ValueError):
            create_model_metadata(data)


@pytest.mark.parametrize(
    ("data", "expected"),
    [
        pytest.param(
            {
                "provider": "gitlab",
                "identifier": "__default__duo_chat",
                "feature_setting": "duo_chat",
            },
            {"provider": "gitlab", "feature_setting": "duo_chat"},
            id="load-balanced-default",
        ),
        pytest.param(
            {
                "provider": "gitlab",
                "identifier": "gitlab_model1",
                "feature_setting": "duo_chat",
            },
            {
                "provider": "gitlab",
                "identifier": "gitlab_model1",
                "feature_setting": "duo_chat",
            },
            id="model",
        ),
        pytest.param(
            {
                "provider": "openai",
                "name": "gitlab_model1",
                "identifier": "__default__duo_chat",
            },
            {
                "provider": "openai",
                "name": "gitlab_model1",
                "identifier": "__default__duo_chat",
            },
            id="self-hosted-model",
        ),
        pytest.param(None, None, id="no-metadata"),
    ],
)
def test_drop_default_model_ref(data, expected):
    drop_default_model_ref(data)

    assert data == expected


def test_create_model_metadata_invalid_data():
    # Arrange
    invalid_data = {
        "provider": "amazon_q",
        "name": "amazon_q",
        # missing required role_arn
    }

    with pytest.raises(ValueError):
        create_model_metadata(invalid_data)


@pytest.mark.usefixtures("custom_models_gateway")
class TestModelMetadataToParams:
    def test_without_identifier(self):
        model_metadata = create_model_metadata(
            {
                "name": "gitlab_model1",
                "provider": "provider",
                "endpoint": HttpUrl("https://api.example.com"),
                "api_key": "abcde",
                "identifier": None,
            }
        )

        assert model_metadata.to_params() == {
            "api_base": "https://api.example.com",
            "api_key": "abcde",
            "timeout": 10,
        }

    def test_with_identifier_no_provider(self):
        model_metadata = create_model_metadata(
            {
                "name": "gitlab_model1",
                "provider": "provider",
                "endpoint": HttpUrl("https://api.example.com"),
                "api_key": "abcde",
                "identifier": "model_identifier",
            }
        )

        assert model_metadata.to_params() == {
            "api_base": "https://api.example.com",
            "api_key": "abcde",
            "model": "model_identifier",
            "custom_llm_provider": "custom_openai",
            "timeout": 10,
        }

    def test_with_identifier_with_provider(self):
        model_metadata = create_model_metadata(
            {
                "name": "gitlab_model1",
                "provider": "provider",
                "endpoint": HttpUrl("https://api.example.com"),
                "api_key": "abcde",
                "identifier": "custom_provider/model/identifier",
            }
        )

        assert model_metadata.to_params() == {
            "api_base": "https://api.example.com",
            "api_key": "abcde",
            "model": "model/identifier",
            "custom_llm_provider": "custom_provider",
            "timeout": 10,
        }

    def test_with_identifier_with_bedrock_provider(self):
        model_metadata = create_model_metadata(
            {
                "name": "gitlab_model1",
                "provider": "provider",
                "endpoint": HttpUrl("https://api.example.com"),
                "api_key": "abcde",
                "identifier": "bedrock/model/identifier",
            }
        )

        assert model_metadata.to_params() == {
            "model": "model/identifier",
            "api_key": "abcde",
            "custom_llm_provider": "bedrock",
            "timeout": 10,
        }

    def test_with_identifier_with_bedrock_mantle_provider(self):
        model_metadata = create_model_metadata(
            {
                "name": "gitlab_model1",
                "provider": "provider",
                "endpoint": HttpUrl("https://api.example.com"),
                "api_key": "abcde",
                "identifier": "bedrock_mantle/openai.gpt-5.5",
            }
        )

        assert model_metadata.to_params() == {
            "api_base": "https://api.example.com",
            "model": "openai.gpt-5.5",
            "api_key": "abcde",
            "custom_llm_provider": "bedrock_mantle",
            "timeout": 10,
        }

    def test_with_identifier_with_bedrock_mantle_provider_without_api_key(self):
        model_metadata = create_model_metadata(
            {
                "name": "gitlab_model1",
                "provider": "provider",
                "endpoint": HttpUrl("https://api.example.com"),
                "identifier": "bedrock_mantle/openai.gpt-5.5",
            }
        )

        assert model_metadata.to_params() == {
            "api_base": "https://api.example.com",
            "model": "openai.gpt-5.5",
            "custom_llm_provider": "bedrock_mantle",
            "timeout": 10,
        }

    def test_with_identifier_with_vertex_ai_provider(self):
        model_metadata = create_model_metadata(
            {
                "name": "gitlab_model1",
                "provider": "provider",
                "endpoint": HttpUrl("https://api.example.com"),
                "api_key": "abcde",
                "identifier": "vertex_ai/model/identifier",
            }
        )

        assert model_metadata.to_params() == {
            "model": "model/identifier",
            "api_key": "abcde",
            "custom_llm_provider": "vertex_ai",
            "timeout": 10,
        }

    @pytest.mark.parametrize(
        "name", ["claude_sonnet_4_6_vertex", "claude_sonnet_4_6_bedrock"]
    )
    def test_managed_provider_drops_client_endpoint_without_identifier(self, name):
        model_metadata = create_model_metadata(
            {
                "provider": "gitlab",
                "name": name,
                "endpoint": HttpUrl("https://client-endpoint.example.com/vertex"),
            }
        )

        assert "api_base" not in model_metadata.to_params()

    @pytest.mark.parametrize(
        "name", ["claude_sonnet_4_6_vertex", "claude_sonnet_4_6_bedrock"]
    )
    def test_managed_provider_drops_client_endpoint_with_identifier(self, name):
        model_metadata = create_model_metadata(
            {
                "provider": "gitlab",
                "name": name,
                "endpoint": HttpUrl("https://client-endpoint.example.com/vertex"),
                "identifier": name,
            }
        )

        assert "api_base" not in model_metadata.to_params()

    def test_self_hosted_openai_payload_preserves_endpoint(self):
        model_metadata = create_model_metadata(
            {
                "provider": "openai",
                "name": "gitlab_model1",
                "endpoint": HttpUrl("https://self-hosted.internal/v1"),
                "api_key": "admin-token",
                "identifier": "mixtral-8x7b",
            }
        )

        assert model_metadata.to_params() == {
            "api_base": "https://self-hosted.internal/v1",
            "api_key": "admin-token",
            "model": "mixtral-8x7b",
            "custom_llm_provider": "custom_openai",
            "timeout": 10,
        }

    def test_dummy_key_set_for_custom_openai(self):
        model_metadata = create_model_metadata(
            {
                "provider": "litellm",
                "name": "gitlab_model1",
                "endpoint": HttpUrl("https://self-hosted.internal/v1"),
                "identifier": "mixtral-8x7b",
            }
        )

        assert model_metadata.to_params() == {
            "api_base": "https://self-hosted.internal/v1",
            "api_key": "dummy_key",
            "model": "mixtral-8x7b",
            "custom_llm_provider": "custom_openai",
            "timeout": 10,
        }

    def test_embedding_with_identifier_no_provider(self):
        """The provider is left unset so the definition's own `custom_llm_provider` applies."""
        model_metadata = create_model_metadata(
            {
                "provider": "litellm",
                "name": "embedding_model",
                "endpoint": HttpUrl("https://proxy.internal/v1"),
                "identifier": "text-embedding-005",
            }
        )

        assert model_metadata.to_params() == {
            "api_base": "https://proxy.internal/v1",
            "model": "text-embedding-005",
        }

    def test_embedding_with_identifier_no_provider_preserves_api_key(self):
        model_metadata = create_model_metadata(
            {
                "provider": "litellm",
                "name": "embedding_model",
                "endpoint": HttpUrl("https://proxy.internal/v1"),
                "api_key": "admin-token",
                "identifier": "text-embedding-005",
            }
        )

        assert model_metadata.to_params() == {
            "api_base": "https://proxy.internal/v1",
            "api_key": "admin-token",
            "model": "text-embedding-005",
        }

    def test_embedding_with_identifier_with_provider(self):
        model_metadata = create_model_metadata(
            {
                "provider": "litellm",
                "name": "embedding_model",
                "endpoint": HttpUrl("https://proxy.internal/v1"),
                "identifier": "openai/text-embedding-3-small",
            }
        )

        assert model_metadata.to_params() == {
            "api_base": "https://proxy.internal/v1",
            "model": "text-embedding-3-small",
            "custom_llm_provider": "openai",
        }

    def test_embedding_with_openai_like_provider_remapped_to_openai(self):
        model_metadata = create_model_metadata(
            {
                "provider": "litellm",
                "name": "embedding_model",
                "endpoint": HttpUrl("https://proxy.internal/v1"),
                "identifier": "openai_like/text-embedding-3-small",
            }
        )

        assert model_metadata.to_params() == {
            "api_base": "https://proxy.internal/v1",
            "model": "text-embedding-3-small",
            "custom_llm_provider": "openai",
        }

    def test_with_openai_like_provider_remapped_to_openai(self):
        model_metadata = create_model_metadata(
            {
                "provider": "litellm",
                "name": "gitlab_model1",
                "endpoint": HttpUrl("https://proxy.internal/v1"),
                "identifier": "openai_like/some-model",
            }
        )

        params = model_metadata.to_params()
        assert params["custom_llm_provider"] == "openai"
        assert params["model"] == "some-model"
        assert params["api_base"] == "https://proxy.internal/v1"

    def test_openai_like_remap_logged_once(self):
        with capture_logs() as cap_logs:
            model_metadata = create_model_metadata(
                {
                    "provider": "litellm",
                    "name": "embedding_model",
                    "endpoint": HttpUrl("https://proxy.internal/v1"),
                    "identifier": "openai_like/text-embedding-3-small",
                }
            )
            model_metadata.to_params()
            model_metadata.to_params()
            _ = model_metadata.resolved_identifier

        remap_logs = [
            log
            for log in cap_logs
            if log["event"] == "Remapping the 'openai_like' provider to 'openai'"
        ]
        assert len(remap_logs) == 1
        assert remap_logs[0]["log_level"] == "warning"


@pytest.mark.usefixtures("custom_models_gateway")
class TestModelMetadataResolvedIdentifier:
    @pytest.mark.parametrize(
        ("identifier", "expected_identifier"),
        [
            ("openai/text-embedding-3-small", "openai/text-embedding-3-small"),
            ("openai_like/text-embedding-3-small", "openai/text-embedding-3-small"),
            ("text-embedding-005", "text-embedding-005"),
        ],
        ids=["with-provider", "openai_like-reported-as-openai", "without-provider"],
    )
    def test_custom_model(self, identifier, expected_identifier):
        model_metadata = create_model_metadata(
            {
                "provider": "litellm",
                "name": "embedding_model",
                "endpoint": HttpUrl("https://proxy.internal/v1"),
                "identifier": identifier,
            }
        )

        assert model_metadata.resolved_identifier == expected_identifier

    def test_gitlab_model(self):
        model_metadata = create_model_metadata(
            {"provider": "gitlab", "identifier": "embedding_model"}
        )

        assert model_metadata.resolved_identifier == "embedding_model"

    def test_non_litellm_model(self):
        model_metadata = create_model_metadata(
            {
                "provider": "amazon_q",
                "name": "amazon_q",
                "role_arn": "arn:aws:iam::123456789012:role/example-role",
            }
        )

        assert model_metadata.resolved_identifier == "amazon_q"


ROLE_ARN = "arn:aws:iam::123456789012:role/runtime-role"
INSTANCE_UID = "3f2b8c1e-5d4a-4e6f-9a7b-1c2d3e4f5a6b"


class TestBedrockIamRole:
    @pytest.fixture(name="gateway_service_name", autouse=True)
    def gateway_service_name_fixture(self, monkeypatch):
        # The Cloud Connector service name is process-global; other tests (for example the
        # Duo Workflow Service `run()` tests) can leave it set to another service's name.
        monkeypatch.setenv("CLOUD_CONNECTOR_SERVICE_NAME", "gitlab-ai-gateway")

    @pytest.fixture(name="custom_models_enabled", autouse=True)
    def custom_models_enabled_fixture(self):
        with patch("ai_gateway.model_metadata.get_config") as get_config:
            get_config.return_value.custom_models.enabled = True
            yield get_config

    @pytest.fixture(name="assume")
    def assume_fixture(self):
        with patch(
            "ai_gateway.model_metadata.get_assumed_role_credentials",
            side_effect=lambda role, external_id=None: AssumedRoleCredentials(
                f"key-{role}", "secret", "token"
            ),
        ) as assume:
            yield assume

    @staticmethod
    def _user(
        instance_uid=INSTANCE_UID,
        subject="hashed-user-id",
        issuer="gitlab-ai-gateway",
        realm="self-managed",
    ):
        return Mock(
            claims=Mock(
                subject=subject,
                issuer=issuer,
                gitlab_realm=realm,
                gitlab_instance_uid=instance_uid,
                gitlab_instance_id="reported-by-the-instance",
            )
        )

    @classmethod
    def _bedrock_metadata(cls, user=None, **extra):
        metadata = create_model_metadata(
            {
                "provider": "gitlab",
                "name": "claude_sonnet_4_6_bedrock",
                **extra,
            }
        )
        metadata.add_user(user or cls._user())
        return metadata

    def test_runtime_role_is_used(self, assume):
        params = self._bedrock_metadata(iam_role=ROLE_ARN).to_params()

        assume.assert_called_once_with(ROLE_ARN, external_id=INSTANCE_UID)
        assert params["aws_access_key_id"] == f"key-{ROLE_ARN}"
        assert params["aws_session_token"] == "token"

    def test_assume_role_failure_propagates(self, assume):
        assume.side_effect = AssumeRoleError(
            "denied", role_arn=ROLE_ARN, error_code="AccessDenied"
        )

        with pytest.raises(AssumeRoleError, match="denied"):
            self._bedrock_metadata(iam_role=ROLE_ARN).to_params()

    def test_runtime_role_with_identifier_provider(self, assume):
        metadata = create_model_metadata(
            {
                "provider": "provider",
                "name": "gitlab_model1",
                "identifier": "bedrock/model/identifier",
                "iam_role": ROLE_ARN,
            }
        )
        metadata.add_user(self._user())

        params = metadata.to_params()

        assert params["custom_llm_provider"] == "bedrock"
        assert params["aws_access_key_id"] == f"key-{ROLE_ARN}"

    def test_no_role_leaves_params_unchanged(self, assume):
        params = self._bedrock_metadata().to_params()

        assume.assert_not_called()
        assert not any(key.startswith("aws_") for key in params)

    def test_external_id_is_the_verified_instance_id(self, assume):
        self._bedrock_metadata(iam_role=ROLE_ARN).to_params()

        assume.assert_called_once_with(ROLE_ARN, external_id=INSTANCE_UID)

    def test_request_supplied_external_id_is_ignored(self, assume):
        self._bedrock_metadata(
            iam_role=ROLE_ARN, iam_role_external_id="another-customers-id"
        ).to_params()

        assume.assert_called_once_with(ROLE_ARN, external_id=INSTANCE_UID)

    def test_external_id_is_the_instance_subject_of_an_instance_signed_token(
        self, assume
    ):
        user = self._user(
            instance_uid="", subject=INSTANCE_UID, issuer="https://gitlab.example.com"
        )

        self._bedrock_metadata(user=user, iam_role=ROLE_ARN).to_params()

        assume.assert_called_once_with(ROLE_ARN, external_id=INSTANCE_UID)

    def test_user_subject_of_a_gateway_issued_token_is_never_the_external_id(
        self, assume
    ):
        user = self._user(instance_uid="", subject="hashed-user-id")

        with pytest.raises(AssumeRoleError):
            self._bedrock_metadata(user=user, iam_role=ROLE_ARN).to_params()

        assume.assert_not_called()

    def test_subject_of_a_customers_dot_token_is_never_the_external_id(self, assume):
        user = self._user(
            instance_uid="",
            subject=INSTANCE_UID,
            issuer="https://customers.gitlab.com",
        )

        with pytest.raises(AssumeRoleError) as exc_info:
            self._bedrock_metadata(user=user, iam_role=ROLE_ARN).to_params()

        assert exc_info.value.error_code == "MissingInstanceId"
        assume.assert_not_called()

    @pytest.mark.parametrize("instance_uid", ["has a space", "non-ascii-\u00e9", "x"])
    def test_malformed_instance_id_is_an_assume_role_error(self, assume, instance_uid):
        user = self._user(instance_uid=instance_uid)

        with pytest.raises(AssumeRoleError) as exc_info:
            self._bedrock_metadata(user=user, iam_role=ROLE_ARN).to_params()

        assert exc_info.value.error_code == "InvalidInstanceId"
        assume.assert_not_called()

    def test_saas_realm_is_rejected(self, assume):
        user = self._user(realm="saas")

        with pytest.raises(AssumeRoleError) as exc_info:
            self._bedrock_metadata(user=user, iam_role=ROLE_ARN).to_params()

        assert exc_info.value.error_code == "UnsupportedRealm"
        assume.assert_not_called()

    def test_saas_realm_does_not_affect_a_model_without_a_role(self, assume):
        self._bedrock_metadata(user=self._user(realm="saas")).to_params()

        assume.assert_not_called()

    def test_instance_reported_id_claim_is_not_trusted(self, assume):
        user = self._user(instance_uid="")  # gitlab_instance_id is set but spoofable

        with pytest.raises(AssumeRoleError):
            self._bedrock_metadata(user=user, iam_role=ROLE_ARN).to_params()

        assume.assert_not_called()

    @pytest.mark.parametrize("instance_uid", [None, ""])
    def test_runtime_role_without_instance_id_fails_closed(self, assume, instance_uid):
        metadata = self._bedrock_metadata(
            user=self._user(instance_uid=instance_uid), iam_role=ROLE_ARN
        )

        with pytest.raises(AssumeRoleError):
            metadata.to_params()

        assume.assert_not_called()

    def test_runtime_role_without_user_fails_closed(self, assume):
        metadata = create_model_metadata(
            {
                "provider": "gitlab",
                "name": "claude_sonnet_4_6_bedrock",
                "iam_role": ROLE_ARN,
            }
        )

        with pytest.raises(AssumeRoleError):
            metadata.to_params()

        assume.assert_not_called()

    def test_iam_role_rejected_when_custom_models_disabled(self, custom_models_enabled):
        custom_models_enabled.return_value.custom_models.enabled = False

        with pytest.raises(IamRoleNotAllowedError, match="custom models are enabled"):
            self._bedrock_metadata(iam_role=ROLE_ARN)

    def test_iam_role_with_api_key_rejected(self):
        with pytest.raises(ValueError, match="iam_role and api_key cannot both be set"):
            self._bedrock_metadata(api_key="bearer", iam_role=ROLE_ARN)

    @pytest.mark.parametrize(
        "identifier", ["vertex_ai/model", "custom_model", "openai/gpt-5"]
    )
    def test_iam_role_rejected_for_non_bedrock_provider(self, identifier):
        with pytest.raises(ValueError, match="only supported for Bedrock models"):
            create_model_metadata(
                {
                    "provider": "provider",
                    "name": "gitlab_model1",
                    "identifier": identifier,
                    "iam_role": ROLE_ARN,
                }
            )

    def test_iam_role_rejected_for_non_bedrock_gitlab_model(self):
        with pytest.raises(ValueError, match="only supported for Bedrock models"):
            create_model_metadata(
                {
                    "provider": "gitlab",
                    "name": "claude_sonnet_4_6_vertex",
                    "iam_role": ROLE_ARN,
                }
            )

    @pytest.mark.parametrize(
        "iam_role",
        [
            "not-an-arn",
            "arn:aws:iam::123456789012:user/bob",
            "arn:aws:iam::12345:role/short",
        ],
    )
    def test_invalid_arn_rejected(self, iam_role):
        with pytest.raises(ValueError, match="Invalid IAM role ARN"):
            self._bedrock_metadata(iam_role=iam_role)

    def test_empty_role_treated_as_absent(self, assume):
        assert self._bedrock_metadata(iam_role="").iam_role is None


@pytest.mark.parametrize(
    "data",
    [
        pytest.param(None, id="none"),
        pytest.param(5, id="number"),
        pytest.param(True, id="boolean"),
        pytest.param("provider", id="string"),
        pytest.param(["provider"], id="list"),
    ],
)
def test_create_model_metadata_with_data_that_is_not_an_object(data):
    with pytest.raises(ValueError, match="provider must be present"):
        create_model_metadata(data)


def test_create_model_metadata_without_provider():
    with pytest.raises(ValueError, match="provider must be present"):
        create_model_metadata({"name": "test"})


class TestFireworksModelMetadata:
    """Test Fireworks model metadata creation and validation."""

    def test_create_fireworks_model_metadata_missing_identifier(self, mock_models):
        """Test that missing model identifier raises ValueError."""
        # Override the model to have no identifier
        model_no_id = ChatLiteLLMDefinition(
            gitlab_identifier="fireworks_ai",
            name="fireworks_ai",
            max_context_tokens=200000,
            family=["codestral"],
            params={},
        )
        mock_models["test_model"] = model_no_id

        data = {
            "provider": "fireworks_ai",
            "name": "test_model",
            "provider_keys": {"fireworks_provider_api_key": "test-key"},
        }

        with pytest.raises(
            ValueError,
            match=r"Fireworks model identifier is missing for model test_model\.",
        ):
            create_model_metadata(data)

    def test_create_fireworks_model_metadata_empty_string_identifier(self, mock_models):
        """Test that empty string model identifier raises ValueError."""
        model_empty_id = ChatLiteLLMDefinition(
            gitlab_identifier="fireworks_ai",
            name="fireworks_ai",
            max_context_tokens=200000,
            family=["codestral"],
            params={},
        )
        mock_models["test_model"] = model_empty_id

        data = {
            "provider": "fireworks_ai",
            "name": "test_model",
            "provider_keys": {"fireworks_provider_api_key": "test-key"},
        }

        with pytest.raises(
            ValueError,
            match=r"Fireworks model identifier is missing for model test_model\.",
        ):
            create_model_metadata(data)

    def test_create_fireworks_model_metadata_none_identifier(self, mock_models):
        """Test that None model identifier raises ValueError."""
        model_none_id = ChatLiteLLMDefinition(
            gitlab_identifier="fireworks_ai",
            name="fireworks_ai",
            max_context_tokens=200000,
            family=["codestral"],
            params={
                "model": "",
                "identifier": None,
            },
        )
        mock_models["test_model"] = model_none_id

        data = {
            "provider": "fireworks_ai",
            "name": "test_model",
            "provider_keys": {"fireworks_provider_api_key": "test-key"},
        }

        with pytest.raises(
            ValueError,
            match=r"Fireworks model identifier is missing for model test_model\.",
        ):
            create_model_metadata(data)

    def test_create_fireworks_model_metadata_valid_identifier(self):
        """Test that valid model identifier creates FireworksModelMetadata successfully."""
        data = {
            "provider": "fireworks_ai",
            "name": "test_model",
            "provider_keys": {"fireworks_provider_api_key": "test-key"},
            "fireworks_api_base_url": "https://api.fireworks.ai/inference/v1",
        }

        result = create_model_metadata(data)

        assert isinstance(result, FireworksModelMetadata)
        assert result.provider == "fireworks_ai"
        assert result.name == "test_model"
        assert (
            result.model_identifier
            == "accounts/fireworks/models/llama-v3p1-70b-instruct"
        )
        assert result.api_key == "test-key"
        assert str(result.endpoint) == "https://api.fireworks.ai/inference/v1"

    def test_create_fireworks_model_metadata_empty_identifier_with_mock_enabled(
        self, mock_models
    ):
        """Test that empty model identifier is allowed when mock_model_responses is True."""
        model_empty_id = ChatLiteLLMDefinition(
            gitlab_identifier="fireworks_ai",
            name="fireworks_ai",
            max_context_tokens=200000,
            family=["codestral"],
            params={
                "model": "test_model",
                "identifier": "",
            },
        )
        mock_models["test_model"] = model_empty_id

        data = {
            "provider": "fireworks_ai",
            "name": "test_model",
            "provider_keys": {"fireworks_provider_api_key": "test-key"},
            "fireworks_api_base_url": "https://api.fireworks.ai/inference/v1",
        }

        result = create_model_metadata(data, mock_model_responses=True)

        assert isinstance(result, FireworksModelMetadata)
        assert result.provider == "fireworks_ai"
        assert result.name == "test_model"
        assert result.model_identifier == "test_model"
        assert result.api_key == "test-key"
        assert str(result.endpoint) == "https://api.fireworks.ai/inference/v1"

    def test_fireworks_to_params_with_all_fields(self, fireworks_model):
        """Test that to_params includes all fields when provided."""
        metadata = FireworksModelMetadata(
            provider="fireworks_ai",
            name="test_model",
            endpoint="https://api.fireworks.ai/v1",
            api_key="test_key",
            model_identifier="test_identifier",
            using_cache="True",
            session_id="test_session_id",
            llm_definition=fireworks_model,
            family=["codestral"],
        )
        params = metadata.to_params()
        assert params["model"] == "test_identifier"
        assert params["api_key"] == "test_key"
        assert params["api_base"] == "https://api.fireworks.ai/v1"
        assert params["using_cache"] == "True"
        assert params["session_id"] == "test_session_id"

    def test_falls_back_to_params_model_when_identifier_missing(self, mock_models):
        """Router-less Fireworks models (GLM/Kimi/Minimax) omit `identifier`; `params.model` must be used."""
        mock_models["kimi_k2_6_fireworks"] = ChatLiteLLMDefinition(
            gitlab_identifier="kimi_k2_6_fireworks",
            name="Kimi K2.6 - Fireworks",
            max_context_tokens=256000,
            family=["kimi"],
            params={
                "model": "accounts/gitlab/deployments/z6hbhxrt",
                "custom_llm_provider": "fireworks_ai",
            },
        )

        result = create_model_metadata(
            {
                "provider": "fireworks_ai",
                "name": "kimi_k2_6_fireworks",
                "provider_keys": {"fireworks_provider_api_key": "fw"},
                "fireworks_api_base_url": "https://api.fireworks.ai/inference/v1",
            }
        )

        assert isinstance(result, FireworksModelMetadata)
        assert result.model_identifier == "accounts/gitlab/deployments/z6hbhxrt"


class TestFriendlyName:
    """Test friendly_name functionality in ModelMetadata."""

    def test_create_model_metadata_with_friendly_name_from_models_yml(self):
        """Test that create_model_metadata populates friendly_name from models.yml."""
        data = {
            "name": "gitlab_model1",
            "provider": "provider",
            "endpoint": "https://api.test.com/v1",
            "api_key": "test-key",
        }

        with patch.object(ModelSelectionConfig, "get_model") as mock_get_model:
            mock_definition = ChatLiteLLMDefinition(
                gitlab_identifier="gitlab_model1",
                name="GitLab Model One",  # This becomes friendly_name
                max_context_tokens=200000,
                family=["mixtral"],
                params={
                    "model": "model_family",
                },
            )
            mock_get_model.return_value = mock_definition

            result = create_model_metadata(data)

            assert isinstance(result, ModelMetadata)
            assert result.friendly_name == "GitLab Model One"

    def test_create_model_metadata_with_real_model_friendly_name(self):
        """Test friendly_name with real data using mock."""
        data = {
            "name": "claude_sonnet_4_5_20250929",
            "provider": "gitlab",
            "identifier": "anthropic/claude-sonnet-4-5-20250929",
        }

        # Mock the model selection config to simulate real models.yml lookup
        with patch.object(ModelSelectionConfig, "get_model") as mock_get_model:
            mock_definition = ChatAnthropicDefinition(
                gitlab_identifier="claude_sonnet_4_5_20250929",
                name="Claude Sonnet 4.5 - Anthropic",
                max_context_tokens=200000,
                family=["claude_4"],
                params={
                    "model": "claude-sonnet-4-5-20250929",
                },
            )
            mock_get_model.return_value = mock_definition

            result = create_model_metadata(data)

            assert isinstance(result, ModelMetadata)
            assert result.name == "claude_sonnet_4_5_20250929"
            assert result.friendly_name == "Claude Sonnet 4.5 - Anthropic"

    def test_create_model_metadata_with_self_hosted_model_friendly_name(self):
        """Test friendly_name with self-hosted model using mocked models.yml definitions."""
        data = {
            "name": "llama3",  # Maps to gitlab_identifier in models.yml
            "provider": "litellm",
            "endpoint": "http://custom-endpoint.com/v1",
            "api_key": "custom-key",
            "identifier": "custom_openai/Llama-3.1-70B-Instruct",
        }

        # Mock the model selection config to simulate llama3 lookup
        with patch.object(ModelSelectionConfig, "get_model") as mock_get_model:
            mock_definition = ChatLiteLLMDefinition(
                gitlab_identifier="llama3",
                name="Llama3",
                max_context_tokens=200000,
                family=["llama3"],
                params={
                    "model": "llama3",
                },
            )
            mock_get_model.return_value = mock_definition

            result = create_model_metadata(data)

            assert isinstance(result, ModelMetadata)
            assert result.name == "llama3"
            assert result.provider == "litellm"
            assert result.friendly_name == "Llama3"

    def test_create_model_metadata_with_gpt_model_friendly_name(self):
        """Test friendly_name with GPT model using mock."""
        data = {
            "name": "gpt_5",
            "provider": "gitlab",
            "identifier": "openai/gpt-5-2025-08-07",
        }

        # Mock the model selection config to simulate gpt_5 lookup
        with patch.object(ModelSelectionConfig, "get_model") as mock_get_model:
            mock_definition = ChatOpenAIDefinition(
                gitlab_identifier="gpt_5",
                name="OpenAI GPT-5",
                max_context_tokens=200000,
                family=["gpt_5"],
                params={
                    "model": "gpt-5-2025-08-07",
                },
            )
            mock_get_model.return_value = mock_definition

            result = create_model_metadata(data)

            assert isinstance(result, ModelMetadata)
            assert result.name == "gpt_5"
            assert result.friendly_name == "OpenAI GPT-5"

    def test_create_amazon_q_model_metadata_with_friendly_name(self):
        """Test that create_model_metadata populates friendly_name for AmazonQ."""
        data = {
            "provider": "amazon_q",
            "name": "amazon_q",  # AmazonQ requires this literal value
            "role_arn": "arn:aws:iam::123456789012:role/AmazonQRole",
        }

        with patch.object(ModelSelectionConfig, "get_model") as mock_get_model:
            mock_definition = ChatAmazonQDefinition(
                gitlab_identifier="amazon_q",
                name="Amazon Q",  # This becomes friendly_name
                max_context_tokens=200000,
                family=["amazon_q"],
                params={
                    "model": "amazon_q",
                },
            )
            mock_get_model.return_value = mock_definition

            result = create_model_metadata(data)

            assert isinstance(result, AmazonQModelMetadata)
            assert result.friendly_name == "Amazon Q"
            assert result.role_arn == "arn:aws:iam::123456789012:role/AmazonQRole"

    def test_model_metadata_friendly_name_optional(self, llm_definition):
        """Test that friendly_name can be None."""
        metadata = ModelMetadata(
            name="test_model",
            provider="test_provider",
            max_context_tokens=200000,
            friendly_name=None,
            llm_definition=llm_definition,
        )

        assert metadata.friendly_name is None

    def test_create_model_metadata_no_name_uses_identifier_for_friendly_name(self):
        """Test that when no name is provided, identifier lookup works for friendly_name."""
        data = {
            "provider": "provider",
            "identifier": "gitlab_model1",
        }

        with patch.object(ModelSelectionConfig, "get_model") as mock_get_model:
            mock_definition = ChatLiteLLMDefinition(
                gitlab_identifier="gitlab_model1",
                name="GitLab Identifier Model",
                max_context_tokens=200000,
                family=["mixtral"],
                params={
                    "model": "model_family",
                },
            )
            mock_get_model.return_value = mock_definition

            result = create_model_metadata(data)

            assert isinstance(result, ModelMetadata)
            assert result.friendly_name == "GitLab Identifier Model"


class TestCreateModelMetadataByTag:
    @pytest.fixture
    def fireworks_tag_model(self):
        return ChatLiteLLMDefinition(
            gitlab_identifier="kimi_k2_6_fireworks",
            name="Kimi K2.6 - Fireworks",
            max_context_tokens=256000,
            family=["kimi"],
            params={
                "model": "accounts/gitlab/deployments/z6hbhxrt",
                "custom_llm_provider": "fireworks_ai",
            },
        )

    @pytest.fixture(autouse=True)
    def setup_config(self, gitlab_model1, gitlab_model2, fireworks_tag_model):
        mock_models = {
            "gitlab_model1": gitlab_model1,
            "gitlab_model2": gitlab_model2,
            "kimi_k2_6_fireworks": fireworks_tag_model,
        }
        mock_definitions = {
            "duo_chat": UnitPrimitiveConfig(
                feature_setting="duo_chat",
                unit_primitives=[GitLabUnitPrimitive.DUO_CHAT],
                default_models=["gitlab_model1"],
                models_for_tags={
                    "small": "gitlab_model2",
                    "large": "gitlab_model1",
                    "claude": "gitlab_model1",
                },
            ),
            "no_size_feature": UnitPrimitiveConfig(
                feature_setting="no_size_feature",
                unit_primitives=[GitLabUnitPrimitive.DUO_CHAT],
                default_models=["gitlab_model1"],
            ),
            "partial_tags_feature": UnitPrimitiveConfig(
                feature_setting="partial_tags_feature",
                unit_primitives=[GitLabUnitPrimitive.DUO_CHAT],
                default_models=["gitlab_model1"],
                models_for_tags={
                    "small": "gitlab_model2",
                    "large": "model_that_does_not_exist",
                },
            ),
            "fireworks_tag_feature": UnitPrimitiveConfig(
                feature_setting="fireworks_tag_feature",
                unit_primitives=[GitLabUnitPrimitive.DUO_CHAT],
                default_models=["gitlab_model1"],
                models_for_tags={"fast": "kimi_k2_6_fireworks"},
            ),
            "multi_model_tag_feature": UnitPrimitiveConfig(
                feature_setting="multi_model_tag_feature",
                unit_primitives=[GitLabUnitPrimitive.DUO_CHAT],
                default_models=["gitlab_model1"],
                models_for_tags={
                    "large": {
                        "models": [
                            "gitlab_model1",
                            "model_that_does_not_exist",
                            "gitlab_model2",
                        ]
                    },
                    "small": {"models": ["gitlab_model2"]},
                },
            ),
        }

        def _get_model(name):
            if name in mock_models:
                return mock_models[name]
            raise ValueError(f"Model {name} not found")

        with patch.multiple(
            ModelSelectionConfig,
            get_llm_definitions=mock.Mock(return_value=mock_models),
            get_unit_primitive_config_map=mock.Mock(return_value=mock_definitions),
            get_model=mock.Mock(side_effect=_get_model),
        ):
            yield

    def test_with_feature_setting_builds_by_tag(self, gitlab_model1, gitlab_model2):
        data = {"provider": "gitlab", "feature_setting": "duo_chat"}

        result = create_model_metadata_by_tag(data)

        assert isinstance(result, ModelMetadataByTag)
        assert result.default.llm_definition == gitlab_model1
        assert result.by_tag["small"].llm_definition == gitlab_model2
        assert result.by_tag["large"].llm_definition == gitlab_model1
        assert result.by_tag["claude"].llm_definition == gitlab_model1

    def test_without_size_preference_config(self, gitlab_model1):
        data = {"provider": "gitlab", "feature_setting": "no_size_feature"}

        result = create_model_metadata_by_tag(data)

        assert isinstance(result, ModelMetadataByTag)
        assert result.default.llm_definition == gitlab_model1
        assert result.by_tag == {}

    def test_without_feature_setting(self, gitlab_model1):
        data = {"provider": "gitlab", "name": "gitlab_model1"}

        result = create_model_metadata_by_tag(data)

        assert isinstance(result, ModelMetadataByTag)
        assert result.default.llm_definition == gitlab_model1
        assert result.by_tag == {}

    @pytest.mark.parametrize(
        "data",
        [
            pytest.param(None, id="none"),
            pytest.param(5, id="number"),
            pytest.param(True, id="boolean"),
            pytest.param("provider", id="string"),
            pytest.param(["provider"], id="list"),
        ],
    )
    def test_invalid_data_raises(self, data):
        with pytest.raises(ValueError, match="provider must be present"):
            create_model_metadata_by_tag(data)

    def test_unresolvable_tag_is_skipped_not_raised(self, gitlab_model1, gitlab_model2):
        # An unresolvable models_for_tags entry must not drop the whole context:
        # the default and every resolvable tag still come through.
        data = {"provider": "gitlab", "feature_setting": "partial_tags_feature"}

        result = create_model_metadata_by_tag(data)

        assert result.default.llm_definition == gitlab_model1
        assert result.by_tag["small"].llm_definition == gitlab_model2
        assert "large" not in result.by_tag

    def test_fireworks_tag_gets_provider_key(self, fireworks_tag_model):
        # Regression test: a models_for_tags entry pointing at a Fireworks-backed model
        # must resolve to FireworksModelMetadata with its API key wired in, not a bare
        # gitlab-provider ModelMetadata with no key.
        data = {
            "provider": "gitlab",
            "feature_setting": "fireworks_tag_feature",
            "provider_keys": {"fireworks_provider_api_key": "fw"},
            "fireworks_api_base_url": "https://api.fireworks.ai/inference/v1",
        }

        result = create_model_metadata_by_tag(data)

        tag_metadata = result.by_tag["fast"]
        assert isinstance(tag_metadata, FireworksModelMetadata)
        assert tag_metadata.llm_definition == fireworks_tag_model
        params = tag_metadata.to_params()
        assert params["api_key"] == "fw"
        assert params["api_base"] == "https://api.fireworks.ai/inference/v1"

    @pytest.fixture(name="tag_request")
    def tag_request_fixture(self):
        """Fresh dict per call, because create_model_metadata pops feature_setting."""

        def _build(feature_setting: str = "multi_model_tag_feature") -> dict:
            return {"provider": "gitlab", "feature_setting": feature_setting}

        return _build

    def test_single_model_tag_resolves_like_a_bare_model_id(
        self, tag_request, gitlab_model2
    ):
        result = create_model_metadata_by_tag(tag_request())

        assert result.by_tag["small"].llm_definition == gitlab_model2

    @pytest.mark.parametrize(
        ("pick", "expected_model"),
        [
            pytest.param(lambda models: models[0], "gitlab_model1", id="first-variant"),
            pytest.param(lambda models: models[-1], "gitlab_model2", id="last-variant"),
        ],
    )
    def test_multi_model_tag_resolves_through_random_choice(
        self, request, tag_request, pick, expected_model
    ):
        with mock.patch(
            "ai_gateway.model_metadata.random.choice", side_effect=pick
        ) as choice:
            result = create_model_metadata_by_tag(tag_request())

        assert result.by_tag["large"].llm_definition == request.getfixturevalue(
            expected_model
        )
        # With no boundary every candidate stays in the pick, including one the catalog can't resolve.
        assert ["gitlab_model1", "model_that_does_not_exist", "gitlab_model2"] in [
            call.args[0] for call in choice.call_args_list
        ]

    def test_under_a_boundary_a_candidate_the_catalog_cannot_resolve_leaves_the_pick(
        self, tag_request
    ):
        # A blocks list that blocks none of these models: the boundary is set, so the pick is filtered.
        token = model_boundary_ctx.set(
            parse_model_boundary(
                {
                    "v": 1,
                    "gitlab_hosted_models_allowed": True,
                    "self_hosted_models_allowed": True,
                    "levels": [
                        {"set_by": "acme", "policy_version": 7, "models": ["other"]}
                    ],
                }
            )
        )
        try:
            with mock.patch(
                "ai_gateway.model_metadata.random.choice",
                side_effect=lambda models: models[0],
            ) as choice:
                create_model_metadata_by_tag(tag_request())
        finally:
            model_boundary_ctx.reset(token)

        assert ["gitlab_model1", "gitlab_model2"] in [
            call.args[0] for call in choice.call_args_list
        ]


class TestModelMetadataByTagGet:
    """Tests for ModelMetadataByTag.get() tag-based resolution."""

    @pytest.fixture
    def small_metadata(self, gitlab_model2):
        return ModelMetadata(
            llm_definition=gitlab_model2,
            name="gitlab_model2",
            provider="gitlab",
        )

    @pytest.fixture
    def large_metadata(self, gitlab_model1):
        return ModelMetadata(
            llm_definition=gitlab_model1,
            name="gitlab_model1",
            provider="gitlab",
        )

    @pytest.fixture
    def by_tag_metadata(self, small_metadata, large_metadata):
        return ModelMetadataByTag(
            default=large_metadata,
            by_tag={
                "small": small_metadata,
                "large": large_metadata,
                "claude": large_metadata,
            },
        )

    def test_get_none_returns_default(self, by_tag_metadata, large_metadata):
        assert by_tag_metadata.get(None) is large_metadata

    def test_get_no_args_returns_default(self, by_tag_metadata, large_metadata):
        assert by_tag_metadata.get() is large_metadata

    def test_get_small_tag(self, by_tag_metadata, small_metadata):
        assert by_tag_metadata.get("small") is small_metadata

    def test_get_large_tag(self, by_tag_metadata, large_metadata):
        assert by_tag_metadata.get("large") is large_metadata

    def test_get_claude_tag(self, by_tag_metadata, large_metadata):
        assert by_tag_metadata.get("claude") is large_metadata

    def test_get_unknown_tag_falls_back_to_default(
        self, by_tag_metadata, large_metadata
    ):
        assert by_tag_metadata.get("unknown_tag") is large_metadata

    def test_get_list_returns_first_matching_tag(self, by_tag_metadata, large_metadata):
        # First-match semantics: the first tag that maps to a configured model wins.
        assert by_tag_metadata.get(["large", "claude"]) is large_metadata

    def test_get_list_first_configured_tag_wins_even_if_tags_differ(
        self, by_tag_metadata, small_metadata
    ):
        # "small" is the first configured tag, so it wins regardless of later tags
        # mapping to a different model.
        assert by_tag_metadata.get(["small", "large"]) is small_metadata

    def test_get_list_falls_back_to_default_when_no_match(
        self, by_tag_metadata, large_metadata
    ):
        assert (
            by_tag_metadata.get(["nonexistent", "also_nonexistent"]) is large_metadata
        )

    def test_get_list_skips_unconfigured_tags(self, by_tag_metadata, small_metadata):
        # Unconfigured tags are skipped; the first configured tag wins.
        assert by_tag_metadata.get(["nonexistent", "small"]) is small_metadata

    def test_get_checks_a_tag_model_where_a_step_asks_for_it(
        self, small_metadata, large_metadata
    ):
        # The boundary blocks the large tag's model, never the small one.
        by_tag = ModelMetadataByTag(
            default=small_metadata,
            by_tag={"small": small_metadata, "large": large_metadata},
        )
        token = model_boundary_ctx.set(
            parse_model_boundary(
                {
                    "v": 1,
                    "gitlab_hosted_models_allowed": True,
                    "self_hosted_models_allowed": True,
                    "levels": [
                        {
                            "set_by": "acme",
                            "policy_version": 7,
                            "models": ["gitlab_model1"],
                        }
                    ],
                }
            )
        )
        try:
            assert by_tag.get() is small_metadata
            assert by_tag.get("small") is small_metadata
            with pytest.raises(ModelBoundaryRefusal) as refused:
                by_tag.get(["large", "small"])
        finally:
            model_boundary_ctx.reset(token)

        assert (refused.value.rule, refused.value.requested_model) == (
            "boundary.model",
            "gitlab_model1",
        )
        assert refused.value.set_by == "acme"
        assert "acme" in refused.value.message
        assert "gitlab_model" in refused.value.message
        assert by_tag.get("large") is large_metadata

    def test_add_user_propagates_to_all_tag_metadata(
        self, by_tag_metadata, small_metadata, large_metadata
    ):
        """add_user must propagate to default and every by_tag entry."""
        user = mock.MagicMock()
        by_tag_metadata.add_user(user)
        assert by_tag_metadata.default._user is user
        for tag_meta in by_tag_metadata.by_tag.values():
            assert tag_meta._user is user


class TestBuildDefaultCodeCompletionsMetadata:
    """Covers the unified helper used by v3/v4 to build default metadata for code_completions."""

    @pytest.fixture
    def fireworks_codestral(self):
        return ChatLiteLLMDefinition(
            gitlab_identifier="codestral_fw",
            name="Codestral Fireworks",
            max_context_tokens=32000,
            family=["completion_fim"],
            params={
                "model": "codestral-x",
                "custom_llm_provider": "fireworks_ai",
                "identifier": "accounts/gitlab/routers/codestral-x",
            },
        )

    @pytest.fixture
    def vertex_model(self):
        return ChatLiteLLMDefinition(
            gitlab_identifier="vertex_codestral",
            name="Vertex Codestral",
            max_context_tokens=32000,
            family=["completion_text"],
            params={
                "model": "codestral-vertex",
                "custom_llm_provider": "vertex_ai",
            },
        )

    @pytest.fixture
    def mock_user(self):
        user = mock.MagicMock()
        user.global_user_id = "user-42"
        return user

    def _patch_feature_default(self, llm_def):
        return patch.multiple(
            ModelSelectionConfig,
            get_model_for_feature=mock.Mock(return_value=llm_def),
            get_model=mock.Mock(return_value=llm_def),
        )

    def test_emits_fireworks_metadata_when_default_is_fireworks(
        self, fireworks_codestral, mock_user
    ):
        with self._patch_feature_default(fireworks_codestral):
            metadata = build_default_code_completions_metadata(
                fireworks_api_base_url="https://api.fireworks.ai/inference/v1",
                model_keys={"fireworks_provider_api_key": "fw_secret"},
                user=mock_user,
            )

        assert isinstance(metadata, FireworksModelMetadata)
        params = metadata.to_params()
        assert params["model"] == "accounts/gitlab/routers/codestral-x"
        assert params["api_key"] == "fw_secret"
        assert params["api_base"] == "https://api.fireworks.ai/inference/v1"
        assert params["session_id"] == "user-42"
        assert params["using_cache"] == "True"

    def test_falls_back_to_generic_metadata_for_non_fireworks_default(
        self, vertex_model, mock_user
    ):
        with self._patch_feature_default(vertex_model):
            metadata = build_default_code_completions_metadata(
                fireworks_api_base_url="unused",
                model_keys={"fireworks_provider_api_key": "fw_secret"},
                user=mock_user,
            )

        assert isinstance(metadata, ModelMetadata)
        assert metadata.provider == "gitlab"
        params = metadata.to_params()
        assert "api_key" not in params or params.get("api_key") != "fw_secret"

    def test_picks_the_default_model_once(
        self, vertex_model, fireworks_codestral, mock_user
    ):
        with patch.object(
            ModelSelectionConfig,
            "get_model_for_feature",
            side_effect=[vertex_model, fireworks_codestral],
        ) as mock_get_model_for_feature:
            metadata = build_default_code_completions_metadata(
                fireworks_api_base_url="unused",
                model_keys={"fireworks_provider_api_key": "fw_secret"},
                user=mock_user,
            )

        mock_get_model_for_feature.assert_called_once_with("code_completions")
        assert metadata.provider == "gitlab"
        assert metadata.name == "vertex_codestral"

    def test_using_cache_false_propagates_to_params(
        self, fireworks_codestral, mock_user
    ):
        with self._patch_feature_default(fireworks_codestral):
            metadata = build_default_code_completions_metadata(
                fireworks_api_base_url="https://api.fireworks.ai/inference/v1",
                model_keys={"fireworks_provider_api_key": "fw_secret"},
                user=mock_user,
                using_cache=False,
            )

        assert isinstance(metadata, FireworksModelMetadata)
        assert metadata.using_cache is False
        assert metadata.to_params()["using_cache"] == "False"

    def test_missing_api_key_still_returns_fireworks_metadata(
        self, fireworks_codestral, mock_user
    ):
        """Operator misconfiguration (empty `model_keys`) shouldn't crash; the metadata is still emitted so callers can
        surface a clearer error."""
        with self._patch_feature_default(fireworks_codestral):
            metadata = build_default_code_completions_metadata(
                fireworks_api_base_url="https://api.fireworks.ai/inference/v1",
                model_keys={},
                user=mock_user,
            )

        assert isinstance(metadata, FireworksModelMetadata)
        assert metadata.api_key is None
        assert "api_key" not in metadata.to_params()

    def _patch_default_pool(self, entries, models):
        pool = UnitPrimitiveConfig(
            feature_setting="code_completions",
            unit_primitives=["complete_code"],
            default_models=entries,
        )
        return patch.multiple(
            ModelSelectionConfig,
            get_resolved_unit_primitive_config_map=mock.Mock(
                return_value={"code_completions": pool}
            ),
            get_model=mock.Mock(side_effect=lambda identifier: models[identifier]),
        )

    def _fallback_for(self, current, mock_user):
        return build_fallback_code_completions_metadata(
            SimpleNamespace(name=current.gitlab_identifier, llm_definition=current),
            fireworks_api_base_url="https://api.fireworks.ai/inference/v1",
            model_keys={"fireworks_provider_api_key": "fw_secret"},
            user=mock_user,
        )

    def test_fallback_is_drawn_from_the_other_weighted_defaults(
        self, fireworks_codestral, vertex_model, mock_user
    ):
        entries = [
            DefaultModelEntry(identifier="codestral_fw", weight=60),
            DefaultModelEntry(identifier="vertex_codestral", weight=30),
            DefaultModelEntry(identifier="other_vertex", weight=10),
        ]
        models = {
            "codestral_fw": fireworks_codestral,
            "vertex_codestral": vertex_model,
            "other_vertex": vertex_model,
        }

        with (
            self._patch_default_pool(entries, models),
            patch(
                "ai_gateway.model_metadata.random.choices",
                return_value=["codestral_fw"],
            ) as mock_choices,
        ):
            metadata = self._fallback_for(vertex_model, mock_user)

        mock_choices.assert_called_once_with(
            ["codestral_fw", "other_vertex"], weights=[60.0, 10.0], k=1
        )
        assert isinstance(metadata, FireworksModelMetadata)
        assert metadata.name == "codestral_fw"
        assert metadata.api_key == "fw_secret"
        assert metadata.session_id == "user-42"

    @pytest.mark.parametrize(
        ("primary_fixture", "entries"),
        [
            (
                "fireworks_codestral",
                [
                    DefaultModelEntry(identifier="codestral_fw", weight=75),
                    DefaultModelEntry(identifier="vertex_codestral", weight=25),
                ],
            ),
            (
                "vertex_model",
                [
                    DefaultModelEntry(identifier="codestral_fw", weight=0),
                    DefaultModelEntry(identifier="vertex_codestral", weight=100),
                ],
            ),
            ("vertex_model", [DefaultModelEntry(identifier="vertex_codestral")]),
        ],
    )
    def test_fallback_is_none_when_no_other_default_applies(
        self,
        request,
        primary_fixture,
        entries,
        fireworks_codestral,
        vertex_model,
        mock_user,
    ):
        models = {"codestral_fw": fireworks_codestral, "vertex_codestral": vertex_model}

        with self._patch_default_pool(entries, models):
            assert (
                self._fallback_for(request.getfixturevalue(primary_fixture), mock_user)
                is None
            )

    def test_fallback_without_a_boundary_looks_up_only_the_model_it_serves(
        self, fireworks_codestral, vertex_model, mock_user
    ):
        entries = [
            DefaultModelEntry(identifier="codestral_fw", weight=60),
            DefaultModelEntry(identifier="vertex_codestral", weight=30),
            DefaultModelEntry(identifier="not_in_catalog", weight=10),
        ]
        models = {"codestral_fw": fireworks_codestral, "vertex_codestral": vertex_model}

        with (
            self._patch_default_pool(entries, models),
            patch(
                "ai_gateway.model_metadata.random.choices",
                return_value=["codestral_fw"],
            ),
        ):
            metadata = self._fallback_for(vertex_model, mock_user)
            lookups = ModelSelectionConfig.get_model.call_args_list

        assert metadata.name == "codestral_fw"
        assert {call.args[0] for call in lookups} == {"codestral_fw"}

    @pytest.fixture
    def boundary_claim(self):
        def _set(**claim):
            return model_boundary_ctx.set(
                parse_model_boundary(
                    {
                        "v": 1,
                        "gitlab_hosted_models_allowed": True,
                        "self_hosted_models_allowed": True,
                        "levels": [{"set_by": "acme", "policy_version": 7}],
                        **claim,
                    }
                )
            )

        tokens = []
        yield lambda **claim: tokens.append(_set(**claim))
        for token in reversed(tokens):
            model_boundary_ctx.reset(token)

    def test_fallback_with_a_boundary_checks_each_candidate_in_the_catalog(
        self, fireworks_codestral, vertex_model, mock_user, boundary_claim
    ):
        entries = [
            DefaultModelEntry(identifier="codestral_fw", weight=60),
            DefaultModelEntry(identifier="vertex_codestral", weight=30),
            DefaultModelEntry(identifier="not_in_catalog", weight=10),
        ]
        models = {"codestral_fw": fireworks_codestral, "vertex_codestral": vertex_model}
        boundary_claim()

        with self._patch_default_pool(entries, models):
            with pytest.raises(KeyError, match="not_in_catalog"):
                self._fallback_for(vertex_model, mock_user)

    def test_fallback_with_a_boundary_refuses_a_blocked_candidate(
        self, fireworks_codestral, vertex_model, mock_user, boundary_claim
    ):
        entries = [
            DefaultModelEntry(identifier="codestral_fw", weight=60),
            DefaultModelEntry(identifier="vertex_codestral", weight=30),
        ]
        models = {"codestral_fw": fireworks_codestral, "vertex_codestral": vertex_model}
        boundary_claim(gitlab_hosted_models_allowed=False)

        with self._patch_default_pool(entries, models):
            assert self._fallback_for(vertex_model, mock_user) is None


class TestMistralModelMetadata:
    """Mistral metadata creation and validation."""

    @pytest.fixture
    def mistral_def(self):
        return ChatLiteLLMDefinition(
            gitlab_identifier="devstral_2_mistral",
            name="Devstral 2 - Mistral",
            max_context_tokens=256000,
            family=["mistral"],
            params={
                "model": "mistral/devstral-2512",
                "custom_llm_provider": "mistral",
            },
        )

    def test_happy_path(self, mock_models, mistral_def):
        mock_models["devstral_2_mistral"] = mistral_def

        result = create_model_metadata(
            {
                "provider": "mistral",
                "name": "devstral_2_mistral",
                "provider_keys": {"mistral_api_key": "mk"},
            }
        )

        assert isinstance(result, ModelMetadata)
        assert result.provider == "mistral"
        assert result.api_key == "mk"
        # `mistral/` prefix already present in params.model must not be duplicated.
        assert result.identifier == "mistral/devstral-2512"
        assert result.llm_definition == mistral_def

    def test_adds_prefix_when_missing(self, mock_models):
        mock_models["devstral_2_mistral"] = ChatLiteLLMDefinition(
            gitlab_identifier="devstral_2_mistral",
            name="Devstral 2 - Mistral",
            max_context_tokens=256000,
            family=["mistral"],
            params={"model": "devstral-2512", "custom_llm_provider": "mistral"},
        )

        result = create_model_metadata(
            {
                "provider": "mistral",
                "name": "devstral_2_mistral",
                "provider_keys": {"mistral_api_key": "mk"},
            }
        )

        assert result.identifier == "mistral/devstral-2512"

    def test_missing_model_raises(self, mock_models):
        mock_models["devstral_2_mistral"] = ChatLiteLLMDefinition(
            gitlab_identifier="devstral_2_mistral",
            name="Devstral 2 - Mistral",
            max_context_tokens=256000,
            family=["mistral"],
            params={"model": "", "custom_llm_provider": "mistral"},
        )

        with pytest.raises(ValueError, match=r"missing `params.model`"):
            create_model_metadata(
                {
                    "provider": "mistral",
                    "name": "devstral_2_mistral",
                    "provider_keys": {"mistral_api_key": "mk"},
                }
            )


class TestBuildDefaultFeatureSettingMetadata:
    """Covers the gitlab-provider resolver used by the ModelMetadataInterceptor."""

    @pytest.fixture
    def fireworks_def(self):
        return ChatLiteLLMDefinition(
            gitlab_identifier="kimi_k2_6_fireworks",
            name="Kimi K2.6 - Fireworks",
            max_context_tokens=256000,
            family=["kimi"],
            params={
                "model": "accounts/gitlab/deployments/z6hbhxrt",
                "custom_llm_provider": "fireworks_ai",
            },
        )

    @pytest.fixture
    def mistral_def(self):
        return ChatLiteLLMDefinition(
            gitlab_identifier="devstral_2_mistral",
            name="Devstral 2 - Mistral",
            max_context_tokens=256000,
            family=["mistral"],
            params={
                "model": "mistral/devstral-2512",
                "custom_llm_provider": "mistral",
            },
        )

    @pytest.fixture
    def vertex_def(self):
        return ChatLiteLLMDefinition(
            gitlab_identifier="gemini_3_1_pro_preview_vertex",
            name="Gemini 3.1 Pro Preview - Vertex",
            max_context_tokens=1000000,
            family=["gemini"],
            params={"model": "gemini-3-1-pro", "custom_llm_provider": "vertex_ai"},
        )

    @pytest.fixture
    def mock_user(self):
        user = mock.MagicMock()
        user.global_user_id = "user-42"
        return user

    def _patch_resolvers(self, llm_def):
        return patch.multiple(
            ModelSelectionConfig,
            get_model=mock.Mock(return_value=llm_def),
            get_model_for_feature=mock.Mock(return_value=llm_def),
        )

    def test_identifier_resolves_fireworks(self, fireworks_def, mock_user):
        with self._patch_resolvers(fireworks_def):
            metadata = build_default_feature_setting_metadata(
                feature_setting=None,
                identifier="kimi_k2_6_fireworks",
                model_keys={"fireworks_provider_api_key": "fw"},
                fireworks_api_base_url="https://api.fireworks.ai/inference/v1",
                user=mock_user,
            )

        assert isinstance(metadata, FireworksModelMetadata)
        params = metadata.to_params()
        assert params["model"] == "accounts/gitlab/deployments/z6hbhxrt"
        assert params["api_key"] == "fw"
        assert params["api_base"] == "https://api.fireworks.ai/inference/v1"
        assert params["session_id"] == "user-42"

    def test_feature_setting_resolves_mistral(self, mistral_def, mock_user):
        with self._patch_resolvers(mistral_def):
            metadata = build_default_feature_setting_metadata(
                feature_setting="duo_agent_platform_agentic_chat",
                model_keys={"mistral_api_key": "mk"},
                fireworks_api_base_url="unused",
                user=mock_user,
            )

        assert isinstance(metadata, ModelMetadata)
        assert metadata.provider == "mistral"
        assert metadata.api_key == "mk"
        assert metadata.identifier == "mistral/devstral-2512"

    def test_non_fireworks_non_mistral_falls_back_to_gitlab(
        self, vertex_def, mock_user
    ):
        with self._patch_resolvers(vertex_def):
            metadata = build_default_feature_setting_metadata(
                feature_setting="duo_agent_platform_agentic_chat",
                model_keys={"fireworks_provider_api_key": "fw"},
                fireworks_api_base_url="unused",
                user=mock_user,
            )

        assert isinstance(metadata, ModelMetadata)
        assert metadata.llm_definition == vertex_def
        # Provider keys must NOT leak into non-fireworks/mistral metadata.
        assert metadata.api_key is None or metadata.api_key != "fw"

    def test_raises_when_neither_identifier_nor_feature_setting(self):
        with pytest.raises(ValueError, match="Either identifier or feature_setting"):
            build_default_feature_setting_metadata(
                feature_setting=None,
                identifier=None,
                model_keys={},
                fireworks_api_base_url="unused",
            )


class TestCompletionContextMaxPercentForModelMetadata:
    @staticmethod
    def _model_metadata(custom_llm_provider):
        params = SimpleNamespace(custom_llm_provider=custom_llm_provider)
        return SimpleNamespace(llm_definition=SimpleNamespace(params=params))

    def test_fireworks_caps_context_at_v2_value(self):
        metadata = self._model_metadata("fireworks_ai")

        assert completion_context_max_percent_for_model_metadata(metadata) == 0.3

    def test_vertex_caps_context_at_v2_value(self):
        metadata = self._model_metadata("vertex_ai")

        assert completion_context_max_percent_for_model_metadata(metadata) == 0.3

    def test_other_provider_uses_engine_default(self):
        metadata = self._model_metadata("anthropic")

        assert completion_context_max_percent_for_model_metadata(metadata) is None


class TestRawIdentifierNextToName:
    """A raw `identifier` next to `name` is the operator's model, so only a gateway that serves custom models keeps
    it."""

    RAW = {
        "provider": "vertex-ai",
        "name": "claude_sonnet_4_6_vertex",
        "identifier": "vertex_ai/claude-opus-4-8",
    }

    @pytest.mark.usefixtures("cloud_gateway")
    def test_a_gateway_without_custom_models_ignores_it(self):
        metadata = create_model_metadata(dict(self.RAW))

        assert isinstance(metadata, ModelMetadata)
        assert metadata.llm_definition.gitlab_identifier == "claude_sonnet_4_6_vertex"
        assert metadata.identifier is None
        assert "claude-opus-4-8" not in str(metadata.to_params())

    @pytest.mark.usefixtures("custom_models_gateway")
    def test_a_gateway_with_custom_models_keeps_it(self):
        metadata = create_model_metadata(dict(self.RAW))

        assert isinstance(metadata, ModelMetadata)
        assert metadata.identifier == "vertex_ai/claude-opus-4-8"


@pytest.mark.usefixtures("custom_models_gateway")
class TestSelfHostedIdentifierMatching:
    @pytest.fixture(name="family")
    def family_fixture(self):
        return ChatLiteLLMDefinition(
            gitlab_identifier="claude_3",
            name="Self-Hosted Claude",
            max_context_tokens=200000,
            params={"temperature": 0.0, "max_tokens": 64000},
            prompt_params={"timeout": 10},
        )

    @pytest.fixture(name="matched")
    def matched_fixture(self):
        return ChatLiteLLMDefinition(
            gitlab_identifier="claude_sonnet_4_6_bedrock",
            name="Claude Sonnet 4.6",
            max_context_tokens=1000000,
            supports_assistant_prefill=True,
            supports_vision=True,
            use_model_max_tokens=True,
            params={
                "model": "bedrock/global.anthropic.claude-sonnet-4-6",
                "custom_llm_provider": "bedrock",
                "temperature": 0.5,
                "max_tokens": 128000,
            },
            prompt_params={"vertex_location": "global"},
        )

    @pytest.fixture(name="patch_config")
    def patch_config_fixture(self, family):
        def _patch(found):
            return patch.multiple(
                ModelSelectionConfig,
                get_model=mock.Mock(return_value=family),
                find_by_identifier=mock.Mock(return_value=found),
            )

        return _patch

    def test_match_copies_selected_fields(self, family, matched, patch_config):
        with patch_config(matched):
            result = create_model_metadata(
                {
                    "provider": "openai",
                    "name": "claude_3",
                    "identifier": "bedrock/eu.anthropic.claude-sonnet-4-6",
                }
            )

        definition = result.llm_definition
        # Copied from the matched entry
        assert definition.max_context_tokens == 1000000
        assert definition.use_model_max_tokens is True
        assert definition.params.max_tokens == 128000
        assert definition.params.temperature == 0.5
        # Kept from the family entry
        assert definition.supports_assistant_prefill is False
        assert definition.supports_vision is None
        assert definition.gitlab_identifier == "claude_3"
        assert result.name == "claude_3"
        assert definition.params.model is None
        assert definition.params.custom_llm_provider is None
        assert definition.prompt_params == family.prompt_params
        # The cached family entry is not changed
        assert family.max_context_tokens == 200000
        assert family.params.max_tokens == 64000

    def test_unset_matched_params_keep_family_value(
        self, family, matched, patch_config
    ):
        matched.params.temperature = None

        with patch_config(matched):
            result = create_model_metadata(
                {
                    "provider": "openai",
                    "name": "claude_3",
                    "identifier": "vertex_ai/gemini-3.7-flash",
                }
            )

        assert result.llm_definition.params.temperature == family.params.temperature

    @pytest.mark.parametrize(
        ("matched_flags", "expected"),
        [
            # Not set on the matched entry: the family `true` stays
            ({}, True),
            # Set to `false` on the matched entry: it is copied
            ({"strip_reasoning": False}, False),
        ],
    )
    def test_capability_flags_copied_only_when_set(self, matched_flags, expected):
        family = ChatLiteLLMDefinition(
            gitlab_identifier="qwen",
            name="Self-Hosted Qwen",
            max_context_tokens=262144,
            strip_reasoning=True,
            params={"temperature": 0.0},
        )
        matched = ChatLiteLLMDefinition(
            gitlab_identifier="qwen_vertex",
            name="Qwen Vertex",
            max_context_tokens=1000000,
            params={"model": "qwen3", "custom_llm_provider": "vertex_ai"},
            **matched_flags,
        )

        with patch.multiple(
            ModelSelectionConfig,
            get_model=mock.Mock(return_value=family),
            find_by_identifier=mock.Mock(return_value=matched),
        ):
            result = create_model_metadata(
                {
                    "provider": "openai",
                    "name": "qwen",
                    "identifier": "vertex_ai/qwen3",
                }
            )

        assert result.llm_definition.strip_reasoning is expected
        assert result.llm_definition.max_context_tokens == 1000000

    @pytest.mark.parametrize(
        "data",
        [
            # No match: the family entry is used without changes
            {
                "provider": "openai",
                "name": "claude_3",
                "identifier": "custom_openai/my-model",
            },
            # No identifier
            {"provider": "openai", "name": "claude_3"},
        ],
    )
    def test_family_used_when_not_matched(self, family, patch_config, data):
        with patch_config(None):
            result = create_model_metadata(data)

        assert result.llm_definition == family

    def test_gitlab_request_without_name_is_not_matched(self, family, matched):
        with patch.multiple(
            ModelSelectionConfig,
            get_model=mock.Mock(return_value=family),
            find_by_identifier=mock.Mock(return_value=matched),
        ):
            result = create_model_metadata(
                {"provider": "gitlab", "identifier": "claude_3"}
            )
            ModelSelectionConfig.find_by_identifier.assert_not_called()

        assert result.llm_definition == family


class TestEffort:
    """The level is passed through as sent, whatever the model lists."""

    @pytest.fixture
    def sonnet(self, claude_effort_model):
        return claude_effort_model

    @pytest.mark.parametrize("effort", ["high", None, "turbo"])
    def test_effort_on_a_model_with_levels(self, sonnet, effort):
        metadata = ModelMetadata(
            provider="gitlab",
            name="claude_sonnet_5_5",
            llm_definition=sonnet,
            effort=effort,
        )

        assert metadata.effort == effort

    def test_effort_becomes_the_reasoning_effort_param(self, sonnet):
        metadata = ModelMetadata(
            provider="gitlab",
            name="claude_sonnet_5_5",
            llm_definition=sonnet,
            effort="high",
        )

        params = metadata.to_params()

        assert params["reasoning_effort"] == "high"
        assert "effort" not in params

    def test_fireworks_model_passes_the_level_on(self):
        kimi = ChatLiteLLMDefinition(
            gitlab_identifier="kimi_k3_fireworks",
            name="Kimi K3",
            max_context_tokens=200000,
            family=["kimi"],
            params={"model": "kimi-k3"},
            effort_levels=["low", "high", "max"],
        )
        metadata = FireworksModelMetadata(
            provider="fireworks_ai",
            name="kimi_k3_fireworks",
            llm_definition=kimi,
            model_identifier="accounts/fireworks/models/kimi-k3",
            effort="high",
        )

        assert metadata.to_params()["reasoning_effort"] == "high"

    @pytest.mark.parametrize("effort", [None, ""])
    def test_no_level_adds_no_reasoning_param(self, sonnet, effort):
        metadata = ModelMetadata(
            provider="gitlab",
            name="claude_sonnet_5_5",
            llm_definition=sonnet,
            effort=effort,
        )

        assert "reasoning_effort" not in metadata.to_params()

    def test_resolve_provider_aware_metadata_carries_the_level(self, sonnet):
        metadata = resolve_provider_aware_metadata(
            sonnet, provider_keys={}, fireworks_api_base_url="", effort="max"
        )

        assert metadata.effort == "max"

    @pytest.mark.parametrize(
        ("provider", "params"),
        [
            (
                "fireworks_ai",
                {"model": "kimi-k3", "identifier": "accounts/fireworks/models/kimi-k3"},
            ),
            ("mistral", {"model": "mistral/devstral-2512"}),
        ],
    )
    def test_server_keyed_providers_carry_the_level(
        self, mock_models, provider, params
    ):
        definition = ChatLiteLLMDefinition(
            gitlab_identifier=f"effort_{provider}",
            name=f"Effort {provider}",
            max_context_tokens=200_000,
            params={**params, "custom_llm_provider": provider},
            effort_levels=["low", "high"],
        )
        mock_models[definition.gitlab_identifier] = definition

        metadata = resolve_provider_aware_metadata(
            definition,
            provider_keys={},
            fireworks_api_base_url="https://fireworks.example.com",
            effort="high",
        )

        assert metadata.llm_definition == definition
        assert metadata.effort == "high"

    def test_build_default_feature_setting_metadata(self):
        metadata = build_default_feature_setting_metadata(
            feature_setting="duo_agent_platform",
            model_keys={"fireworks_provider_api_key": "fw-key"},
            fireworks_api_base_url="https://fw",
            identifier="claude_sonnet_5_5",
            effort="low",
        )

        assert metadata.llm_definition.gitlab_identifier == "claude_sonnet_5_5"
        assert metadata.effort == "low"

    def test_create_model_metadata_reads_the_level_from_request_data(self):
        metadata = create_model_metadata(
            {
                "provider": "gitlab",
                "identifier": "claude_sonnet_5_5",
                "effort": "medium",
            }
        )

        assert metadata.effort == "medium"
