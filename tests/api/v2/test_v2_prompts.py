# pylint: disable=line-too-long,file-naming-for-tests
import json
from typing import Any, List, Optional
from unittest.mock import patch

import pytest
from fastapi import HTTPException
from gitlab_cloud_connector import CloudConnectorUser, GitLabUnitPrimitive, UserClaims
from langchain_core.messages.ai import AIMessage, UsageMetadata
from pydantic import AnyUrl
from structlog.testing import capture_logs

from ai_gateway.api.v2 import api_router
from ai_gateway.model_metadata import (
    AmazonQModelMetadata,
    ModelMetadata,
    TypeModelMetadata,
)
from ai_gateway.model_selection import PromptNotServedOverHttpError
from ai_gateway.model_selection.model_selection_config import (
    ChatAmazonQDefinition,
    ChatLiteLLMDefinition,
)
from ai_gateway.model_selection.models import ChatAmazonQParams, ChatLiteLLMParams
from lib.context import TokenUsage
from tests.conftest import FakeModel

# `mock_registry_get` returns the `test` prompt, which declares no `models_from`. The prompt routes refuse such a
# version outside `log` and `off` mode, so the tests run in `log` mode unless a test picks another mode.
pytestmark = pytest.mark.usefixtures("feature_allowlist_mode")


@pytest.fixture(name="fast_api_router", scope="class")
def fast_api_router_fixture():
    return api_router


@pytest.fixture(name="mock_get_usage_metadata")
def mock_get_usage_metadata_fixture(token_usage: TokenUsage | None):
    with patch("ai_gateway.api.v2.prompts.invoke.token_usage") as mock:
        mock.get.return_value = token_usage
        yield mock


class TestPrompt:
    @pytest.mark.usefixtures(
        "mock_get_usage_metadata", "frozen_datetime_now", "custom_models_gateway"
    )
    @pytest.mark.parametrize(
        (
            "inputs",
            "prompt_version",
            "input_model_metadata",
            "token_usage",
            "expected_get_args",
            "expected_status",
            "expected_response",
            "compatible_versions",
        ),
        [
            (
                {"name": "John", "age": 20},
                None,
                None,
                None,
                ("test", None, None, None),
                200,
                {"content": "Hi John!"},
                ["1.0.0"],
            ),
            (
                {"name": "John", "age": 20},
                None,
                None,
                {"model": {"input_tokens": 10, "output_tokens": 20}},
                ("test", None, None, None),
                200,
                {
                    "content": "Hi John!",
                    "usage": {"model": {"input_tokens": 10, "output_tokens": 20}},
                },
                ["1.0.0"],
            ),
            (
                {"name": "John", "age": 20},
                "^2.0.0",
                None,
                None,
                ("test", "^2.0.0", None, None),
                200,
                {"content": "Hi John!"},
                ["2.0.0"],
            ),
            (
                {"name": "John", "age": 20},
                None,
                ModelMetadata(
                    name="mistral",
                    provider="litellm",
                    endpoint=AnyUrl("http://localhost:4000"),
                    api_key="token",
                    llm_definition=ChatLiteLLMDefinition(
                        gitlab_identifier="mistral",
                        name="Mistral",
                        max_context_tokens=128000,
                        requires_paid_credits=False,
                    ),
                ),
                None,
                (
                    "test",
                    None,
                    ModelMetadata(
                        name="mistral",
                        provider="litellm",
                        endpoint=AnyUrl("http://localhost:4000"),
                        api_key="token",
                        llm_definition=ChatLiteLLMDefinition(
                            name="Mistral",
                            gitlab_identifier="mistral",
                            max_context_tokens=128000,
                            requires_paid_credits=False,
                            family=["mistral"],
                            params=ChatLiteLLMParams(
                                model="mistral",
                                temperature=0.0,
                                max_tokens=4096,
                            ),
                        ),
                        friendly_name="Mistral",
                        is_custom_model=True,
                    ),
                    None,
                ),
                200,
                {"content": "Hi John!"},
                ["1.0.0"],
            ),
            (
                {"name": "John", "age": 20},
                None,
                AmazonQModelMetadata(
                    name="amazon_q",
                    provider="amazon_q",
                    role_arn="role-arn",
                    llm_definition=ChatAmazonQDefinition(
                        gitlab_identifier="amazon_q",
                        name="Amazon Q",
                        max_context_tokens=200000,
                        requires_paid_credits=False,
                    ),
                ),
                None,
                (
                    "test",
                    None,
                    AmazonQModelMetadata(
                        name="amazon_q",
                        provider="amazon_q",
                        role_arn="role-arn",
                        llm_definition=ChatAmazonQDefinition(
                            gitlab_identifier="amazon_q",
                            name="Amazon Q",
                            max_context_tokens=200000,
                            requires_paid_credits=False,
                            family=["amazon_q"],
                            params=ChatAmazonQParams(
                                model="amazon_q",
                            ),
                        ),
                        friendly_name="Amazon Q",
                    ),
                    None,
                ),
                200,
                {"content": "Hi John!"},
                ["1.0.0"],
            ),
            (
                {"name": "John", "age": 20},
                "^2.0.0",
                None,
                None,
                ("test", "^2.0.0", None, None),
                400,
                {"detail": "No prompt version found matching the query"},
                [],
            ),
            (
                {"name": "John", "age": 20},
                None,
                None,
                None,
                ("test", None, None, None),
                404,
                {"detail": "Prompt 'test' not found"},
                None,
            ),
            (
                {"name": "John"},
                None,
                None,
                None,
                ("test", None, None, None),
                422,
                {
                    "detail": "\"Input to ChatPromptTemplate is missing variables {'age'}.  Expected: ['age', 'current_date', 'name'] Received: ['name', 'current_date']"
                },
                ["1.0.0"],
            ),
        ],
    )
    def test_request(
        self,
        mock_registry_get,
        mock_client,
        mock_track_internal_event,
        unit_primitive: GitLabUnitPrimitive,
        inputs: dict[str, str],
        prompt_version: Optional[str],
        input_model_metadata: Optional[TypeModelMetadata],
        # pylint: disable-next=unused-argument
        token_usage: (
            TokenUsage | None
        ),  # routed to mock_get_usage_metadata via parametrize
        expected_get_args: dict,
        expected_status: int,
        expected_response: Any,
        compatible_versions: Optional[List[str]],
    ):
        response = mock_client.post(
            "/prompts/test",
            headers={
                "Authorization": "Bearer 12345",
                "X-Gitlab-Authentication-Type": "oidc",
            },
            json={
                "inputs": inputs,
                "prompt_version": prompt_version,
                "model_metadata": input_model_metadata
                and input_model_metadata.model_dump(
                    exclude={"llm_definition", "friendly_name"},
                    mode="json",
                ),
            },
        )

        mock_registry_get.compatible_versions = compatible_versions
        mock_registry_get.assert_called_with(*expected_get_args, is_graph_node=False)
        assert response.status_code == expected_status

        actual_response = response.json()

        if "detail" in expected_response:
            assert expected_response["detail"] in actual_response["detail"]
        else:
            assert actual_response == expected_response

        if compatible_versions is not None and len(compatible_versions) > 0:
            mock_track_internal_event.assert_called_once_with(
                f"request_{unit_primitive.value}",
                category="ai_gateway.api.v2.prompts.invoke",
            )
        else:
            mock_track_internal_event.assert_not_called()

    @pytest.mark.usefixtures("mock_get_usage_metadata", "frozen_datetime_now")
    @pytest.mark.parametrize(
        ("token_usage", "expected_response"),
        [
            (None, {"content": "Hi John!"}),
            (
                {"model": {"input_tokens": 10, "output_tokens": 20}},
                {
                    "content": "Hi John!",
                    "usage": {"model": {"input_tokens": 10, "output_tokens": 20}},
                },
            ),
        ],
    )
    @pytest.mark.asyncio
    async def test_streaming_request(
        self,
        mock_client,
        mock_registry_get,
        expected_response,
    ):
        response = mock_client.post(
            "/prompts/test",
            headers={
                "Authorization": "Bearer 12345",
                "X-Gitlab-Authentication-Type": "oidc",
            },
            json={
                "inputs": {"name": "John", "age": 20},
                "prompt_version": "^2.0.0",
                "stream": True,
            },
        )

        mock_registry_get.assert_called_with(
            "test", "^2.0.0", None, None, is_graph_node=False
        )
        assert response.status_code == 200
        assert response.json() == expected_response
        assert response.headers["content-type"] == "text/event-stream; charset=utf-8"


class TestStreamingTokenUsage:
    """Streaming through the real token-usage context variable (no `token_usage` mock).

    Regression coverage for
    https://gitlab.com/gitlab-org/modelops/applied-ml/code-suggestions/ai-assist/-/issues/2534:
    usage metadata is only registered once the LLM finishes, so intermediate chunks
    carry no usage and the final chunk must carry the accumulated counts.
    """

    @pytest.fixture(name="model_factory")
    def model_factory_fixture(self):
        return lambda *args, **kwargs: FakeModel(
            model_engine="fake-engine",
            model_name="fake-model",
            responses=["Hi John!"],
            usage_metadata=UsageMetadata(
                input_tokens=10, output_tokens=20, total_tokens=30
            ),
        )

    def test_final_chunk_carries_usage(self, mock_client, mock_registry_get):
        response = mock_client.post(
            "/prompts/test",
            headers={
                "Authorization": "Bearer 12345",
                "X-Gitlab-Authentication-Type": "oidc",
            },
            json={
                "inputs": {"name": "John", "age": 20},
                "stream": True,
            },
        )

        assert response.status_code == 200
        assert response.headers["content-type"] == "text/event-stream; charset=utf-8"

        chunks = [json.loads(line) for line in response.text.splitlines()]

        assert len(chunks) > 1
        assert "".join(chunk["content"] for chunk in chunks) == "Hi John!"

        # Usage is only known once the LLM finishes; intermediate chunks omit it
        assert all("usage" not in chunk for chunk in chunks[:-1])
        assert chunks[-1]["usage"] == {
            "fake-model": {"input_tokens": 10, "output_tokens": 20}
        }


class TestNonStreamedTokenUsage:
    """Non-streamed responses through the real token-usage context variable."""

    @pytest.fixture(name="model_factory")
    def model_factory_fixture(self):
        return lambda *args, **kwargs: FakeModel(
            model_engine="fake-engine",
            model_name="fake-model",
            responses=["Hi John!"],
            usage_metadata=UsageMetadata(
                input_tokens=10, output_tokens=20, total_tokens=30
            ),
        )

    def test_response_carries_usage(self, mock_client, mock_registry_get):
        response = mock_client.post(
            "/prompts/test",
            headers={
                "Authorization": "Bearer 12345",
                "X-Gitlab-Authentication-Type": "oidc",
            },
            json={"inputs": {"name": "John", "age": 20}},
        )

        assert response.status_code == 200
        body = response.json()
        assert body["content"] == "Hi John!"
        assert body["usage"] == {
            "fake-model": {"input_tokens": 10, "output_tokens": 20}
        }


class TestNonStreamedEmptyTokenUsage:
    """The usage field is omitted when the model reports no usage metadata."""

    @pytest.fixture(name="model_factory")
    def model_factory_fixture(self):
        return lambda *args, **kwargs: FakeModel(
            model_engine="fake-engine",
            model_name="fake-model",
            responses=["Hi John!"],
        )

    def test_response_omits_usage(self, mock_client, mock_registry_get):
        response = mock_client.post(
            "/prompts/test",
            headers={
                "Authorization": "Bearer 12345",
                "X-Gitlab-Authentication-Type": "oidc",
            },
            json={"inputs": {"name": "John", "age": 20}},
        )

        assert response.status_code == 200
        assert "usage" not in response.json()


@pytest.mark.usefixtures("frozen_datetime_now", "mock_registry_get")
class TestPromptFeatureCategory:
    @pytest.fixture(name="unit_primitive")
    def unit_primitive_fixture(self):
        return GitLabUnitPrimitive.EXPLAIN_VULNERABILITY

    def test_category_of_prompt_unit_primitive(self, mock_client):
        with capture_logs() as cap_logs:
            response = mock_client.post(
                "/prompts/test",
                headers={
                    "Authorization": "Bearer 12345",
                    "X-Gitlab-Authentication-Type": "oidc",
                },
                json={"inputs": {"name": "John", "age": 20}},
            )

        assert response.status_code == 200
        [access_log] = [log for log in cap_logs if log.get("method") == "POST"]
        assert access_log.get("meta.feature_category") == "vulnerability_management"


@pytest.mark.usefixtures("frozen_datetime_now", "mock_registry_get", "cloud_gateway")
@pytest.mark.parametrize("feature_allowlist_mode", ["fallback"], indirect=True)
class TestPromptVersionWithoutModelsFrom:
    """The `test` prompt of `mock_registry_get` declares no `models_from`."""

    def test_refuses_the_version(self, mock_client, feature_allowlist_mode):
        response = mock_client.post(
            "/prompts/test",
            headers={
                "Authorization": "Bearer 12345",
                "X-Gitlab-Authentication-Type": "oidc",
            },
            json={"inputs": {"name": "John", "age": 20}},
        )

        assert response.status_code == 403
        assert response.json() == {
            "detail": str(PromptNotServedOverHttpError("test", None))
        }


class TestUnauthorizedScopes:
    @pytest.fixture(name="auth_user")
    def auth_user_fixture(self):
        return CloudConnectorUser(
            authenticated=True,
            claims=UserClaims(scopes=["unauthorized_scope"]),
        )

    @pytest.mark.usefixtures("mock_ai_gateway_container", "mock_registry_get")
    def test_failed_authorization_scope(self, mock_client):
        response = mock_client.post(
            "/prompts/test",
            headers={
                "Authorization": "Bearer 12345",
                "X-Gitlab-Authentication-Type": "oidc",
            },
            json={"inputs": {}},
        )

        assert response.status_code == 403
        assert response.json() == {"detail": "Unauthorized to access 'test'"}


@pytest.mark.usefixtures(
    "frozen_datetime_now", "mock_ai_gateway_container", "mock_registry_get"
)
class TestTokenIssuer:
    """The prompt routes serve GitLab-issued tokens only, not tokens the AI Gateway signs for direct access."""

    @pytest.mark.parametrize(
        ("issuer", "expected_status"),
        [("gitlab.com", 200), ("gitlab-ai-gateway", 403)],
    )
    def test_issuer(self, mock_client, expected_status):
        response = mock_client.post(
            "/prompts/test",
            headers={
                "Authorization": "Bearer 12345",
                "X-Gitlab-Authentication-Type": "oidc",
            },
            json={"inputs": {"name": "John", "age": 20}},
        )

        assert response.status_code == expected_status
        if expected_status == 403:
            assert response.json() == {"detail": "Unauthorized to access 'test'"}


class TestMisdirectedRequest:
    @pytest.fixture(name="mock_model_misdirection")
    def mock_model_misdirection_fixture(self):
        with patch("ai_gateway.prompts.base.Prompt.ainvoke") as mock:
            mock.side_effect = HTTPException(
                status_code=401, detail="Invalid credentials"
            )

            yield mock

    @pytest.mark.usefixtures("mock_model_misdirection", "custom_models_gateway")
    def test_misdirected_request(self, mock_registry_get, mock_client, model_metadata):
        response = mock_client.post(
            "/prompts/test",
            headers={
                "Authorization": "Bearer 12345",
                "X-Gitlab-Authentication-Type": "oidc",
            },
            json={
                "inputs": {"name": "John", "age": 20},
                "model_metadata": model_metadata
                and model_metadata.model_dump(
                    exclude={"llm_definition", "friendly_name"},
                    mode="json",
                ),
            },
        )
        mock_registry_get.assert_called_with(
            "test", None, model_metadata, None, is_graph_node=False
        )
        assert response.status_code == 421
        assert response.json() == {"detail": "401: Unauthorized"}

    @pytest.mark.usefixtures("custom_models_gateway")
    def test_misdirected_request_non_standard_status_code(
        self, mock_registry_get, mock_client, model_metadata
    ):
        class _OverloadedError(Exception):
            status_code = 529

        with patch("ai_gateway.prompts.base.Prompt.ainvoke") as mock:
            mock.side_effect = _OverloadedError("Overloaded")
            response = mock_client.post(
                "/prompts/test",
                headers={
                    "Authorization": "Bearer 12345",
                    "X-Gitlab-Authentication-Type": "oidc",
                },
                json={
                    "inputs": {"name": "John", "age": 20},
                    "model_metadata": model_metadata
                    and model_metadata.model_dump(
                        exclude={"llm_definition", "friendly_name"},
                        mode="json",
                    ),
                },
            )

        assert response.status_code == 421
        assert response.json() == {"detail": "529: Unknown Status"}


class TestContentBlockResponse:
    """Some providers (e.g. `google_genai`) return message content as a list of blocks rather than a plain string."""

    @pytest.fixture(name="model_factory")
    def model_factory_fixture(self):
        return lambda *args, **kwargs: FakeModel(
            model_engine="fake-engine",
            model_name="fake-model",
            responses=[AIMessage(content=[{"type": "text", "text": "Hi John!"}])],
        )

    def test_flattens_content_blocks_to_text(self, mock_client, mock_registry_get):
        response = mock_client.post(
            "/prompts/test",
            headers={
                "Authorization": "Bearer 12345",
                "X-Gitlab-Authentication-Type": "oidc",
            },
            json={"inputs": {"name": "John", "age": 20}},
        )

        assert response.status_code == 200
        assert response.json()["content"] == "Hi John!"


class TestContentBlockResponseWithNonTextBlocks:
    """Non-text blocks (e.g. thinking/tool blocks) are skipped when flattening."""

    @pytest.fixture(name="model_factory")
    def model_factory_fixture(self):
        return lambda *args, **kwargs: FakeModel(
            model_engine="fake-engine",
            model_name="fake-model",
            responses=[
                AIMessage(
                    content=[
                        {"type": "thinking", "thinking": "Let me think..."},
                        {"type": "text", "text": "Hi "},
                        {"type": "text", "text": "John!"},
                    ]
                )
            ],
        )

    def test_skips_non_text_blocks(self, mock_client, mock_registry_get):
        response = mock_client.post(
            "/prompts/test",
            headers={
                "Authorization": "Bearer 12345",
                "X-Gitlab-Authentication-Type": "oidc",
            },
            json={"inputs": {"name": "John", "age": 20}},
        )

        assert response.status_code == 200
        assert response.json()["content"] == "Hi John!"


class TestContentBlockResponseWithOnlyNonTextBlocks:
    """Content with no text blocks flattens to an empty string."""

    @pytest.fixture(name="model_factory")
    def model_factory_fixture(self):
        return lambda *args, **kwargs: FakeModel(
            model_engine="fake-engine",
            model_name="fake-model",
            responses=[
                AIMessage(content=[{"type": "thinking", "thinking": "Let me think..."}])
            ],
        )

    def test_flattens_to_empty_string(self, mock_client, mock_registry_get):
        response = mock_client.post(
            "/prompts/test",
            headers={
                "Authorization": "Bearer 12345",
                "X-Gitlab-Authentication-Type": "oidc",
            },
            json={"inputs": {"name": "John", "age": 20}},
        )

        assert response.status_code == 200
        assert response.json()["content"] == ""
