# pylint: disable=condition-evals-to-constant,file-naming-for-tests,line-too-long,too-many-arguments,too-many-lines,too-many-positional-arguments

import asyncio
import time
from typing import Any, Dict, List, Optional, Union
from unittest.mock import ANY, AsyncMock, Mock, patch

import pytest
from dependency_injector import containers
from fastapi import Request, status
from fastapi.testclient import TestClient
from gitlab_cloud_connector import CloudConnectorUser, UserClaims
from langchain_core.messages import AIMessage
from snowplow_tracker import Snowplow
from starlette.datastructures import CommaSeparatedStrings
from structlog.testing import capture_logs

from ai.apps.aigw.server import setup_custom_exception_handlers
from ai_gateway.api.client_disconnect import ClientDisconnectedError
from ai_gateway.api.error_utils import capture_validation_errors
from ai_gateway.api.v2 import api_router
from ai_gateway.api.v2.code.completions import (
    _get_gitlab_identifier,
    _track_code_suggestions_event,
)
from ai_gateway.code_suggestions.base import CodeSuggestionsOutput
from ai_gateway.code_suggestions.processing.typing import LanguageId
from ai_gateway.model_metadata import create_model_metadata
from ai_gateway.model_selection import ModelSelectionConfig
from ai_gateway.model_selection.model_selection_config import ChatLiteLLMDefinition
from ai_gateway.model_selection.models import ChatLiteLLMParams
from ai_gateway.models import KindModelProvider
from ai_gateway.models.base import ModelMetadata
from ai_gateway.models.base_chat import Message, Role
from ai_gateway.models.base_text import TextGenModelChunk
from ai_gateway.tracking.container import ContainerTracking
from ai_gateway.tracking.instrumentator import SnowplowInstrumentator
from ai_gateway.tracking.snowplow import SnowplowEvent, SnowplowEventContext
from lib.billing_events import BillingEvent, ExecutionEnvironment
from lib.context.llm_operations import llm_operations
from lib.feature_flags.context import current_feature_flag_context
from lib.usage_quota import InsufficientCredits


@pytest.fixture(name="fast_api_router", scope="class")
def fast_api_router_fixture():
    return api_router


@pytest.fixture(name="auth_user")
def auth_user_fixture():
    return CloudConnectorUser(
        authenticated=True,
        claims=UserClaims(
            scopes=["complete_code", "generate_code", "amazon_q_integration"],
            subject="1234",
            gitlab_realm="self-managed",
            issuer="issuer",
        ),
    )


@pytest.fixture(name="mock_model_responses")
def mock_model_responses_fixture():
    return False


@pytest.fixture(name="config_values")
def config_values_fixture(mock_model_responses, assets_dir, gcp_location) -> Dict:
    return {
        "custom_models": {
            "enabled": True,
        },
        "mock_model_responses": mock_model_responses,
        "google_cloud_platform": {
            "location": gcp_location,
        },
        "fireworks_api_base_url": "https://api.fireworks.ai/inference/v1",
        "model_keys": {
            "fireworks_provider_api_key": "mock_fireworks_key",
        },
        "self_signed_jwt": {
            "signing_key": open(assets_dir / "keys" / "signing_key.pem").read(),
        },
        "amazon_q": {
            "region": "us-west-2",
        },
    }


@pytest.fixture(name="scopes")
def scopes_fixture():
    return ["complete_code", "generate_code"]


@pytest.fixture(name="gcp_location")
def gcp_location_fixture():
    return "us-central1"


@pytest.fixture(name="mock_post_processor")
def mock_post_processor_fixture():
    with patch("ai_gateway.code_suggestions.completions.PostProcessor.process") as mock:
        mock.return_value = "Post-processed completion response"

        yield mock


@pytest.fixture(name="mock_prompt_ainvoke")
def mock_prompt_ainvoke_fixture():
    """Mock Prompt.ainvoke to return test completions."""

    with patch("ai_gateway.prompts.base.Prompt.ainvoke") as mock:
        mock.return_value = AIMessage(content="whatever")
        yield mock


class TestCodeCompletions:
    def cleanup(self):
        """Ensure Snowplow cache is reset between tests."""
        yield
        Snowplow.reset()

    @pytest.mark.parametrize(
        (
            "prompt_version",
            "mock_suggestions_engine",
            "mock_suggestions_model",
            "mock_suggestions_output_text",
            "expected_response",
            "expect_context",
        ),
        [
            # non-empty suggestions from model
            (
                1,
                "amazon_q",
                "amazon_q",
                "def search",
                {
                    "id": "id",
                    "model": {
                        "engine": "amazon_q",
                        "name": "amazon_q",
                        "lang": "python",
                        "tokens_consumption_metadata": None,
                        "region": "us-central1",
                    },
                    "object": "text_completion",
                    "created": 1695182638,
                    "choices": [
                        {
                            "text": "def search",
                            "index": 0,
                            "finish_reason": "length",
                        }
                    ],
                    "enabled_feature_flags": ["flag_b", "flag_c"],
                },
                False,
            ),
            # prompt version 3
            (
                3,
                "amazon_q",
                "amazon_q",
                "def search",
                {
                    "id": "id",
                    "model": {
                        "engine": "amazon_q",
                        "name": "amazon_q",
                        "lang": "python",
                        "tokens_consumption_metadata": None,
                        "region": "us-central1",
                    },
                    "object": "text_completion",
                    "created": 1695182638,
                    "choices": [
                        {
                            "text": "def search",
                            "index": 0,
                            "finish_reason": "length",
                        }
                    ],
                    "enabled_feature_flags": ["flag_b", "flag_c"],
                },
                False,
            ),
            # codestral
            (
                2,
                "codestral",
                "codestral",
                "def search",
                {
                    "id": "id",
                    "model": {
                        "engine": "codestral",
                        "name": "codestral",
                        "lang": "python",
                        "tokens_consumption_metadata": None,
                        "region": "us-central1",
                    },
                    "object": "text_completion",
                    "created": 1695182638,
                    "choices": [
                        {
                            "text": "def search",
                            "index": 0,
                            "finish_reason": "length",
                        }
                    ],
                    "enabled_feature_flags": ["flag_b", "flag_c"],
                },
                True,
            ),
            # empty suggestions from model
            (
                1,
                "amazon_q",
                "amazon_q",
                "",
                {
                    "id": "id",
                    "model": {
                        "engine": "amazon_q",
                        "name": "amazon_q",
                        "lang": "python",
                        "tokens_consumption_metadata": None,
                        "region": "us-central1",
                    },
                    "object": "text_completion",
                    "created": 1695182638,
                    "choices": [],
                    "enabled_feature_flags": ["flag_b", "flag_c"],
                },
                False,
            ),
        ],
    )
    def test_successful_response(
        self,
        prompt_version: int,
        mock_suggestions_engine: str,
        mock_suggestions_model: str,
        mock_client: TestClient,
        mock_completions: Mock,
        expected_response: dict,
        expect_context: bool,
    ):
        current_file = {
            "file_name": "main.py",
            "content_above_cursor": "# Create a fast binary search\n",
            "content_below_cursor": "\n",
        }
        data = {
            "prompt_version": prompt_version,
            "project_path": "gitlab-org/gitlab",
            "project_id": 278964,
            "model_provider": mock_suggestions_engine,
            "model_name": mock_suggestions_model,
            "current_file": current_file,
            "context": [
                {"content": "test context", "name": "test", "type": "function"}
            ],
        }

        code_completions_kwargs: dict[str, Any] = (
            {"code_context": ["test context"]} if expect_context else {}
        )
        if prompt_version == 2:
            data.update(
                {
                    "prompt": current_file["content_above_cursor"],
                }
            )

        if prompt_version == 3 and mock_suggestions_engine == "mistral":
            raw_prompt = [
                {
                    "role": "system",
                    "content": "You are a code completion tool that performs Fill-in-the-middle. ",
                },
                {
                    "role": "user",
                    "content": "<SUFFIX>\n// write a function to find the max\n</SUFFIX>\n<PREFIX>\n\n\treturn min\n}\n</PREFIX>')]",
                },
            ]
            data.update({"prompt": raw_prompt})

            raw_prompt_args = [
                Message(role=Role(prompt["role"]), content=prompt["content"])
                for prompt in raw_prompt
            ]
            code_completions_kwargs.update({"raw_prompt": raw_prompt_args})

        current_feature_flag_context.set({"flag_b", "flag_c"})

        response = mock_client.post(
            "/completions",
            headers={
                "Authorization": "Bearer 12345",
                "X-Gitlab-Authentication-Type": "oidc",
                "X-GitLab-Instance-Id": "1234",
                "X-GitLab-Realm": "self-managed",
            },
            json=data,
        )

        assert response.status_code == 200

        body = response.json()

        assert body["choices"] == expected_response["choices"]
        assert body["model"] == expected_response["model"]
        assert set(body["metadata"]["enabled_feature_flags"]) == set(
            expected_response["enabled_feature_flags"]
        )

        mock_completions.assert_called_with(
            prefix=current_file["content_above_cursor"],
            suffix=current_file["content_below_cursor"],
            file_name=current_file["file_name"],
            editor_lang=current_file.get("language_identifier", None),
            stream=False,
            user=ANY,  # Added user parameter for billing event tracking
            **code_completions_kwargs,
        )

    @pytest.mark.usefixtures("mock_completions")
    @pytest.mark.parametrize("prompt_version", [1])
    def test_request_latency(
        self,
        prompt_version: int,
        mock_client: TestClient,
    ):
        current_file = {
            "file_name": "main.py",
            "content_above_cursor": "# Create a fast binary search\n",
            "content_below_cursor": "\n",
        }
        data = {
            "prompt_version": prompt_version,
            "project_path": "gitlab-org/gitlab",
            "project_id": 278964,
            "model_provider": "litellm",
            "current_file": current_file,
            "model_name": "mistral",
        }

        code_completions_kwargs = {}
        if prompt_version == 2:
            data.update(
                {
                    "prompt": current_file["content_above_cursor"],
                }
            )
            code_completions_kwargs.update(
                {"raw_prompt": current_file["content_above_cursor"]}
            )

        def get_request_duration(cap_logs):
            event = 'testclient:50000 - "POST /completions HTTP/1.1" 200'
            entry = next(entry for entry in cap_logs if entry["event"] == event)

            return entry["duration_request"]

        # get valid duration
        with capture_logs() as cap_logs:
            response = mock_client.post(
                "/completions",
                headers={
                    "Authorization": "Bearer 12345",
                    "X-Gitlab-Authentication-Type": "oidc",
                    "X-Gitlab-Rails-Send-Start": str(time.time() - 1),
                    "X-GitLab-Instance-Id": "1234",
                    "X-GitLab-Realm": "self-managed",
                },
                json=data,
            )
            assert response.status_code == 200
            assert get_request_duration(cap_logs) >= 1

        # -1 in duration_request indicates invalid X-Gitlab-Rails-Send-Start header
        with capture_logs() as cap_logs:
            response = mock_client.post(
                "/completions",
                headers={
                    "Authorization": "Bearer 12345",
                    "X-Gitlab-Authentication-Type": "oidc",
                    "X-Gitlab-Rails-Send-Start": "invalid epoch time",
                    "X-GitLab-Instance-Id": "1234",
                    "X-GitLab-Realm": "self-managed",
                },
                json=data,
            )
            assert response.status_code == 200
            assert get_request_duration(cap_logs) == -1

        # -1 in duration_request indicates missing X-Gitlab-Rails-Send-Start header
        with capture_logs() as cap_logs:
            response = mock_client.post(
                "/completions",
                headers={
                    "Authorization": "Bearer 12345",
                    "X-Gitlab-Authentication-Type": "oidc",
                    "X-GitLab-Instance-Id": "1234",
                    "X-GitLab-Realm": "self-managed",
                },
                json=data,
            )
            assert response.status_code == 200
            assert get_request_duration(cap_logs) == -1

    @pytest.mark.parametrize(
        (
            "prompt_version",
            "prompt",
            "context",
            "model_provider",
            "model_name",
            "model_endpoint",
            "model_api_key",
            "model_identifier",
            "want_litellm_called",
            "want_prompt_called",
            "want_amazon_q_called",
            "want_status",
            "want_choices",
        ),
        [
            # test litellm completions
            (
                2,
                "foo",
                [],
                "litellm",
                "codegemma",
                "http://localhost:4000/",
                "api-key",
                None,
                False,
                True,
                False,
                200,
                [
                    {
                        "text": "test completion",
                        "index": 0,
                        "finish_reason": "length",
                    }
                ],
            ),
            (
                2,
                "foo",
                [],
                "litellm",
                "codegemma",
                "http://localhost:4000/",
                "api-key",
                "provider/codegemma_2b",
                False,
                True,
                False,
                200,
                [
                    {
                        "text": "test completion",
                        "index": 0,
                        "finish_reason": "length",
                    }
                ],
            ),
            (
                2,
                "",
                [],
                "litellm",
                "codegemma",
                "http://localhost:4000/",
                "api-key",
                None,
                False,
                True,
                False,
                200,
                [
                    {
                        "text": "test completion",
                        "index": 0,
                        "finish_reason": "length",
                    }
                ],
            ),
            (
                2,
                None,
                [],
                "litellm",
                "codegemma",
                "http://localhost:4000/",
                "api-key",
                None,
                False,
                True,
                False,
                200,
                [
                    {
                        "text": "test completion",
                        "index": 0,
                        "finish_reason": "length",
                    }
                ],
            ),
            (
                2,
                "foo",
                [],
                "codestral",
                "codestral",
                "http://localhost:4000/",
                "api-key",
                None,
                False,
                True,
                False,
                200,
                [
                    {
                        "text": "test completion",
                        "index": 0,
                        "finish_reason": "length",
                    }
                ],
            ),
            (
                2,
                "foo",
                [],
                "fireworks_ai",
                "qwen2p5-coder-7b",
                "https://fireworks.endpoint",
                "api-key",
                None,
                False,
                True,
                False,
                200,
                [
                    {
                        "text": "test completion",
                        "index": 0,
                        "finish_reason": "length",
                    }
                ],
            ),
            (
                2,
                "foo",
                [
                    {
                        "type": "file",
                        "name": "other.py",
                        "content": "import numpy as np",
                    },
                    {
                        "type": "file",
                        "name": "bar.py",
                        "content": "from typing import Any",
                    },
                ],
                "fireworks_ai",
                "qwen2p5-coder-7b",
                "https://fireworks.endpoint",
                "api-key",
                None,
                False,
                True,
                False,
                200,
                [
                    {
                        "text": "test completion",
                        "index": 0,
                        "finish_reason": "length",
                    }
                ],
            ),
            (
                2,
                "foo",
                [],
                "fireworks_ai",
                "codestral-2501",
                "https://fireworks.endpoint",
                "api-key",
                None,
                False,
                True,
                False,
                200,
                [
                    {
                        "text": "test completion",
                        "index": 0,
                        "finish_reason": "length",
                    }
                ],
            ),
            (
                2,
                "foo",
                [],
                "fireworks_ai",
                "codestral-2508",
                "https://fireworks.endpoint",
                "api-key",
                None,
                False,
                True,
                False,
                200,
                [
                    {
                        "text": "test completion",
                        "index": 0,
                        "finish_reason": "length",
                    }
                ],
            ),
            (
                2,
                "foo",
                [
                    {
                        "type": "file",
                        "name": "other.py",
                        "content": "import numpy as np",
                    },
                    {
                        "type": "file",
                        "name": "bar.py",
                        "content": "from typing import Any",
                    },
                ],
                "fireworks_ai",
                "codestral-2501",
                "https://fireworks.endpoint",
                "api-key",
                None,
                False,
                True,
                False,
                200,
                [
                    {
                        "text": "test completion",
                        "index": 0,
                        "finish_reason": "length",
                    }
                ],
            ),
            (
                2,
                None,
                [],
                "amazon_q",
                "amazon_q",
                None,
                None,
                None,
                False,
                False,
                True,
                200,
                [
                    {
                        "text": "test completion",
                        "index": 0,
                        "finish_reason": "length",
                    }
                ],
            ),
            (
                1,
                None,
                [],
                "vertex-ai",
                "codestral-2508",
                None,
                None,
                None,
                False,
                True,
                False,
                200,
                [
                    {
                        "text": "test completion",
                        "index": 0,
                        "finish_reason": "length",
                    }
                ],
            ),
            (
                2,
                None,
                [],
                "vertex-ai",
                "codestral-2508",
                None,
                None,
                None,
                False,
                True,
                False,
                200,
                [
                    {
                        "text": "test completion",
                        "index": 0,
                        "finish_reason": "length",
                    }
                ],
            ),
            (
                1,
                "foo",
                [],
                "codestral",
                "codestral",
                "http://localhost:4000/",
                "api-key",
                None,
                False,
                True,
                False,
                200,
                [
                    {
                        "text": "test completion",
                        "index": 0,
                        "finish_reason": "length",
                    }
                ],
            ),
            (
                2,
                "foo",
                [],
                "gitlab",
                "codestral_2508_vertex",
                None,
                None,
                None,
                False,
                True,
                False,
                200,
                [
                    {
                        "text": "test completion",
                        "index": 0,
                        "finish_reason": "length",
                    }
                ],
            ),
            (
                2,
                "foo",
                [],
                "gitlab",
                "codestral_2501_fireworks",
                None,
                None,
                None,
                False,
                True,
                False,
                200,
                [
                    {
                        "text": "test completion",
                        "index": 0,
                        "finish_reason": "length",
                    }
                ],
            ),
            (
                2,
                "foo",
                [],
                "gitlab",
                "claude_sonnet_4_5_20250929",
                None,
                None,
                None,
                False,
                True,
                False,
                200,
                [
                    {
                        "text": "test completion",
                        "index": 0,
                        "finish_reason": "length",
                    }
                ],
            ),
        ],
    )
    @pytest.mark.usefixtures("mock_config")
    def test_non_stream_response(  # ruff: ignore[PLR0913, PLR0917]
        self,
        mock_client,
        mock_llm_text: Mock,
        mock_agent_model: Mock,
        mock_amazon_q_model: Mock,
        mock_track_internal_event: Mock,
        prompt_version,
        prompt,
        context,
        model_provider,
        model_name,
        model_endpoint,
        model_api_key,
        model_identifier,
        want_litellm_called,
        want_prompt_called,
        want_amazon_q_called,
        want_status,
        want_choices,
    ):
        response = mock_client.post(
            "/code/completions",
            headers={
                "Authorization": "Bearer 12345",
                "X-Gitlab-Authentication-Type": "oidc",
                "X-GitLab-Instance-Id": "1234",
                "X-GitLab-Realm": "self-managed",
                "X-GitLab-Global-User-Id": "1234",
            },
            json={
                "prompt_version": prompt_version,
                "project_path": "gitlab-org/gitlab",
                "project_id": 278964,
                "current_file": {
                    "file_name": "main.py",
                    "content_above_cursor": "foo",
                    "content_below_cursor": "\n",
                },
                "prompt": prompt,
                "context": context,
                "model_provider": model_provider,
                "model_name": model_name,
                "model_endpoint": model_endpoint,
                "model_api_key": model_api_key,
                "model_identifier": model_identifier,
            },
        )

        assert response.status_code == want_status
        assert mock_llm_text.called == want_litellm_called
        assert mock_agent_model.called == want_prompt_called
        assert mock_amazon_q_model.called == want_amazon_q_called

        if want_status == 200:
            body = response.json()
            assert body["choices"] == want_choices

        if model_provider in ("codestral", "litellm"):
            mock_track_internal_event.assert_called_with(
                "request_complete_code", category="ai_gateway.api.v2.code.completions"
            )

        if model_provider == "amazon_q":
            mock_track_internal_event.assert_called_once_with(
                "request_amazon_q_integration_complete_code",
                category="ai_gateway.api.v2.code.completions",
            )

    @pytest.mark.parametrize(
        (
            "expected_response",
            "provider",
            "model",
            "extra_args",
            "context",
        ),
        [
            (
                "def search",
                "litellm",
                None,
                {},
                [],
            ),
            (
                "def search",
                "litellm",
                "codestral",
                {},
                [],
            ),
            (
                "def search",
                "vertex-ai",
                "codestral-2508",
                {
                    "temperature": 0.7,
                    "max_output_tokens": 64,
                    "context_max_percent": 0.3,
                },
                [],
            ),
            (
                "def search",
                "vertex-ai",
                "codestral-2508",
                {
                    "temperature": 0.7,
                    "max_output_tokens": 64,
                    "context_max_percent": 0.3,
                },
                [{"name": "test", "type": "file", "content": "some context"}],
            ),
        ],
    )
    def test_successful_stream_response(
        self,
        mock_client: TestClient,
        mock_completions_stream: Mock,
        expected_response: str,
        provider: str,
        extra_args: dict,
        context: list,
        model: str | None,
    ):
        current_file = {
            "file_name": "main.py",
            "content_above_cursor": "# Create a fast binary search\n",
            "content_below_cursor": "\n",
        }
        data = {
            "prompt_version": 1,
            "project_path": "gitlab-org/gitlab",
            "project_id": 278964,
            "model_provider": provider,
            "current_file": current_file,
            "stream": True,
            "context": context,
            "model_name": "mistral",
        }
        if model:
            data["model_name"] = model

        response = mock_client.post(
            "/completions",
            headers={
                "Authorization": "Bearer 12345",
                "X-Gitlab-Authentication-Type": "oidc",
                "X-GitLab-Instance-Id": "1234",
                "X-GitLab-Realm": "self-managed",
            },
            json=data,
        )

        assert response.status_code == 200
        assert response.text == expected_response
        assert response.headers["content-type"] == "text/event-stream; charset=utf-8"

        completions_args: dict[str, Any] = {
            "prefix": current_file["content_above_cursor"],
            "suffix": current_file["content_below_cursor"],
            "file_name": current_file["file_name"],
            "editor_lang": current_file.get("language_identifier", None),
            "stream": True,
            "user": ANY,  # Added user parameter for billing event tracking
        }

        if context:
            completions_args["code_context"] = [c["content"] for c in context]

        completions_args.update(extra_args)

        mock_completions_stream.assert_called_with(**completions_args)

    @pytest.mark.parametrize(
        (
            "auth_user",
            "telemetry",
            "current_file",
            "request_headers",
            "expected_language",
        ),
        [
            (
                CloudConnectorUser(
                    authenticated=True,
                    claims=UserClaims(
                        scopes=["complete_code"],
                        subject="1234",
                        gitlab_realm="self-managed",
                        issuer="gitlab-ai-gateway",
                    ),
                ),
                [
                    {
                        "model_engine": "vertex",
                        "model_name": "codestral-2508",
                        "requests": 1,
                        "accepts": 1,
                        "errors": 0,
                        "lang": None,
                    }
                ],
                {
                    "file_name": "main.py",
                    "content_above_cursor": "# Create a fast binary search\n",
                    "content_below_cursor": "\n",
                },
                {
                    "User-Agent": "vs-code",
                    "X-Gitlab-Instance-Id": "1234",
                    "X-Gitlab-Global-User-Id": "1234",
                    "X-Gitlab-Host-Name": "gitlab.com",
                    "X-Gitlab-Saas-Duo-Pro-Namespace-Ids": "4,5,6",
                    "X-Gitlab-Realm": "self-managed",
                },
                "python",
            )
        ],
    )
    @pytest.mark.usefixtures("mock_completions", "auth_user")
    def test_snowplow_tracking(
        self,
        mock_client: TestClient,
        mock_ai_gateway_container: containers.Container,
        telemetry: List[Dict[str, Union[str, int, None]]],
        current_file: Dict[str, str],
        expected_language: str,
        request_headers: Dict[str, str],
    ):
        expected_event = SnowplowEvent(
            context=SnowplowEventContext(
                prefix_length=len(current_file.get("content_above_cursor", "")),
                suffix_length=len(current_file.get("content_below_cursor", "")),
                language=expected_language,
                gitlab_realm=request_headers.get("X-Gitlab-Realm", ""),
                is_direct_connection=True,
                suggestion_source="network",
                region="us-central1",
                gitlab_instance_id=request_headers.get("X-Gitlab-Instance-Id", ""),
                gitlab_global_user_id=request_headers.get(
                    "X-Gitlab-Global-User-Id", ""
                ),
                gitlab_host_name=request_headers.get("X-Gitlab-Host-Name", ""),
                gitlab_saas_duo_pro_namespace_ids=list(
                    map(
                        int,
                        CommaSeparatedStrings(
                            request_headers.get(
                                "X-Gitlab-Saas-Duo-Pro-Namespace-Ids", ""
                            )
                        ),
                    )
                ),
            )
        )

        snowplow_instrumentator_mock = Mock(spec=SnowplowInstrumentator)

        snowplow_container_mock = Mock(spec=ContainerTracking)
        snowplow_container_mock.instrumentator = Mock(
            return_value=snowplow_instrumentator_mock
        )

        with patch.object(
            mock_ai_gateway_container, "snowplow", snowplow_container_mock
        ):
            mock_client.post(
                "/completions",
                headers={
                    "Authorization": "Bearer 12345",
                    "X-Gitlab-Authentication-Type": "oidc",
                    "X-GitLab-Instance-Id": "1234",
                    "X-GitLab-Realm": "self-managed",
                    **request_headers,
                },
                json={
                    "prompt_version": 1,
                    "project_path": "gitlab-org/gitlab",
                    "project_id": 278964,
                    "current_file": current_file,
                    "telemetry": telemetry,
                    "choices_count": 1,
                },
            )

        snowplow_instrumentator_mock.watch.assert_called_once()
        args = snowplow_instrumentator_mock.watch.call_args[0]
        assert len(args) == 1
        assert args[0] == expected_event

    @pytest.mark.parametrize(
        ("auth_user", "extra_headers", "expected_status_code"),
        [
            (
                CloudConnectorUser(
                    authenticated=True,
                    claims=UserClaims(
                        scopes=["complete_code"],
                        subject="1234",
                        gitlab_realm="self-managed",
                    ),
                ),
                {"X-GitLab-Instance-Id": "1234"},
                200,
            ),
            (
                CloudConnectorUser(
                    authenticated=True,
                    claims=UserClaims(
                        scopes=["complete_code"],
                        subject="1234",
                        gitlab_realm="self-managed",
                        issuer="gitlab-ai-gateway",
                    ),
                ),
                {"X-Gitlab-Global-User-Id": "1234"},
                200,
            ),
        ],
    )
    @pytest.mark.usefixtures("mock_completions", "auth_user")
    def test_successful_response_with_correct_issuers(
        self,
        mock_client: TestClient,
        extra_headers: Dict[str, str],
        expected_status_code: int,
    ):
        current_file = {
            "file_name": "main.py",
            "content_above_cursor": "# Create a fast binary search\n",
            "content_below_cursor": "\n",
        }
        data = {
            "prompt_version": 1,
            "project_path": "gitlab-org/gitlab",
            "project_id": 278964,
            "model_provider": "gitlab",
            "current_file": current_file,
            "model_name": "claude_sonnet_4_5_20250929",
        }

        response = mock_client.post(
            "/completions",
            headers={
                "Authorization": "Bearer 12345",
                "X-Gitlab-Authentication-Type": "oidc",
                "X-GitLab-Realm": "self-managed",
            }
            | extra_headers,
            json=data,
        )

        assert response.status_code == expected_status_code

    @pytest.mark.parametrize("mock_model_responses", [True])
    @pytest.mark.parametrize(
        "model_details",
        [{"model_provider": "vertex-ai", "model_name": "codestral-2508"}],
    )
    def test_vertex_codestral(
        self,
        mock_client: Mock,
        mock_prompt_ainvoke: Mock,
        mock_post_processor: Mock,
        model_details: Dict[str, str],
    ):
        params = {
            "prompt_version": 2,
            "project_path": "gitlab-org/gitlab",
            "project_id": 278964,
            "current_file": {
                "file_name": "main.py",
                "content_above_cursor": "foo",
                "content_below_cursor": "\n",
            },
        }

        params.update(model_details)

        response = self._send_code_completions_request(mock_client, params)

        assert response.status_code == 200
        assert mock_prompt_ainvoke.called, "Should use prompt registry execution"

        mock_post_processor.assert_called_with(
            "whatever",
            score=10**5,
            max_output_tokens_used=False,
            model_name="Codestral 22B Code Completions",
        )

        result = response.json()
        assert result["model"]["engine"] == "vertex-ai"
        assert "codestral" in result["model"]["name"]

        assert result["choices"][0]["text"] == "Post-processed completion response"

    @pytest.mark.parametrize("mock_model_responses", [True])
    @pytest.mark.parametrize(
        "model_details",
        [
            {},
            {"model_provider": "gitlab"},
            {"model_provider": "fireworks_ai", "model_name": "codestral-2508"},
        ],
    )
    @pytest.mark.parametrize(
        ("default_identifier", "expected_engine"),
        [
            ("codestral_2508_vertex", "vertex-ai"),
            ("codestral_2508_fireworks", "fireworks_ai"),
        ],
    )
    def test_gitlab_default_uses_default_models(
        self,
        mock_client: Mock,
        mock_prompt_ainvoke: Mock,
        mock_post_processor: Mock,
        model_details: Dict[str, str],
        default_identifier: str,
        expected_engine: str,
    ):
        params = {
            "prompt_version": 2,
            "project_path": "gitlab-org/gitlab",
            "project_id": 278964,
            "current_file": {
                "file_name": "main.py",
                "content_above_cursor": "foo",
                "content_below_cursor": "\n",
            },
        }
        params.update(model_details)
        default_model = ModelSelectionConfig.instance().get_model(default_identifier)

        with patch(
            "ai_gateway.model_selection.ModelSelectionConfig.get_model_for_feature",
            return_value=default_model,
        ) as mock_get_model_for_feature:
            response = self._send_code_completions_request(mock_client, params)

        assert response.status_code == 200
        mock_get_model_for_feature.assert_called_with("code_completions")
        assert mock_prompt_ainvoke.called
        assert response.json()["model"]["engine"] == expected_engine

    @pytest.mark.parametrize("mock_model_responses", [True])
    @pytest.mark.parametrize(
        ("model_details", "expected_provider", "expected_name"),
        [
            ({}, None, None),
            # The handler replaces the "gitlab" provider with the resolved one, which must not reach the log
            ({"model_provider": "gitlab"}, "gitlab", None),
            (
                {"model_provider": "vertex-ai", "model_name": "codestral-2508"},
                "vertex-ai",
                "codestral-2508",
            ),
        ],
        ids=["nothing requested", "gitlab default", "explicit model"],
    )
    @pytest.mark.usefixtures("mock_prompt_ainvoke", "mock_post_processor")
    def test_requested_model_in_access_log(
        self,
        mock_client: Mock,
        model_details: Dict[str, str],
        expected_provider: Optional[str],
        expected_name: Optional[str],
    ):
        params = {
            "prompt_version": 2,
            "project_path": "gitlab-org/gitlab",
            "project_id": 278964,
            "current_file": {
                "file_name": "main.py",
                "content_above_cursor": "foo",
                "content_below_cursor": "\n",
            },
        }
        params.update(model_details)

        with capture_logs() as cap_logs:
            response = self._send_code_completions_request(mock_client, params)

        assert response.status_code == 200
        [access_log] = [log for log in cap_logs if log.get("method") == "POST"]
        assert access_log["meta.requested_model_provider"] == expected_provider
        assert access_log["meta.requested_model_name"] == expected_name

    @pytest.mark.parametrize("mock_model_responses", [True])
    @pytest.mark.parametrize(
        ("model_details", "expected_fallback_calls"),
        [
            ({"model_provider": "fireworks_ai", "model_name": "codestral-2508"}, 1),
            ({}, 1),
            ({"model_provider": "gitlab", "model_name": "codestral_2508_fireworks"}, 0),
        ],
    )
    def test_rate_limit_fallback_is_wired_for_the_gitlab_default_only(
        self,
        mock_client: Mock,
        mock_prompt_ainvoke: Mock,
        mock_post_processor: Mock,
        model_details: Dict[str, str],
        expected_fallback_calls: int,
    ):
        params = {
            "prompt_version": 2,
            "project_path": "gitlab-org/gitlab",
            "project_id": 278964,
            "current_file": {
                "file_name": "main.py",
                "content_above_cursor": "foo",
                "content_below_cursor": "\n",
            },
        }
        params.update(model_details)

        with patch(
            "ai_gateway.api.v2.code.completions.build_rate_limit_fallback",
            return_value=None,
        ) as mock_build:
            response = self._send_code_completions_request(mock_client, params)

        assert response.status_code == 200
        assert mock_prompt_ainvoke.called
        assert mock_build.call_count == expected_fallback_calls

    @pytest.mark.parametrize("mock_model_responses", [True])
    @pytest.mark.parametrize(
        "allow_llm_cache",
        ["true", "false"],
    )
    def test_fireworks_codestral_with_prompt(
        self, allow_llm_cache: str, mock_prompt_ainvoke: Mock, mock_client: Mock
    ):
        params = {
            "project_path": "gitlab-org/gitlab-shell",
            "project_id": 278964,
            "current_file": {
                "file_name": "main.py",
                "content_above_cursor": "foo",
                "content_below_cursor": "\n",
            },
            "model_provider": "fireworks_ai",
            "model_name": "codestral-2501",
            "stream": False,
            "choices_count": 1,
            "prompt_version": 1,
            "prompt_cache_max_len": 0,
        }

        response = self._send_code_completions_request(
            mock_client, params, allow_llm_cache
        )

        assert mock_prompt_ainvoke.called, "Should use prompt registry execution"
        assert response.status_code == 200

        body = response.json()
        assert body["model"]["engine"] == "fireworks_ai"
        assert "codestral" in body["model"]["name"]

    @pytest.mark.parametrize("mock_model_responses", [True])
    @pytest.mark.parametrize(
        (
            "gitlab_model_identifier",
            "expected_model_name",
            "expected_model_engine",
            "expect_post_processed",
        ),
        [
            (
                "codestral_2508_vertex",
                "codestral_2508_vertex",
                "vertex-ai",
                True,
            ),
            (
                "codestral_2501_fireworks",
                "codestral_2501_fireworks",
                "fireworks_ai",
                True,
            ),
            (
                "claude_sonnet_4_5_20250929",
                "claude_sonnet_4_5_20250929_bedrock",
                "anthropic",
                False,
            ),
            (
                "claude_sonnet_4_5_20250929_vertex",
                "claude_sonnet_4_5_20250929_bedrock",
                "anthropic",
                False,
            ),
        ],
    )
    @pytest.mark.usefixtures("mock_post_processor")
    def test_gitlab_model_provider_code_completions(
        self,
        mock_client: Mock,
        mock_prompt_ainvoke: Mock,
        gitlab_model_identifier: str,
        expected_model_name: str,
        expected_model_engine: str,
        expect_post_processed: bool,
    ):
        """Test code completions with gitlab model provider and different underlying providers."""
        params = {
            "prompt_version": 2,
            "project_path": "gitlab-org/gitlab",
            "project_id": 278964,
            "current_file": {
                "file_name": "main.py",
                "content_above_cursor": "foo",
                "content_below_cursor": "\n",
            },
            "model_provider": "gitlab",
            "model_name": gitlab_model_identifier,
        }

        response = self._send_code_completions_request(mock_client, params)

        assert response.status_code == 200
        assert mock_prompt_ainvoke.called, "Should use prompt registry execution"

        body = response.json()
        assert body["model"]["engine"] == expected_model_engine
        assert body["model"]["name"] == expected_model_name
        assert (
            body["choices"][0]["text"] == "Post-processed completion response"
        ) == expect_post_processed

    # Only Sonnet 4.5 is checked end to end: request validation rejects
    # `claude-sonnet-4-20250514` for the anthropic provider before routing.
    @pytest.mark.parametrize("mock_model_responses", [True])
    @pytest.mark.usefixtures("mock_post_processor")
    def test_legacy_anthropic_model_name_routes_to_bedrock_sonnet_4_5(
        self,
        mock_client: Mock,
        mock_prompt_ainvoke: Mock,
    ):
        params = {
            "prompt_version": 1,
            "project_path": "gitlab-org/gitlab",
            "project_id": 278964,
            "current_file": {
                "file_name": "main.py",
                "content_above_cursor": "foo",
                "content_below_cursor": "\n",
            },
            "model_provider": "anthropic",
            "model_name": "claude-sonnet-4-5-20250929",
        }

        response = self._send_code_completions_request(mock_client, params)

        assert response.status_code == 200
        assert mock_prompt_ainvoke.called, "Should use prompt registry execution"

        body = response.json()
        assert body["model"]["engine"] == "anthropic"
        assert body["model"]["name"] == "claude_sonnet_4_5_20250929_bedrock"

    @pytest.mark.parametrize("mock_model_responses", [True])
    @pytest.mark.parametrize(
        ("model_provider", "model_name", "expect_forwarded"),
        [
            ("vertex-ai", "codestral-2508", False),
            ("gitlab", "codestral_2508_vertex", False),
            ("litellm", "codestral", True),
        ],
    )
    @pytest.mark.usefixtures("mock_prompt_ainvoke")
    def test_client_model_fields_forwarded_only_for_custom_models(
        self,
        mock_client: Mock,
        model_provider: str,
        model_name: str,
        expect_forwarded: bool,
    ):
        params = {
            "prompt_version": 2,
            "current_file": {
                "file_name": "main.py",
                "content_above_cursor": "foo",
                "content_below_cursor": "\n",
            },
            "model_provider": model_provider,
            "model_name": model_name,
            "model_endpoint": "http://localhost:4000/",
            "model_api_key": "api-key",
            "model_identifier": "bedrock/anthropic.claude-3-5-sonnet",
        }

        with patch(
            "ai_gateway.api.v2.code.completions.create_model_metadata",
            # The builder consumes the mapping it gets, so pass it a copy and keep the payload of the route.
            side_effect=lambda data, **kwargs: create_model_metadata(
                dict(data), **kwargs
            ),
        ) as mock_create_model_metadata:
            response = self._send_code_completions_request(mock_client, params)

        assert response.status_code == 200
        data = mock_create_model_metadata.call_args.args[0]
        forwarded = {
            key: data.get(key) for key in ("identifier", "endpoint", "api_key")
        }
        if expect_forwarded:
            assert forwarded == {
                "identifier": "bedrock/anthropic.claude-3-5-sonnet",
                "endpoint": "http://localhost:4000/",
                "api_key": "api-key",
            }
        else:
            assert forwarded == {"identifier": None, "endpoint": None, "api_key": None}

    @pytest.mark.parametrize("mock_model_responses", [True])
    @pytest.mark.parametrize(
        ("model_provider", "model_name", "expect_forwarded"),
        [
            ("vertex-ai", "codestral-2508", False),
            ("gitlab", "codestral_2508_vertex", False),
            ("litellm", "codestral", True),
        ],
    )
    @pytest.mark.usefixtures("mock_prompt_ainvoke")
    def test_model_iam_role_forwarded_only_for_custom_models(
        self,
        mock_client: Mock,
        model_provider: str,
        model_name: str,
        expect_forwarded: bool,
    ):
        iam_role = "arn:aws:iam::123456789012:role/my-bedrock-role"
        params = {
            "prompt_version": 2,
            "current_file": {
                "file_name": "main.py",
                "content_above_cursor": "foo",
                "content_below_cursor": "\n",
            },
            "model_provider": model_provider,
            "model_name": model_name,
            "model_endpoint": "http://localhost:4000/",
            "model_identifier": "bedrock/anthropic.claude-3-5-sonnet",
            "model_iam_role": iam_role,
        }

        with (
            patch("ai_gateway.model_metadata.get_config") as mock_get_config,
            patch(
                "ai_gateway.model_metadata.get_assumed_role_credentials"
            ) as mock_assume_role,
            patch(
                "ai_gateway.api.v2.code.completions.create_model_metadata",
                wraps=create_model_metadata,
            ) as mock_create_model_metadata,
        ):
            mock_get_config.return_value.custom_models.enabled = True
            response = self._send_code_completions_request(mock_client, params)

        assert response.status_code == 200
        data = mock_create_model_metadata.call_args.args[0]
        assert data.get("iam_role") == (iam_role if expect_forwarded else None)
        if expect_forwarded:
            mock_assume_role.assert_called_with(iam_role, external_id="1234")
        else:
            mock_assume_role.assert_not_called()

    @pytest.mark.parametrize("mock_model_responses", [False])
    @pytest.mark.parametrize(
        ("cache_header_value", "expected_using_cache"),
        [
            ("true", "True"),  # Cache enabled
            ("false", "False"),  # Cache disabled
            ("True", "True"),  # Case-insensitive true
            ("FALSE", "False"),  # Case-insensitive false
        ],
    )
    def test_fireworks_prompt_cache_behavior(
        self,
        mock_client: Mock,
        mock_litellm_atext_completion: Mock,
        cache_header_value: str,
        expected_using_cache: str,
    ):
        """Test that X-Gitlab-Model-Prompt-Cache-Enabled affects Fireworks cache control."""
        params = {
            "prompt_version": 2,
            "project_path": "gitlab-org/gitlab",
            "project_id": 278964,
            "current_file": {
                "file_name": "main.py",
                "content_above_cursor": "foo",
                "content_below_cursor": "\n",
            },
            "model_provider": "fireworks_ai",
            "model_name": "codestral-2501",
            "model_endpoint": "http://localhost:4000/",
            "model_api_key": "api-key",
        }

        headers = {
            "Authorization": "Bearer 12345",
            "X-Gitlab-Authentication-Type": "oidc",
            "X-GitLab-Instance-Id": "1234",
            "X-GitLab-Realm": "self-managed",
            "X-Gitlab-Model-Prompt-Cache-Enabled": cache_header_value,
        }

        # Make the request
        response = mock_client.post("/code/completions", headers=headers, json=params)

        assert response.status_code == 200

        mock_litellm_atext_completion.assert_called_once()
        call_kwargs = mock_litellm_atext_completion.call_args.kwargs
        if expected_using_cache == "False":
            assert call_kwargs["prompt_cache_max_len"] == 0
        else:
            assert "prompt_cache_max_len" not in call_kwargs

    @pytest.mark.parametrize("mock_model_responses", [True])
    @pytest.mark.parametrize("gcp_location", ["asia-mock-location"])
    @pytest.mark.parametrize(
        ("model_details", "expected_engine"),
        [
            (
                {"model_provider": "vertex-ai", "model_name": "codestral-2508"},
                "vertex-ai",
            ),
            ({}, "fireworks_ai"),
        ],
    )
    def test_code_completion_in_asia_is_not_forced_to_fireworks(
        self,
        mock_client: Mock,
        mock_prompt_ainvoke: Mock,
        mock_post_processor: Mock,
        model_details: Dict[str, str],
        expected_engine: str,
    ):
        params = {
            "prompt_version": 1,
            "project_path": "gitlab-org/gitlab",
            "project_id": 278964,
            "current_file": {
                "file_name": "main.py",
                "content_above_cursor": "foo",
                "content_below_cursor": "\n",
            },
        }
        params.update(model_details)

        response = self._send_code_completions_request(mock_client, params)

        assert response.status_code == 200
        assert response.json()["model"]["engine"] == expected_engine
        mock_prompt_ainvoke.assert_called_once()

    @pytest.mark.parametrize("mock_model_responses", [False])
    def test_codestral_uses_text_completion_api(
        self,
        mock_client: Mock,
        mock_litellm_acompletion: Mock,
        mock_litellm_atext_completion: Mock,
        mock_post_processor: Mock,
    ):
        params = {
            "prompt_version": 2,
            "project_path": "gitlab-org/gitlab",
            "project_id": 278964,
            "current_file": {
                "file_name": "main.py",
                "content_above_cursor": "foo",
                "content_below_cursor": "\n",
            },
            "model_provider": "vertex-ai",
            "model_name": "codestral-2508",
        }

        response = self._send_code_completions_request(mock_client, params)

        assert response.status_code == 200
        mock_litellm_atext_completion.assert_called()
        mock_litellm_acompletion.assert_not_called()
        mock_post_processor.assert_called()

    @pytest.mark.asyncio
    @capture_validation_errors()
    async def test_completions_with_validation_error(self, mock_client):
        params = {
            "current_file": {
                "file_name": "main.py",
                "content_above_cursor": "foo",
                "language_identifier": "python",
                "content_below_cursor": "}",
            },
            "prompt_version": 2,
            "model_provider": "codestral",
            "model_name": "dummy_model",
        }

        response = self._send_code_completions_request(mock_client, params)

        assert response.status_code == 422

        body = response.json()
        expected_error_message = [
            {
                "ctx": {"error": {}},
                "input": "dummy_model",
                "loc": ["body", 2, "model_name"],
                "msg": "Value error, model dummy_model is not supported by use case code completions and provider codestral",
                "type": "value_error",
            }
        ]

        assert (body["detail"]) == expected_error_message

    @pytest.mark.parametrize("mock_model_responses", [True])
    def test_raises_client_disconnected_when_the_client_leaves(self, mock_client: Mock):
        async def hanging_execute(*_args, **_kwargs):
            await asyncio.sleep(10)

        params = {
            "prompt_version": 2,
            "project_path": "gitlab-org/gitlab",
            "project_id": 278964,
            "current_file": {
                "file_name": "main.py",
                "content_above_cursor": "foo",
                "content_below_cursor": "\n",
            },
            "model_provider": "fireworks_ai",
            "model_name": "codestral-2508",
        }

        with (
            patch(
                "ai_gateway.code_suggestions.CodeCompletions.execute",
                side_effect=hanging_execute,
            ) as execute_mock,
            patch.object(Request, "is_disconnected", AsyncMock(return_value=True)),
            patch(
                "ai_gateway.api.client_disconnect._DISCONNECT_POLL_INTERVAL_SECONDS",
                0.01,
            ),
        ):
            with pytest.raises(ClientDisconnectedError):
                self._send_code_completions_request(mock_client, params)

        execute_mock.assert_called_once()

    def _send_code_completions_request(
        self, mock_client, params, enable_prompt_cache="false"
    ):
        headers = {
            "Authorization": "Bearer 12345",
            "X-Gitlab-Authentication-Type": "oidc",
            "X-GitLab-Instance-Id": "1234",
            "X-GitLab-Realm": "self-managed",
            "X-Gitlab-Model-Prompt-Cache-Enabled": enable_prompt_cache,
        }

        return mock_client.post(
            "/code/completions",
            headers=headers,
            json=params,
        )


class TestGitLabModelProvider:
    """Tests for the GitLab model provider functionality."""

    @staticmethod
    def _make_mock_suggestion(
        engine: str, name: str, text: str = "test completion"
    ) -> Mock:
        """Create a mock CodeSuggestionsOutput with model_metadata pre-configured."""
        mock_suggestion = Mock()
        mock_suggestion.text = text
        mock_suggestion.score = 1.0
        mock_suggestion.lang = "python"
        mock_suggestion.metadata = None

        mock_model_metadata = Mock()
        mock_model_metadata.engine = engine
        mock_model_metadata.name = name
        mock_suggestion.model_metadata = mock_model_metadata

        return mock_suggestion

    @pytest.mark.parametrize(
        (
            "provider",
            "gitlab_identifier",
            "expected_model_name",
            "expected_engine",
            "extra_kwargs",
        ),
        [
            (
                "gitlab",
                "codestral_2501_fireworks",
                "codestral-2501",
                "fireworks_ai",
                {"temperature": 0.7, "max_output_tokens": 48},
            ),
            (
                "gitlab",
                "codestral_2508_vertex",
                "codestral-2508",
                "vertex-ai",
                {
                    "temperature": 0.7,
                    "max_output_tokens": 64,
                    "context_max_percent": 0.3,
                },
            ),
            (
                "gitlab",
                "claude_sonnet_4_5_20250929",
                "claude_sonnet_4_5_20250929",
                "anthropic",
                {},
            ),
        ],
    )
    def test_gitlab_model_provider_with_different_providers(
        self,
        mock_client,
        mock_track_internal_event: Mock,
        provider: str,
        gitlab_identifier: str,
        expected_model_name: str,
        expected_engine: str,
        extra_kwargs: dict,
    ):
        """Test that v2/completions works with 'gitlab' as the model_provider and different underlying providers."""

        test_model = ChatLiteLLMDefinition(
            name="Test Model",
            gitlab_identifier=gitlab_identifier,
            max_context_tokens=200000,
            description="A model description",
            family=["test-family"],
            params=ChatLiteLLMParams(temperature=0.0, max_tokens=4096),
        )

        mock_suggestion = self._make_mock_suggestion(
            engine=expected_engine, name=expected_model_name
        )

        def _mock_build_side_effect(*args, **_kwargs):
            internal_event_client = args[6]

            _track_code_suggestions_event(
                "request_complete_code", internal_event_client
            )

            mock_completions = Mock()
            return (mock_completions, extra_kwargs)

        with (
            patch(
                "ai_gateway.model_selection.ModelSelectionConfig.get_model"
            ) as mock_get_model,
            patch(
                "ai_gateway.api.v2.code.completions._execute_code_completion"
            ) as mock_execute,
            patch(
                "ai_gateway.api.v2.code.completions._build_code_completions",
                side_effect=_mock_build_side_effect,
            ) as mock_build,
        ):
            mock_get_model.return_value = test_model
            mock_execute.return_value = [mock_suggestion]

            response = mock_client.post(
                "/code/completions",
                headers={
                    "Authorization": "Bearer 12345",
                    "X-Gitlab-Authentication-Type": "oidc",
                    "X-GitLab-Instance-Id": "1234",
                    "X-GitLab-Realm": "self-managed",
                },
                json={
                    "prompt_version": 3,
                    "prompt": [{"role": "user", "content": "foo"}],
                    "current_file": {
                        "file_name": "main.py",
                        "content_above_cursor": "def test():",
                        "content_below_cursor": "\n",
                        "language_identifier": "python",
                    },
                    "model_provider": provider,
                    "model_name": gitlab_identifier,
                },
            )

            assert response.status_code == 200
            assert mock_build.called
            build_args, _build_kwargs = mock_build.call_args
            assert build_args[1].model_provider == provider
            assert build_args[1].model_name == gitlab_identifier

            mock_track_internal_event.assert_called_once_with(
                "request_complete_code",
                category="ai_gateway.api.v2.code.completions",
            )

            body = response.json()
            assert body["model"]["engine"] == expected_engine
            assert body["model"]["name"] == expected_model_name
            assert body["choices"][0]["text"] == "test completion"

    @pytest.mark.usefixtures("mock_track_internal_event")
    def test_gitlab_model_provider_without_model_name(self, mock_client):
        """Test that v2/completions works with 'gitlab' as the model_provider when no model name is provided."""

        test_model = ChatLiteLLMDefinition(
            name="Test Model",
            gitlab_identifier="test-model-id",
            max_context_tokens=200000,
            description="A model description",
            params=ChatLiteLLMParams(temperature=0.0, max_tokens=4096),
        )

        mock_suggestion = self._make_mock_suggestion(
            engine="vertex-ai", name="codestral-2508"
        )

        with (
            patch(
                "ai_gateway.model_selection.ModelSelectionConfig.get_model_for_feature"
            ) as mock_get_model,
            patch(
                "ai_gateway.api.v2.code.completions._execute_code_completion"
            ) as mock_execute,
            patch(
                "ai_gateway.api.v2.code.completions._build_code_completions"
            ) as mock_build,
        ):
            mock_get_model.return_value = test_model
            mock_execute.return_value = [mock_suggestion]

            # Mock _build_code_completions to return proper code_completions and kwargs
            mock_completions = Mock()
            mock_build.return_value = (mock_completions, {})

            # Test case when model_identifier is empty
            response = mock_client.post(
                "/code/completions",
                headers={
                    "Authorization": "Bearer 12345",
                    "X-Gitlab-Authentication-Type": "oidc",
                    "X-GitLab-Instance-Id": "1234",
                    "X-GitLab-Realm": "self-managed",
                },
                json={
                    "prompt_version": 3,
                    "prompt": [{"role": "user", "content": "foo"}],
                    "current_file": {
                        "file_name": "main.py",
                        "content_above_cursor": "def test():",
                        "content_below_cursor": "\n",
                    },
                    "model_provider": "gitlab",
                    "model_name": "",
                },
            )

            assert response.status_code == 200
            assert mock_build.called

            body = response.json()
            assert body["model"]["engine"] == "vertex-ai"
            assert body["model"]["name"] == "codestral-2508"
            assert body["choices"][0]["text"] == "test completion"

    @pytest.mark.usefixtures("mock_track_internal_event")
    def test_gitlab_model_provider_with_invalid_model_name(self, mock_client):
        """Test that v2/completions works with 'gitlab' as the model_provider when an invalid model name is provided."""

        test_model = ChatLiteLLMDefinition(
            name="Test Model",
            gitlab_identifier="test-model-id",
            max_context_tokens=200000,
            description="A model description",
            family=["test-family"],
            params=ChatLiteLLMParams(temperature=0.0, max_tokens=4096),
        )

        mock_suggestion = self._make_mock_suggestion(
            engine="vertex-ai", name="codestral-2508"
        )

        with (
            patch(
                "ai_gateway.model_selection.ModelSelectionConfig.get_model_for_feature"
            ) as mock_get_model,
            patch(
                "ai_gateway.api.v2.code.completions._execute_code_completion"
            ) as mock_execute,
        ):
            mock_get_model.return_value = test_model
            mock_execute.return_value = [mock_suggestion]

            response = mock_client.post(
                "/code/completions",
                headers={
                    "Authorization": "Bearer 12345",
                    "X-Gitlab-Authentication-Type": "oidc",
                    "X-GitLab-Instance-Id": "1234",
                    "X-GitLab-Realm": "self-managed",
                },
                json={
                    "prompt_version": 3,
                    "prompt": [{"role": "user", "content": "foo"}],
                    "current_file": {
                        "file_name": "main.py",
                        "content_above_cursor": "def test():",
                        "content_below_cursor": "\n",
                    },
                    "model_provider": "gitlab",
                    "model_name": "invalid-model-name",
                },
            )

            assert response.status_code == 422
            body = response.json()
            expected_error_message = [
                {
                    "ctx": {"error": {}},
                    "input": "invalid-model-name",
                    "loc": ["body", 3, "model_name"],
                    "msg": "Value error, model invalid-model-name is not supported by use case code completions and provider gitlab",
                    "type": "value_error",
                }
            ]

            assert (body["detail"]) == expected_error_message

    @pytest.mark.usefixtures("mock_track_internal_event")
    @pytest.mark.parametrize("mock_model_responses", [True])
    def test_gitlab_model_provider_preserves_gitlab_identifier(
        self,
        mock_client,
    ):
        """Test that gitlab_identifier is preserved when model_provider is gitlab."""

        test_model = ChatLiteLLMDefinition(
            name="Test Model",
            gitlab_identifier="claude_sonnet_4_5_20250929_vertex",
            max_context_tokens=200000,
            description="A model description",
            family=["test-family"],
            provider="Gemini Enterprise Agent Platform",
            params=ChatLiteLLMParams(temperature=0.0, max_tokens=4096),
        )

        mock_suggestion = self._make_mock_suggestion(
            engine="vertex-ai", name="claude-sonnet-4-20250929"
        )

        with (
            patch(
                "ai_gateway.model_selection.ModelSelectionConfig.get_model"
            ) as mock_get_model,
            patch(
                "ai_gateway.api.v2.code.completions._execute_code_completion"
            ) as mock_execute,
        ):
            mock_get_model.return_value = test_model
            mock_execute.return_value = [mock_suggestion]

            response = mock_client.post(
                "/code/completions",
                headers={
                    "Authorization": "Bearer 12345",
                    "X-Gitlab-Authentication-Type": "oidc",
                    "X-GitLab-Instance-Id": "1234",
                    "X-GitLab-Realm": "self-managed",
                },
                json={
                    "prompt_version": 2,
                    "prompt": "foo",
                    "current_file": {
                        "file_name": "main.py",
                        "content_above_cursor": "foo",
                        "content_below_cursor": "\n",
                    },
                    "model_provider": "gitlab",
                    "model_name": "claude_sonnet_4_5_20250929_vertex",
                },
            )

            # Verify the request was successful
            assert response.status_code == 200
            body = response.json()
            assert body["choices"][0]["text"] == "test completion"
            assert body["model"]["engine"] == "vertex-ai"

    @pytest.mark.parametrize("mock_model_responses", [True])
    @pytest.mark.parametrize(
        (
            "gitlab_identifier",
            "provider",
            "params",
        ),
        [
            (
                "codestral_2508_vertex",
                "Gemini Enterprise Agent Platform",
                {"temperature": 0.0, "max_tokens": 4096},
            ),
            (
                "codestral_2501_fireworks",
                "Fireworks",
                {"temperature": 0.0, "max_tokens": 4096, "model": "codestral-2501"},
            ),
            (
                "claude_sonnet_4_5_20250929",
                "Anthropic",
                {"temperature": 0.0, "max_tokens": 4096},
            ),
            ("claude_sonnet_5_5", "Anthropic", {"max_tokens": 4096}),
            (
                "claude_sonnet_5_5_vertex",
                "Gemini Enterprise Agent Platform",
                {"max_tokens": 4096},
            ),
        ],
    )
    def test_gitlab_identifier_preserved_for_different_models(
        self,
        mock_client,
        gitlab_identifier: str,
        provider: str,
        params: dict,
    ):
        """Test that gitlab_identifier is preserved for different model types."""

        test_model = ChatLiteLLMDefinition(
            name="Test Model",
            gitlab_identifier=gitlab_identifier,
            max_context_tokens=200000,
            description="A model description",
            family=["test-family"],
            provider=provider,
            params=ChatLiteLLMParams(**params),
        )

        mock_suggestion = self._make_mock_suggestion(
            engine="test-engine", name="test-model"
        )

        with (
            patch(
                "ai_gateway.model_selection.ModelSelectionConfig.get_model"
            ) as mock_get_model,
            patch(
                "ai_gateway.api.v2.code.completions._execute_code_completion"
            ) as mock_execute,
        ):
            mock_get_model.return_value = test_model
            mock_execute.return_value = [mock_suggestion]

            response = mock_client.post(
                "/code/completions",
                headers={
                    "Authorization": "Bearer 12345",
                    "X-Gitlab-Authentication-Type": "oidc",
                    "X-GitLab-Instance-Id": "1234",
                    "X-GitLab-Realm": "self-managed",
                },
                json={
                    "prompt_version": 2,
                    "prompt": "foo",
                    "current_file": {
                        "file_name": "main.py",
                        "content_above_cursor": "foo",
                        "content_below_cursor": "\n",
                    },
                    "model_provider": "gitlab",
                    "model_name": gitlab_identifier,
                },
            )

            # Verify the request was successful
            assert response.status_code == 200
            body = response.json()
            assert body["choices"][0]["text"] == "test completion"


class TestCodeGenerations:
    def cleanup(self):
        """Ensure Snowplow cache is reset between tests."""
        yield
        Snowplow.reset()

    @pytest.mark.parametrize(
        (
            "prompt_version",
            "prompt_id",
            "prefix",
            "prompt",
            "model_provider",
            "model_name",
            "model_endpoint",
            "model_api_key",
            "mock_output_text",
            "want_vertex_called",
            "want_anthropic_chat_called",
            "want_prompt_prepared_called",
            "want_litellm_called",
            "want_status",
            "want_prompt",
            "want_choices",
            "enabled_feature_flags",
        ),
        [
            (
                1,
                None,
                "foo",
                None,
                "vertex-ai",
                "code-bison@002",
                None,
                None,
                "foo",
                True,
                False,
                False,
                False,
                200,
                None,
                [
                    {
                        "text": "\nfoo",
                        "index": 0,
                        "finish_reason": "length",
                    }
                ],
                ["flag_a", "flag_b"],
            ),  # v1 without prompt - vertex-ai
            (
                1,
                None,
                "foo",
                "bar",
                "vertex-ai",
                "code-bison@002",
                None,
                None,
                "foo",
                True,
                False,
                False,
                False,
                200,
                None,
                [
                    {
                        "text": "\nfoo",
                        "index": 0,
                        "finish_reason": "length",
                    }
                ],
                ["flag_a", "flag_b"],
            ),  # v1 with prompt - vertex-ai
            (
                1,
                None,
                "foo",
                "bar",
                "vertex-ai",
                "code-bison@002",
                None,
                None,
                "foo",
                True,
                False,
                False,
                False,
                200,
                None,
                [
                    {
                        "text": "\nfoo",
                        "index": 0,
                        "finish_reason": "length",
                    }
                ],
                ["flag_a", "flag_b"],
            ),  # v1 with prompt - vertex-ai
            (
                1,
                None,
                "foo",
                "bar",
                "vertex-ai",
                "code-bison@002",
                None,
                None,
                "",
                True,
                False,
                False,
                False,
                200,
                None,
                [],
                ["flag_a", "flag_b"],
            ),  # v1 empty suggestions from model
            (
                2,
                None,
                "foo",
                "bar",
                "vertex-ai",
                "code-bison@002",
                None,
                None,
                "foo",
                True,
                False,
                False,
                False,
                200,
                "bar",
                [
                    {
                        "text": "\nfoo",
                        "index": 0,
                        "finish_reason": "length",
                    }
                ],
                ["flag_a", "flag_b"],
            ),  # v2 with prompt - vertex-ai
            (
                3,
                "",
                "foo",
                [
                    {"role": "system", "content": "foo"},
                    {"role": "user", "content": "bar"},
                ],
                "litellm",
                "mistral",
                "http://localhost:11434/v1",
                "api-key",
                "foo",
                False,
                False,
                True,
                True,
                200,
                [
                    Message(role=Role.SYSTEM, content="foo"),
                    Message(role=Role.USER, content="bar"),
                ],
                [
                    {
                        "text": "\nfoo",
                        "index": 0,
                        "finish_reason": "length",
                    }
                ],
                ["flag_a", "flag_b"],
            ),  # v3 with prompt - litellm
            (
                3,
                "code_suggestions/generations",
                "foo",
                [
                    {"role": "system", "content": "foo"},
                    {"role": "user", "content": "bar"},
                ],
                "litellm",
                "mistral",
                "http://localhost:11434/v1",
                "api-key",
                "foo",
                False,
                False,
                False,
                False,
                200,
                [
                    Message(role=Role.SYSTEM, content="foo"),
                    Message(role=Role.USER, content="bar"),
                ],
                [
                    {
                        "text": "\nfoo",
                        "index": 0,
                        "finish_reason": "length",
                    }
                ],
                ["flag_a", "flag_b"],
            ),
        ],
    )
    def test_non_stream_response(  # ruff: ignore[PLR0913, PLR0917]
        self,
        mock_client,
        mock_code_bison: Mock,
        mock_anthropic_chat: Mock,
        mock_llm_chat: Mock,
        mock_agent_model: Mock,
        mock_with_prompt_prepared: Mock,
        prompt_version,
        prompt_id,
        prefix,
        prompt,
        model_provider,
        model_name,
        model_endpoint,
        model_api_key,
        want_vertex_called,
        want_anthropic_chat_called,
        want_prompt_prepared_called,
        want_litellm_called,
        want_status,
        want_prompt,
        want_choices,
        enabled_feature_flags,
    ):
        current_feature_flag_context.set({"flag_a", "flag_b"})

        response = mock_client.post(
            "/code/generations",
            headers={
                "Authorization": "Bearer 12345",
                "X-Gitlab-Authentication-Type": "oidc",
                "X-GitLab-Instance-Id": "1234",
                "X-GitLab-Realm": "self-managed",
            },
            json={
                "prompt_version": prompt_version,
                "project_path": "gitlab-org/gitlab",
                "project_id": 278964,
                "current_file": {
                    "file_name": "main.py",
                    "content_above_cursor": prefix,
                    "content_below_cursor": "\n",
                },
                "prompt": prompt,
                "model_provider": model_provider,
                "model_name": model_name,
                "model_endpoint": model_endpoint,
                "model_api_key": model_api_key,
                "prompt_id": prompt_id,
            },
        )

        assert response.status_code == want_status
        assert mock_code_bison.called == want_vertex_called
        assert mock_llm_chat.called == want_litellm_called
        assert mock_anthropic_chat.called == want_anthropic_chat_called
        assert mock_agent_model.called == bool(prompt_id)

        if want_prompt_prepared_called:
            mock_with_prompt_prepared.assert_called_with(want_prompt)

        if want_status == 200:
            body = response.json()
            assert body["choices"] == want_choices
            assert set(body["metadata"]["enabled_feature_flags"]) == set(
                enabled_feature_flags
            )

    @pytest.mark.parametrize(
        ("model_details", "expected_provider", "expected_name"),
        [
            ({}, None, None),
            (
                {"model_provider": "vertex-ai", "model_name": "code-bison@002"},
                "vertex-ai",
                "code-bison@002",
            ),
        ],
        ids=["nothing requested", "explicit model"],
    )
    @pytest.mark.usefixtures(
        "mock_code_bison", "mock_anthropic_chat", "mock_llm_chat", "mock_agent_model"
    )
    def test_requested_model_in_access_log(
        self,
        mock_client,
        model_details: Dict[str, str],
        expected_provider: Optional[str],
        expected_name: Optional[str],
    ):
        with capture_logs() as cap_logs:
            response = mock_client.post(
                "/code/generations",
                headers={
                    "Authorization": "Bearer 12345",
                    "X-Gitlab-Authentication-Type": "oidc",
                    "X-GitLab-Instance-Id": "1234",
                    "X-GitLab-Realm": "self-managed",
                },
                json={
                    "prompt_version": 1,
                    "project_path": "gitlab-org/gitlab",
                    "project_id": 278964,
                    "current_file": {
                        "file_name": "main.py",
                        "content_above_cursor": "foo",
                        "content_below_cursor": "\n",
                    },
                    **model_details,
                },
            )

        assert response.status_code == 200
        [access_log] = [log for log in cap_logs if log.get("method") == "POST"]
        assert access_log["meta.requested_model_provider"] == expected_provider
        assert access_log["meta.requested_model_name"] == expected_name

    @pytest.mark.usefixtures("mock_llm_chat")
    def test_billing_event(
        self,
        mock_client,
        mock_send_billing_event,
    ):
        """Verify a generations request results in a billing event reaching the underlying BillingEventsClient with the
        expected payload."""
        synthetic_llm_ops = [
            {
                "model_id": "mistral",
                "model_engine": "anthropic",
                "model_provider": "litellm",
                "model_vendor": "fireworks_ai",
                "token_count": 10,
                "prompt_tokens": 6,
                "completion_tokens": 4,
            }
        ]
        with patch(
            "lib.billing_events.service.get_llm_operations",
            return_value=synthetic_llm_ops,
        ):
            response = mock_client.post(
                "/code/generations",
                headers={
                    "Authorization": "Bearer 12345",
                    "X-Gitlab-Authentication-Type": "oidc",
                    "X-GitLab-Instance-Id": "1234",
                    "X-GitLab-Realm": "self-managed",
                },
                json={
                    "prompt_version": 1,
                    "project_path": "gitlab-org/gitlab",
                    "project_id": 278964,
                    "current_file": {
                        "file_name": "main.py",
                        "content_above_cursor": "foo",
                        "content_below_cursor": "\n",
                    },
                    "model_provider": "litellm",
                    "model_vendor": "fireworks_ai",
                    "model_name": "mistral",
                },
            )

        assert response.status_code == 200

        mock_send_billing_event.assert_called_once_with(
            ANY,
            BillingEvent.CODE_SUGGESTIONS_CODE_GENERATIONS,
            "CodeGenerations",
            unit_of_measure="request",
            quantity=1,
            metadata={
                "feature_qualified_name": "code_suggestions",
                "feature_ai_catalog_item": False,
                "execution_environment": ExecutionEnvironment.CODE_GENERATIONS.value,
                "llm_operations": [
                    {
                        **synthetic_llm_ops[0],
                        "agent_name": None,
                        "cache_read_tokens": 0,
                        "cache_write_tokens": 0,
                        "operation_type": "standard",
                    }
                ],
                "tool_names": [],
                "orbit_called": False,
            },
        )

    @pytest.mark.parametrize("mock_model_responses", [True])
    def test_raises_client_disconnected_when_the_client_leaves(self, mock_client: Mock):
        async def hanging_execute(*_args, **_kwargs):
            await asyncio.sleep(10)

        with (
            patch(
                "ai_gateway.code_suggestions.CodeGenerations.execute",
                side_effect=hanging_execute,
            ) as execute_mock,
            patch.object(Request, "is_disconnected", AsyncMock(return_value=True)),
            patch(
                "ai_gateway.api.client_disconnect._DISCONNECT_POLL_INTERVAL_SECONDS",
                0.01,
            ),
        ):
            with pytest.raises(ClientDisconnectedError):
                self._send_code_generations_request(mock_client)

        execute_mock.assert_called_once()

    @pytest.mark.parametrize(
        "config_values",
        [
            {
                "mock_model_responses": True,
                "feature_flags": {"cancel_on_client_disconnect": False},
            }
        ],
    )
    def test_waits_for_the_model_when_cancel_on_client_disconnect_is_off(
        self, mock_client: Mock
    ):
        async def slower_than_the_poll(*_args, **_kwargs):
            await asyncio.sleep(0.05)
            return self._generations_output()

        disconnected = AsyncMock(return_value=True)

        with (
            patch(
                "ai_gateway.code_suggestions.CodeGenerations.execute",
                side_effect=slower_than_the_poll,
            ),
            patch.object(Request, "is_disconnected", disconnected),
            patch(
                "ai_gateway.api.client_disconnect._DISCONNECT_POLL_INTERVAL_SECONDS",
                0.01,
            ),
        ):
            response = self._send_code_generations_request(mock_client)

        assert response.status_code == 200
        disconnected.assert_not_awaited()

    @pytest.mark.parametrize("mock_model_responses", [True])
    def test_serves_the_request_when_the_client_stays(self, mock_client: Mock):
        with (
            patch(
                "ai_gateway.code_suggestions.CodeGenerations.execute",
                new_callable=AsyncMock,
                return_value=self._generations_output(),
            ) as execute_mock,
            patch.object(Request, "is_disconnected", AsyncMock(return_value=False)),
        ):
            response = self._send_code_generations_request(mock_client)

        assert response.status_code == 200
        assert response.json()["choices"][0]["text"] == "def hello():"
        execute_mock.assert_awaited_once()

    @pytest.mark.parametrize(
        "config_values",
        [
            {
                "mock_model_responses": False,
                "feature_flags": {"cancel_on_client_disconnect": True},
            }
        ],
    )
    def test_bills_streamed_generations_when_the_client_stays(
        self,
        mock_client: Mock,
        mock_send_billing_event,
    ):
        registered_operation = {
            "model_id": "mistral",
            "model_engine": "anthropic",
            "model_provider": "litellm",
            "model_vendor": "fireworks_ai",
            "token_count": 10,
            "prompt_tokens": 6,
            "completion_tokens": 4,
        }

        async def stream_registering_usage(*_args, **_kwargs):
            yield TextGenModelChunk(text="def hello():")
            if (registered := llm_operations.get()) is not None:
                registered.append(registered_operation)

        with (
            patch(
                "ai_gateway.models.litellm.LiteLlmChatModel.generate",
                side_effect=stream_registering_usage,
            ),
            patch.object(Request, "is_disconnected", AsyncMock(return_value=False)),
        ):
            response = mock_client.post(
                "/code/generations",
                headers={
                    "Authorization": "Bearer 12345",
                    "X-Gitlab-Authentication-Type": "oidc",
                    "X-GitLab-Instance-Id": "1234",
                    "X-GitLab-Realm": "self-managed",
                },
                json={
                    "prompt_version": 1,
                    "project_path": "gitlab-org/gitlab",
                    "project_id": 278964,
                    "current_file": {
                        "file_name": "main.py",
                        "content_above_cursor": "foo",
                        "content_below_cursor": "\n",
                    },
                    "model_provider": "litellm",
                    "model_vendor": "fireworks_ai",
                    "model_name": "mistral",
                    "stream": True,
                },
            )

        assert response.status_code == 200
        assert response.text == "def hello():"
        mock_send_billing_event.assert_called_once()
        assert mock_send_billing_event.call_args.kwargs["metadata"][
            "llm_operations"
        ] == [
            {
                **registered_operation,
                "agent_name": None,
                "cache_read_tokens": 0,
                "cache_write_tokens": 0,
                "operation_type": "standard",
            }
        ]

    @staticmethod
    def _generations_output():
        return CodeSuggestionsOutput(
            text="def hello():",
            score=0.1,
            model_metadata=ModelMetadata(name="mock", engine="mock"),
            lang_id=LanguageId.PYTHON,
        )

    @staticmethod
    def _send_code_generations_request(mock_client):
        return mock_client.post(
            "/code/generations",
            headers={
                "Authorization": "Bearer 12345",
                "X-Gitlab-Authentication-Type": "oidc",
                "X-GitLab-Instance-Id": "1234",
                "X-GitLab-Realm": "self-managed",
            },
            json={
                "prompt_version": 1,
                "project_path": "gitlab-org/gitlab",
                "project_id": 278964,
                "current_file": {
                    "file_name": "main.py",
                    "content_above_cursor": "foo",
                    "content_below_cursor": "\n",
                },
                "model_provider": "vertex-ai",
                "model_name": "code-bison@002",
            },
        )


class TestUnauthorizedScopes:
    @pytest.fixture(name="auth_user")
    def auth_user_fixture(self):
        return CloudConnectorUser(
            authenticated=True,
            claims=UserClaims(
                scopes=["unauthorized_scope"],
                subject="1234",
                gitlab_realm="self-managed",
            ),
        )

    @pytest.mark.parametrize(
        ("path", "error_message"),
        [
            ("/completions", "Unauthorized to access code completions"),
            ("/code/generations", "Unauthorized to access code generations"),
        ],
    )
    def test_failed_authorization_scope(self, mock_client, path, error_message):
        response = mock_client.post(
            path,
            headers={
                "Authorization": "Bearer 12345",
                "X-Gitlab-Authentication-Type": "oidc",
                "X-GitLab-Instance-Id": "1234",
                "X-GitLab-Realm": "self-managed",
            },
            json={
                "prompt_version": 1,
                "project_path": "gitlab-org/gitlab",
                "project_id": 278964,
                "current_file": {
                    "file_name": "main.py",
                    "content_above_cursor": "# Create a fast binary search\n",
                    "content_below_cursor": "\n",
                },
            },
        )

        assert response.status_code == status.HTTP_403_FORBIDDEN
        assert response.json() == {"detail": error_message}

    @pytest.mark.parametrize(
        ("path", "model_name"),
        [
            ("/completions", "codestral-2508"),
            ("/code/generations", "code-bison@002"),
        ],
    )
    def test_failed_authorization_logs_requested_model(
        self, mock_client, path: str, model_name: str
    ):
        with capture_logs() as cap_logs:
            response = mock_client.post(
                path,
                headers={
                    "Authorization": "Bearer 12345",
                    "X-Gitlab-Authentication-Type": "oidc",
                    "X-GitLab-Instance-Id": "1234",
                    "X-GitLab-Realm": "self-managed",
                },
                json={
                    "prompt_version": 1,
                    "current_file": {
                        "file_name": "main.py",
                        "content_above_cursor": "foo",
                        "content_below_cursor": "\n",
                    },
                    "model_provider": "vertex-ai",
                    "model_name": model_name,
                },
            )

        assert response.status_code == status.HTTP_403_FORBIDDEN
        [access_log] = [log for log in cap_logs if log.get("method") == "POST"]
        assert access_log["meta.requested_model_provider"] == "vertex-ai"
        assert access_log["meta.requested_model_name"] == model_name


class TestUsageQuotaDenied:
    @pytest.mark.parametrize(
        ("path", "model_name"),
        [
            ("/completions", "codestral-2508"),
            ("/code/generations", "code-bison@002"),
        ],
    )
    def test_denied_request_logs_requested_model(
        self, mock_client, path: str, model_name: str
    ):
        with (
            patch(
                "lib.usage_quota.service.UsageQuotaService.execute",
                new_callable=AsyncMock,
                side_effect=InsufficientCredits(),
            ),
            capture_logs() as cap_logs,
        ):
            response = mock_client.post(
                path,
                headers={
                    "Authorization": "Bearer 12345",
                    "X-Gitlab-Authentication-Type": "oidc",
                    "X-GitLab-Instance-Id": "1234",
                    "X-GitLab-Realm": "self-managed",
                },
                json={
                    "prompt_version": 1,
                    "current_file": {
                        "file_name": "main.py",
                        "content_above_cursor": "foo",
                        "content_below_cursor": "\n",
                    },
                    "model_provider": "vertex-ai",
                    "model_name": model_name,
                },
            )

        # The quota check returns before the handler runs
        assert response.status_code == status.HTTP_402_PAYMENT_REQUIRED
        [access_log] = [log for log in cap_logs if log.get("method") == "POST"]
        assert access_log["meta.requested_model_provider"] == "vertex-ai"
        assert access_log["meta.requested_model_name"] == model_name


class TestUnauthorizedIssuer:
    @pytest.fixture(name="auth_user")
    def auth_user_fixture(self):
        return CloudConnectorUser(
            authenticated=True,
            claims=UserClaims(
                scopes=["complete_code", "generate_code"],
                subject="1234",
                gitlab_realm="self-managed",
                issuer="gitlab-ai-gateway",
            ),
        )

    def test_failed_authorization_scope(self, mock_client):
        response = mock_client.post(
            "/code/generations",
            headers={
                "Authorization": "Bearer 12345",
                "X-Gitlab-Authentication-Type": "oidc",
                "X-Gitlab-Global-User-Id": "1234",
                "X-GitLab-Realm": "self-managed",
            },
            json={
                "prompt_version": 1,
                "project_path": "gitlab-org/gitlab",
                "project_id": 278964,
                "current_file": {
                    "file_name": "main.py",
                    "content_above_cursor": "# Create a fast binary search\n",
                    "content_below_cursor": "\n",
                },
            },
        )

        assert response.status_code == status.HTTP_403_FORBIDDEN
        assert response.json() == {"detail": "Unauthorized to access code generations"}


class TestAmazonQIntegration:
    @pytest.fixture(name="auth_user")
    def auth_user_fixture(self):
        return CloudConnectorUser(
            authenticated=True,
            claims=UserClaims(
                scopes=["amazon_q_integration"],
                subject="1234",
                gitlab_realm="self-managed",
                issuer="gitlab-ai-gateway",
            ),
        )

    @pytest.mark.parametrize(
        ("auth_user", "model_provider", "model_name"),
        [
            (
                CloudConnectorUser(
                    authenticated=True,
                    claims=UserClaims(
                        scopes=["amazon_q_integration"],
                        subject="1234",
                        gitlab_realm="self-managed",
                        issuer="gitlab-ai-gateway",
                    ),
                ),
                "litellm",
                "mistral",
            ),
            (
                CloudConnectorUser(
                    authenticated=True,
                    claims=UserClaims(
                        scopes=["complete_code", "generate_code"],
                        subject="1234",
                        gitlab_realm="self-managed",
                        issuer="gitlab-ai-gateway",
                    ),
                ),
                "amazon_q",
                "amazon_q",
            ),
        ],
    )
    @pytest.mark.usefixtures("auth_user")
    def test_failed_authorization_scope(
        self,
        mock_client,
        model_provider,
        model_name,
    ):
        response = mock_client.post(
            "/code/completions",
            headers={
                "Authorization": "Bearer 12345",
                "X-Gitlab-Authentication-Type": "oidc",
                "X-GitLab-Instance-Id": "1234",
                "X-GitLab-Realm": "self-managed",
                "X-GitLab-Global-User-Id": "1234",
            },
            json={
                "prompt_version": 2,
                "project_path": "gitlab-org/gitlab",
                "project_id": 278964,
                "current_file": {
                    "file_name": "main.py",
                    "content_above_cursor": "foo",
                    "content_below_cursor": "\n",
                },
                "model_provider": model_provider,
                "model_name": model_name,
                "role_arn": "role-arn",
            },
        )

        assert response.status_code == status.HTTP_403_FORBIDDEN
        assert response.json() == {"detail": "Unauthorized to access code completions"}


class TestCustomModelsSSRF:
    @pytest.fixture(name="config_values")
    def config_values_fixture(self, assets_dir):
        return {
            "custom_models": {
                "enabled": False,
            },
            "self_signed_jwt": {
                "signing_key": open(assets_dir / "keys" / "signing_key.pem").read(),
            },
        }

    @pytest.fixture(name="scopes")
    def scopes_fixture(self):
        return ["complete_code", "generate_code"]

    def test_completions_ssrf_model_endpoint_rejected_when_custom_models_disabled(
        self,
        mock_client: TestClient,
    ):
        with pytest.raises(
            ValueError, match="specifying custom models endpoint is disabled"
        ):
            mock_client.post(
                "/code/completions",
                headers={
                    "Authorization": "Bearer 12345",
                    "X-Gitlab-Authentication-Type": "oidc",
                    "X-GitLab-Instance-Id": "1234",
                    "X-GitLab-Realm": "self-managed",
                    "X-GitLab-Global-User-Id": "1234",
                },
                json={
                    "model_provider": "litellm",
                    "model_name": "codestral",
                    "model_endpoint": "http://internal-server.local/ssrf",
                    "model_identifier": "anthropic/codestral",
                    "prompt_version": 1,
                    "current_file": {
                        "file_name": "t.py",
                        "content_above_cursor": "x",
                        "content_below_cursor": "",
                    },
                },
            )


class TestCompletionsIamRoleWithCustomModelsDisabled:
    @pytest.fixture(name="config_values")
    def config_values_fixture(self, assets_dir):
        return {
            "custom_models": {
                "enabled": False,
            },
            "self_signed_jwt": {
                "signing_key": open(assets_dir / "keys" / "signing_key.pem").read(),
            },
        }

    @pytest.fixture(name="scopes")
    def scopes_fixture(self):
        return ["complete_code"]

    @pytest.mark.parametrize("model_provider", ["litellm", "codestral"])
    def test_model_iam_role_rejected(self, mock_client: TestClient, model_provider):
        with patch("ai_gateway.model_metadata.get_config") as mock_get_config:
            mock_get_config.return_value.custom_models.enabled = False
            response = self._post(mock_client, model_provider)

        assert response.status_code == status.HTTP_422_UNPROCESSABLE_CONTENT
        assert response.json() == {
            "detail": "iam_role is only supported when custom models are enabled"
        }

    @staticmethod
    def _post(mock_client: TestClient, model_provider: str):
        return mock_client.post(
            "/code/completions",
            headers={
                "Authorization": "Bearer 12345",
                "X-Gitlab-Authentication-Type": "oidc",
                "X-GitLab-Instance-Id": "1234",
                "X-GitLab-Realm": "self-managed",
                "X-GitLab-Global-User-Id": "1234",
            },
            json={
                "model_provider": model_provider,
                "model_name": "codestral",
                "model_identifier": "bedrock/anthropic.claude-3-5-sonnet",
                "model_iam_role": "arn:aws:iam::123456789012:role/r",
                "prompt_version": 2,
                "current_file": {
                    "file_name": "t.py",
                    "content_above_cursor": "x",
                    "content_below_cursor": "",
                },
            },
        )


@pytest.mark.parametrize(
    "legacy_model_name",
    ["claude-sonnet-4-20250514", "claude-sonnet-4-5-20250929"],
)
def test_legacy_anthropic_completion_names_map_to_bedrock_sonnet_4_5(
    legacy_model_name,
):
    identifier = _get_gitlab_identifier(KindModelProvider.ANTHROPIC, legacy_model_name)

    assert identifier == "claude_sonnet_4_5_20250929_bedrock"


class TestCodeCompletionsLegacyModelBoundary:
    """A legacy ``model_provider`` and ``model_name`` that aren't the GitLab default resolve to a catalog entry without
    a boundary check, and the body carries no ``model_metadata`` for ModelConfigMiddleware to check, so the check in
    ``Prompt.__init__`` is the one that refuses."""

    @pytest.fixture(name="test_client", scope="class")
    def test_client_fixture(self, test_client):
        setup_custom_exception_handlers(test_client.app)
        return test_client

    @pytest.fixture(name="auth_user")
    def auth_user_fixture(self):
        return CloudConnectorUser(
            authenticated=True,
            claims=UserClaims(
                scopes=["complete_code"],
                subject="1234",
                gitlab_realm="self-managed",
                issuer="issuer",
                extra={
                    "gitlab_model_boundary": {
                        "v": 1,
                        "gitlab_hosted_models_allowed": True,
                        "self_hosted_models_allowed": True,
                        "levels": [
                            {
                                "set_by": "acme",
                                "policy_version": 4,
                                "families": ["Codestral"],
                            }
                        ],
                    }
                },
            ),
        )

    @pytest.fixture(name="config_values")
    def config_values_fixture(self) -> Dict:
        return {
            "custom_models": {"enabled": False},
            "mock_model_responses": True,
            "google_cloud_platform": {"location": "us-central1"},
        }

    @pytest.mark.usefixtures("mock_track_internal_event")
    def test_a_blocked_model_is_refused_when_its_prompt_is_built(self, mock_client):
        response = mock_client.post(
            "/code/completions",
            headers={
                "Authorization": "Bearer 12345",
                "X-Gitlab-Authentication-Type": "oidc",
                "X-GitLab-Instance-Id": "1234",
                "X-GitLab-Realm": "self-managed",
            },
            json={
                "prompt_version": 1,
                "project_path": "acme/platform/payments-api",
                "current_file": {
                    "file_name": "app.py",
                    "content_above_cursor": "def add(a, b):\n    ",
                    "content_below_cursor": "",
                },
                "model_provider": "fireworks_ai",
                "model_name": "codestral-2501",
            },
        )

        assert response.status_code == 403, response.text
        body = response.json()
        assert (body["rule"], body["set_by"], body["requested_model"]) == (
            "boundary.family",
            "acme",
            "codestral_2501_fireworks",
        )
