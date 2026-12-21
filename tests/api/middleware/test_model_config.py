import json
from contextlib import suppress
from typing import Any, Optional
from unittest.mock import Mock, patch

import pytest
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient
from gitlab_cloud_connector import CloudConnectorUser, UserClaims
from pydantic import ValidationError
from starlette.middleware import Middleware
from starlette.requests import HTTPConnection
from starlette.types import ASGIApp, Receive, Scope, Send
from starlette_context.middleware import RawContextMiddleware
from structlog.testing import capture_logs

from ai.apps.aigw.server import setup_custom_exception_handlers
from ai_gateway.api.middleware import MiddlewareAuthentication
from ai_gateway.api.middleware.access_log import AccessLogMiddleware
from ai_gateway.api.middleware.model_config import ModelConfigMiddleware
from ai_gateway.api.v1.prompts.invoke import (
    PromptRequest,
    _invoke,
    check_prompt_model_metadata,
)
from ai_gateway.api.v2.code.completions import _build_code_generations
from ai_gateway.config import ConfigModelLimits
from ai_gateway.model_metadata import (
    DEFAULT_MODEL_REF_PREFIX,
    AmazonQModelMetadata,
    ModelMetadata,
)
from ai_gateway.model_selection import (
    ModelBoundaryRefusal,
    ModelSelectionConfig,
    ModelSelectionError,
    UnitPrimitiveConfig,
)
from ai_gateway.model_selection.models import ModelClassProvider
from ai_gateway.models import KindModelProvider
from ai_gateway.prompts.feature_roots import discover_feature_prompts
from ai_gateway.prompts.registry import LocalPromptRegistry
from lib.context import StarletteUser, current_model_metadata_context
from lib.context.model import model_boundary_ctx
from lib.jwt.model_boundary import (
    MODEL_BOUNDARY_CLAIM,
    MODEL_BOUNDARY_HEADER,
    parse_model_boundary,
)
from tests.prompts.prompt_dirs import FEATURE_SETTINGS_THAT_RAILS_SENDS


@pytest.fixture(name="model_metadata_context")
def model_metadata_context_fixture():
    current_model_metadata_context.set(None)
    yield current_model_metadata_context


@pytest.fixture(name="middleware_test_client")
def middleware_test_client_fixture(model_metadata_context):
    app = FastAPI(
        middleware=[
            Middleware(RawContextMiddleware),
            Middleware(AccessLogMiddleware, skip_endpoints=[]),
            Middleware(ModelConfigMiddleware, skip_endpoints=["/skipped"]),
        ]
    )

    @app.get("/body")
    @app.post("/body")
    @app.post("/skipped")
    @app.post("/v1/proxy/anthropic/{path:path}")
    async def body(request: Request):
        return {
            "body": await request.json(),
            "model_metadata_set": model_metadata_context.get() is not None,
        }

    @app.post("/test")
    async def do_something(
        request: Request,
    ):
        await request.body()
        model_metadata = model_metadata_context.get()
        return (
            model_metadata.model_dump(
                exclude={
                    "llm_definition",
                    "friendly_name",
                    "iam_role",
                    "effort",
                }
            )
            if model_metadata
            else None
        )

    @app.post("/v1/embeddings/code_embeddings/{operation}")
    async def code_embeddings(request: Request, operation: str):
        await request.body()
        model_metadata = model_metadata_context.get()
        return {
            "operation": operation,
            "name": model_metadata.name if model_metadata else None,
        }

    prompt_registry = LocalPromptRegistry.from_local_yaml(
        prompt_template_factories={},
        model_factories={},
        internal_event_client=Mock(),
        model_limits=ConfigModelLimits(),
    )

    @app.post("/v1/prompts/{prompt_id:path}")
    @app.post("/v2/prompts/{prompt_id:path}")
    async def prompts(request: Request, prompt_id: str):
        body = await request.json()
        try:
            check_prompt_model_metadata(
                prompt_registry, prompt_id, body.get("prompt_version")
            )
        except ModelSelectionError as error:
            return JSONResponse(status_code=403, content={"detail": str(error)})
        model_metadata = model_metadata_context.get()
        return {
            "prompt_id": prompt_id,
            "name": model_metadata.name if model_metadata else None,
        }

    @app.post("/iam-role")
    async def iam_role(request: Request):
        await request.body()
        model_metadata = model_metadata_context.get()
        return {
            "iam_role": model_metadata.iam_role if model_metadata else None,
        }

    return TestClient(app)


@pytest.mark.asyncio
@pytest.mark.usefixtures("custom_models_gateway")
async def test_parses_model_params_into_context_var(middleware_test_client):
    model_params = {
        "name": "gpt",
        "provider": "custom_openai",
        "endpoint": "http://test_model.com/",
        "api_key": "test_api_key",
        "identifier": "test_model_identifier",
    }

    response = middleware_test_client.post(
        "/test", json={"model_metadata": model_params}
    )

    assert response.json() == model_params


@pytest.mark.usefixtures("custom_models_gateway")
@pytest.mark.parametrize(
    ("method", "path", "model_metadata_set"),
    [
        pytest.param("POST", "/body", True, id="post"),
        pytest.param("GET", "/body", False, id="get"),
        pytest.param("POST", "/skipped", False, id="skipped-endpoint"),
    ],
)
def test_reads_the_body_only_for_requests_that_can_use_model_metadata(
    middleware_test_client, method, path, model_metadata_set
):
    payload = {
        "model_metadata": {
            "name": "gpt",
            "provider": "custom_openai",
            "endpoint": "http://test_model.com/",
            "api_key": "test_api_key",
            "identifier": "test_model_identifier",
        }
    }

    response = middleware_test_client.request(method, path, json=payload)

    assert response.json() == {
        "body": payload,
        "model_metadata_set": model_metadata_set,
    }


@pytest.mark.parametrize(
    ("body", "has_model_metadata"),
    [
        pytest.param(b"", False, id="empty"),
        pytest.param(b'{"foo": "bar"}', False, id="without-model-metadata"),
        pytest.param(b'{"foo": "model_metadata"}', False, id="key-only-in-a-value"),
        pytest.param(b'{"model_metadata": null}', True, id="with-model-metadata"),
    ],
)
def test_logs_the_body_size_on_the_access_log(
    middleware_test_client, body, has_model_metadata
):
    with patch("ai_gateway.api.middleware.access_log.access_logger") as access_logger:
        middleware_test_client.post(
            "/test", content=body, headers={"content-type": "application/json"}
        )

    fields = access_logger.info.call_args.kwargs
    assert {
        "request_body_bytes": fields["request_body_bytes"],
        "request_body_has_model_metadata": fields["request_body_has_model_metadata"],
    } == {
        "request_body_bytes": len(body),
        "request_body_has_model_metadata": has_model_metadata,
    }


@pytest.mark.parametrize(
    ("method", "path"),
    [
        pytest.param("GET", "/body", id="get"),
        pytest.param("POST", "/skipped", id="skipped-endpoint"),
    ],
)
def test_does_not_log_the_body_size_when_it_does_not_read_the_body(
    middleware_test_client, method, path
):
    with patch("ai_gateway.api.middleware.access_log.access_logger") as access_logger:
        middleware_test_client.request(method, path, json={"model_metadata": None})

    fields = access_logger.info.call_args.kwargs
    assert "request_body_bytes" not in fields
    assert "request_body_has_model_metadata" not in fields


@pytest.mark.usefixtures("custom_models_gateway")
def test_does_not_parse_model_metadata_on_the_proxy_routes(middleware_test_client):
    payload = {
        "model_metadata": {
            "name": "gpt",
            "provider": "custom_openai",
            "endpoint": "http://test_model.com/",
            "api_key": "test_api_key",
            "identifier": "test_model_identifier",
        }
    }

    response = middleware_test_client.post(
        "/v1/proxy/anthropic/v1/messages", json=payload
    )

    assert response.json() == {"body": payload, "model_metadata_set": False}


def test_logs_the_body_size_of_a_proxy_request(middleware_test_client):
    body = b'{"model_metadata": null}'

    with patch("ai_gateway.api.middleware.access_log.access_logger") as access_logger:
        middleware_test_client.post(
            "/v1/proxy/anthropic/v1/messages",
            content=body,
            headers={"content-type": "application/json"},
        )

    fields = access_logger.info.call_args.kwargs
    assert {
        "request_body_bytes": fields["request_body_bytes"],
        "request_body_has_model_metadata": fields["request_body_has_model_metadata"],
    } == {"request_body_bytes": len(body), "request_body_has_model_metadata": False}


@pytest.mark.asyncio
async def test_amazon_q_params_to_context_var(middleware_test_client):
    model_params = {
        "provider": "amazon_q",
        "name": "amazon_q",
        "role_arn": "arn:aws:iam::123456789012:role/example-role",
    }

    response = middleware_test_client.post(
        "/test", json={"model_metadata": model_params}
    )

    assert response.json() == model_params


@pytest.mark.asyncio
async def test_model_params_is_none_when_body_is_empty(middleware_test_client):
    response = middleware_test_client.post("/test")

    assert response.json() is None


@pytest.mark.asyncio
async def test_model_params_is_none_when_metadata_is_not_in_body(
    middleware_test_client,
):
    response = middleware_test_client.post("/test", json={"foo": "bar"})

    assert response.json() is None


@pytest.mark.asyncio
@pytest.mark.usefixtures("custom_models_gateway")
async def test_handles_large_request_body_with_model_metadata(middleware_test_client):
    """Test that model_metadata is extracted from large request bodies (chunked requests)"""
    model_params = {
        "name": "claude_3",
        "provider": "openai",
        "endpoint": "http://bedrockselfhostedmodel.com/",
        "api_key": "",
        "identifier": "bedrock/global.anthropic.claude-sonnet-4-5-20250929-v1:0",
    }

    # Create a large payload to simulate chunked request
    large_content = "x" * 10000  # 10KB of content
    large_payload = {
        "model_metadata": model_params,
        "inputs": {
            "content": large_content,
            "file_content": large_content,
            "additional_data": large_content,
        },
    }

    response = middleware_test_client.post("/test", json=large_payload)

    assert response.json() == model_params


@pytest.mark.asyncio
@pytest.mark.usefixtures("custom_models_gateway")
async def test_handles_very_large_request_body(middleware_test_client):
    """Test with very large request body (>1MB) to ensure chunking is handled."""
    model_params = {
        "name": "gpt",
        "provider": "custom_openai",
        "endpoint": "http://test_model.com/",
        "api_key": "test_key",
        "identifier": "test_identifier",
    }

    # Create a very large payload (>1MB)
    very_large_content = "x" * (1024 * 1024 + 1000)  # ~1MB + 1000 bytes
    large_payload = {
        "model_metadata": model_params,
        "inputs": {"file_content": very_large_content},
    }

    response = middleware_test_client.post("/test", json=large_payload)

    assert response.json() == model_params


@pytest.mark.asyncio
async def test_handles_malformed_json_in_large_body(middleware_test_client):
    """Test that malformed JSON in large bodies doesn't crash the middleware."""
    # Send malformed JSON as raw data
    malformed_json = (
        '{"model_metadata": {"name": "test"}, "invalid": json}' + "x" * 5000
    )

    response = middleware_test_client.post(
        "/test", data=malformed_json, headers={"content-type": "application/json"}
    )

    # Should not crash and return None for model_metadata
    assert response.json() is None


@pytest.mark.parametrize(
    "body",
    [
        pytest.param(b'["model_metadata"]', id="array-body"),
        pytest.param(b'"model_metadata"', id="string-body"),
        pytest.param(b'{"model_metadata": 5}', id="number-value"),
        pytest.param(b'{"model_metadata": true}', id="boolean-value"),
        pytest.param(b'{"model_metadata": "provider"}', id="string-value"),
        pytest.param(b'{"model_metadata": ["provider"]}', id="array-value"),
    ],
)
def test_ignores_model_metadata_that_is_not_an_object(middleware_test_client, body):
    response = middleware_test_client.post(
        "/test", content=body, headers={"content-type": "application/json"}
    )

    assert response.status_code == 200
    assert response.json() is None


class TestMetadataNotApplied:
    UNKNOWN_IDENTIFIER = {
        "provider": "gitlab",
        "name": "claude_sonnet_4_6_vertex",
        "identifier": "vertex_ai/claude-opus-4-8",
        "api_key": "client-api-key",
    }

    def test_logs_the_model_the_client_asked_for(self, middleware_test_client):
        with capture_logs() as logs:
            response = middleware_test_client.post(
                "/test", json={"model_metadata": self.UNKNOWN_IDENTIFIER}
            )

        assert response.json() is None
        assert [
            entry for entry in logs if entry["event"] == "Model metadata not applied"
        ] == [
            {
                "event": "Model metadata not applied",
                "log_level": "warning",
                "path": "/test",
                "error_type": "ValueError",
                "provider": "gitlab",
                "requested_name": "claude_sonnet_4_6_vertex",
                "requested_identifier": "vertex_ai/claude-opus-4-8",
                "feature_setting": None,
            }
        ]

    def test_does_not_log_a_body_that_is_not_json(self, middleware_test_client):
        with capture_logs() as logs:
            middleware_test_client.post(
                "/test",
                content=b'{"model_metadata": {"name": "test"}, "invalid": json}',
                headers={"content-type": "application/json"},
            )

        assert [
            entry for entry in logs if entry["event"] == "Model metadata not applied"
        ] == []


@pytest.mark.asyncio
@pytest.mark.usefixtures("custom_models_gateway")
async def test_handles_unicode_in_large_body(middleware_test_client):
    """Test that unicode characters in large bodies are handled correctly."""
    model_params = {
        "name": "gpt",
        "provider": "custom_openai",
        "endpoint": "http://test_model.com/",
        "api_key": "test_key",
        "identifier": "test_identifier",
    }

    # Create payload with unicode characters
    unicode_content = "测试内容 🚀 " * 1000  # Unicode content repeated
    payload = {"model_metadata": model_params, "inputs": {"content": unicode_content}}

    response = middleware_test_client.post("/test", json=payload)

    assert response.json() == model_params


@pytest.mark.asyncio
@pytest.mark.usefixtures("custom_models_gateway")
async def test_model_metadata_at_end_of_large_body(middleware_test_client):
    """Test that model_metadata is found even when it appears at the end of a large body."""
    model_params = {
        "name": "gpt",
        "provider": "custom_openai",
        "endpoint": "http://test_model.com/",
        "api_key": "test_key",
        "identifier": "test_identifier",
    }

    # Put model_metadata at the end of a large payload
    large_content = "x" * 8000
    payload = {
        "inputs": {
            "large_field_1": large_content,
            "large_field_2": large_content,
            "large_field_3": large_content,
        },
        "model_metadata": model_params,  # At the end
    }

    response = middleware_test_client.post("/test", json=payload)

    assert response.json() == model_params


@pytest.mark.asyncio
async def test_empty_model_metadata_in_large_body(middleware_test_client):
    """Test handling of empty model_metadata in large bodies."""
    large_content = "x" * 5000
    payload = {
        "model_metadata": {},  # Empty model_metadata
        "inputs": {"content": large_content},
    }

    response = middleware_test_client.post("/test", json=payload)

    assert response.json() is None


@pytest.mark.asyncio
async def test_null_model_metadata_in_large_body(middleware_test_client):
    """Test handling of null model_metadata in large bodies."""
    large_content = "x" * 5000
    payload = {
        "model_metadata": None,  # Null model_metadata
        "inputs": {"content": large_content},
    }

    response = middleware_test_client.post("/test", json=payload)

    # Should return None when model_metadata is explicitly null
    assert response.json() is None


@pytest.mark.asyncio
@pytest.mark.usefixtures("custom_models_gateway")
async def test_multiple_model_metadata_fields_in_large_body(middleware_test_client):
    """Test that only the first model_metadata field is processed in large bodies."""
    model_params_1 = {
        "name": "gpt",
        "provider": "provider_1",
        "endpoint": "http://model1.com/",
        "api_key": "key_1",
        "identifier": "id_1",
    }

    model_params_2 = {
        "name": "mistral",
        "provider": "provider_2",
        "endpoint": "http://model2.com/",
        "api_key": "key_2",
        "identifier": "id_2",
    }

    large_content = "x" * 3000
    payload = {
        "model_metadata": model_params_1,  # First occurrence
        "inputs": {
            "content": large_content,
            "model_metadata": model_params_2,  # Second occurrence (should be ignored)
        },
    }

    response = middleware_test_client.post("/test", json=payload)

    # Should use the first model_metadata found
    assert response.json() == model_params_1


BEDROCK_ENDPOINT = "https://bedrock-runtime.us-east-1.amazonaws.com/"
IAM_ROLE_ARN = "arn:aws:iam::123456789012:role/my-role"


@pytest.mark.asyncio
@pytest.mark.usefixtures("cloud_gateway")
async def test_rejects_iam_role_when_custom_models_disabled(middleware_test_client):
    response = middleware_test_client.post(
        "/iam-role",
        json={
            "model_metadata": {
                "name": "gpt",
                "provider": "bedrock",
                "endpoint": BEDROCK_ENDPOINT,
                "identifier": "bedrock/test_model_identifier",
                "iam_role": IAM_ROLE_ARN,
            }
        },
    )

    assert response.status_code == 422
    assert response.json() == {
        "detail": "iam_role is only supported when custom models are enabled"
    }


@pytest.mark.asyncio
@pytest.mark.usefixtures("custom_models_gateway")
async def test_parses_iam_role_into_context_var(middleware_test_client):
    model_params = {
        "name": "gpt",
        "provider": "bedrock",
        "endpoint": BEDROCK_ENDPOINT,
        "identifier": "bedrock/test_model_identifier",
        "iam_role": IAM_ROLE_ARN,
    }

    response = middleware_test_client.post(
        "/iam-role", json={"model_metadata": model_params}
    )

    assert response.json() == {"iam_role": IAM_ROLE_ARN}


FABLE = "claude_fable_5"
CHAT = "duo_chat"
GIT_COMMAND = "glab_ask_git_command"
NOT_ALLOWED_FOR_CHAT = {
    "provider": "gitlab",
    "identifier": FABLE,
    "feature_setting": CHAT,
}


CODE_COMPLETIONS_MODEL = {
    "provider": "gitlab",
    "identifier": "codestral_2508_fireworks",
    "feature_setting": "code_completions",
}


def _allowlist_logs(logs, event):
    return [
        (
            entry["reason"],
            entry["feature_setting"],
            entry.get("prompt_id"),
            entry["path"],
        )
        for entry in logs
        if entry["event"] == event
    ]


def _feature(feature_setting: str) -> UnitPrimitiveConfig:
    return ModelSelectionConfig.instance().get_unit_primitive_config_map()[
        feature_setting
    ]


class _AuthenticatedUser:
    """Set the user the way the authentication middleware does."""

    def __init__(self, app: ASGIApp):
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        scope["user"] = StarletteUser(CloudConnectorUser(True, global_user_id="user-1"))
        await self.app(scope, receive, send)


@pytest.mark.usefixtures("cloud_gateway", "feature_allowlist_mode")
class TestFeatureAllowlist:
    @pytest.mark.parametrize(
        "feature_allowlist_mode", ["log", "fallback", "enforce"], indirect=True
    )
    def test_serves_an_allowed_model(self, middleware_test_client):
        allowed = _feature(CHAT).default_model_identifiers[0]

        response = middleware_test_client.post(
            "/test",
            json={
                "model_metadata": {
                    "provider": "gitlab",
                    "identifier": allowed,
                    "feature_setting": CHAT,
                }
            },
        )

        assert response.status_code == 200
        assert response.json()["name"] == allowed

    @pytest.mark.parametrize(
        "feature_allowlist_mode", ["log", "fallback", "enforce"], indirect=True
    )
    def test_serves_the_feature_default_for_the_load_balanced_default(
        self, middleware_test_client
    ):
        defaults = _feature(GIT_COMMAND).default_model_identifiers
        # `/v1/models/definitions` lists the load-balanced default for a feature with several default models.
        assert len(defaults) > 1

        with capture_logs() as logs:
            response = middleware_test_client.post(
                "/test",
                json={
                    "model_metadata": {
                        "provider": "gitlab",
                        "identifier": f"{DEFAULT_MODEL_REF_PREFIX}{GIT_COMMAND}",
                        "feature_setting": GIT_COMMAND,
                    }
                },
            )

        assert response.status_code == 200
        assert response.json()["name"] in defaults
        assert [entry for entry in logs if entry["log_level"] == "warning"] == []

    @pytest.mark.parametrize("feature_allowlist_mode", ["log"], indirect=True)
    def test_log_mode_serves_the_model_and_logs_the_mismatch(
        self, middleware_test_client
    ):
        assert FABLE not in _feature(CHAT).allowed_model_identifiers

        with capture_logs() as logs:
            response = middleware_test_client.post(
                "/test", json={"model_metadata": NOT_ALLOWED_FOR_CHAT}
            )

        assert response.json()["name"] == FABLE
        assert [
            (entry["reason"], entry["path"])
            for entry in logs
            if entry["event"] == "Model allowlist mismatch"
        ] == [("model_not_allowed", "/test")]

    @pytest.mark.parametrize("feature_allowlist_mode", ["fallback"], indirect=True)
    def test_fallback_mode_serves_the_feature_default(self, middleware_test_client):
        response = middleware_test_client.post(
            "/test", json={"model_metadata": NOT_ALLOWED_FOR_CHAT}
        )

        assert response.json()["name"] in _feature(CHAT).default_model_identifiers

    @pytest.mark.parametrize("feature_allowlist_mode", ["fallback"], indirect=True)
    @pytest.mark.parametrize(
        ("pinned", "feature_setting"),
        [
            ("claude_sonnet_4_5_20250929", "code_completions"),
            ("claude_sonnet_4_5_20250929_vertex", "code_completions"),
            ("claude_sonnet_4_5_20250929", "code_generations"),
            ("claude_sonnet_4_5_20250929_vertex", "code_generations"),
        ],
    )
    def test_fallback_mode_serves_pinned_sonnet_4_5_from_bedrock(
        self, middleware_test_client, pinned, feature_setting
    ):
        response = middleware_test_client.post(
            "/test",
            json={
                "model_metadata": {
                    "provider": "gitlab",
                    "identifier": pinned,
                    "feature_setting": feature_setting,
                }
            },
        )

        assert response.json()["name"] == "claude_sonnet_4_5_20250929_bedrock"

    @pytest.mark.parametrize("feature_allowlist_mode", ["fallback"], indirect=True)
    def test_fallback_mode_leaves_a_model_without_a_feature_on_the_prompt_default(
        self, middleware_test_client
    ):
        response = middleware_test_client.post(
            "/test", json={"model_metadata": {"provider": "gitlab", "name": FABLE}}
        )

        assert response.json() is None

    @pytest.mark.parametrize("feature_allowlist_mode", ["fallback"], indirect=True)
    def test_a_fireworks_default_gets_the_user_session(self, model_metadata_context):
        app = FastAPI(
            middleware=[
                Middleware(RawContextMiddleware),
                Middleware(_AuthenticatedUser),
                Middleware(ModelConfigMiddleware),
            ]
        )

        @app.post("/test")
        async def session_id(request: Request):
            await request.body()
            return {"session_id": model_metadata_context.get().session_id}

        response = TestClient(app).post(
            "/test",
            json={
                "model_metadata": {
                    "provider": "gitlab",
                    "identifier": FABLE,
                    "feature_setting": "code_completions",
                }
            },
        )

        assert response.json() == {"session_id": "user-1"}

    @pytest.mark.parametrize("feature_allowlist_mode", ["enforce"], indirect=True)
    @pytest.mark.parametrize(
        ("model_metadata", "detail"),
        [
            pytest.param(
                NOT_ALLOWED_FOR_CHAT,
                "Model 'claude_fable_5' is not available for 'duo_chat'",
                id="model-not-allowed",
            ),
            pytest.param(
                {"provider": "openai", "name": FABLE},
                "This gateway does not serve models from provider 'openai'",
                id="provider-not-served",
            ),
            pytest.param(
                {"provider": "gitlab", "name": FABLE},
                "feature_setting is required to request model 'claude_fable_5'",
                id="missing-feature-setting",
            ),
        ],
    )
    def test_enforce_mode_rejects_the_request(
        self, middleware_test_client, model_metadata, detail
    ):
        response = middleware_test_client.post(
            "/test", json={"model_metadata": model_metadata}
        )

        assert response.status_code == 403
        assert response.json() == {"detail": detail}

    class TestCodeEmbeddingsRoutes:
        """GitLab Rails sends code embeddings requests without a `feature_setting`."""

        RAILS_REQUEST = {
            "provider": "gitlab",
            "identifier": "text_embedding_005_vertex",
        }
        OPERATIONS = ["index", "search"]

        @pytest.mark.parametrize("feature_allowlist_mode", ["log"], indirect=True)
        @pytest.mark.parametrize("operation", OPERATIONS)
        def test_log_mode_logs_no_mismatch(self, middleware_test_client, operation):
            with capture_logs() as logs:
                response = middleware_test_client.post(
                    f"/v1/embeddings/code_embeddings/{operation}",
                    json={"model_metadata": self.RAILS_REQUEST},
                )

            assert response.json()["name"] == "text_embedding_005_vertex"
            assert [
                entry for entry in logs if entry["event"] == "Model allowlist mismatch"
            ] == []

        @pytest.mark.parametrize("feature_allowlist_mode", ["enforce"], indirect=True)
        @pytest.mark.parametrize("operation", OPERATIONS)
        def test_enforce_mode_serves_the_embeddings_model(
            self, middleware_test_client, operation
        ):
            response = middleware_test_client.post(
                f"/v1/embeddings/code_embeddings/{operation}",
                json={"model_metadata": self.RAILS_REQUEST},
            )

            assert response.status_code == 200
            assert response.json() == {
                "operation": operation,
                "name": "text_embedding_005_vertex",
            }

        @pytest.mark.parametrize("feature_allowlist_mode", ["enforce"], indirect=True)
        def test_enforce_mode_rejects_a_model_of_another_feature(
            self, middleware_test_client
        ):
            response = middleware_test_client.post(
                "/v1/embeddings/code_embeddings/index",
                json={
                    "model_metadata": {
                        "provider": "gitlab",
                        "identifier": "claude_sonnet_4_6_vertex",
                    }
                },
            )

            assert response.status_code == 403
            assert response.json() == {
                "detail": "Model 'claude_sonnet_4_6_vertex' is not available for 'embeddings_code'"
            }

    class TestPromptRoutes:
        """A prompt version with `models_from` is checked against it; any other prompt gets a note."""

        class TestPromptsThatRailsCalls:
            PATHS = ["/v1/prompts/chat/explain_code", "/v2/prompts/chat/explain_code"]

            @pytest.mark.parametrize("feature_allowlist_mode", ["log"], indirect=True)
            @pytest.mark.parametrize("path", PATHS)
            def test_log_mode_checks_the_feature_rails_sends(
                self, middleware_test_client, path
            ):
                assert (
                    "codestral_2508_fireworks"
                    not in _feature("duo_chat_explain_code").allowed_model_identifiers
                )

                with capture_logs() as logs:
                    response = middleware_test_client.post(
                        path,
                        json={"model_metadata": CODE_COMPLETIONS_MODEL},
                    )

                assert response.json()["name"] == "codestral_2508_fireworks"
                assert _allowlist_logs(logs, "Model allowlist mismatch") == [
                    (
                        "model_not_allowed",
                        "duo_chat_explain_code",
                        "chat/explain_code",
                        path,
                    )
                ]
                assert _allowlist_logs(logs, "Model allowlist note") == []

            @pytest.mark.parametrize(
                "feature_allowlist_mode", ["fallback"], indirect=True
            )
            @pytest.mark.parametrize("path", PATHS)
            def test_fallback_mode_serves_the_default_of_the_feature_rails_sends(
                self, middleware_test_client, path
            ):
                # The client's feature allows the model, so only the `models_from` of the version replaces it.
                assert (
                    "codestral_2508_fireworks"
                    in _feature("code_completions").allowed_model_identifiers
                )

                response = middleware_test_client.post(
                    path,
                    json={"model_metadata": CODE_COMPLETIONS_MODEL},
                )

                assert (
                    response.json()["name"]
                    == (_feature("duo_chat_explain_code").default_model_identifiers[0])
                )

            @pytest.mark.parametrize(
                "feature_allowlist_mode", ["enforce"], indirect=True
            )
            @pytest.mark.parametrize("path", PATHS)
            def test_enforce_mode_rejects_a_model_of_another_feature(
                self, middleware_test_client, path
            ):
                response = middleware_test_client.post(
                    path,
                    json={"model_metadata": CODE_COMPLETIONS_MODEL},
                )

                assert response.status_code == 403
                assert response.json() == {
                    "detail": "Model 'codestral_2508_fireworks' is not available for 'duo_chat_explain_code'"
                }

            @pytest.mark.parametrize(
                "feature_allowlist_mode", ["enforce"], indirect=True
            )
            @pytest.mark.parametrize(
                ("path", "feature_setting"),
                [
                    ("/v1/prompts/chat/explain_code/", "duo_chat_explain_code"),
                    ("/v1/prompts/chat//explain_code", "duo_chat_explain_code"),
                    (
                        "/v1/prompts/review/review_merge_request",
                        "review_merge_request",
                    ),
                ],
            )
            def test_enforce_mode_checks_another_spelling_of_the_prompt_id(
                self, middleware_test_client, path, feature_setting
            ):
                discover_feature_prompts()

                response = middleware_test_client.post(
                    path,
                    json={"model_metadata": CODE_COMPLETIONS_MODEL},
                )

                assert response.status_code == 403
                assert response.json() == {
                    "detail": f"Model 'codestral_2508_fireworks' is not available for '{feature_setting}'"
                }

            @pytest.mark.parametrize(
                "feature_allowlist_mode", ["enforce"], indirect=True
            )
            @pytest.mark.parametrize(
                ("prompt_id", "feature_setting"),
                sorted(FEATURE_SETTINGS_THAT_RAILS_SENDS.items()),
            )
            def test_enforce_mode_serves_what_rails_sends(
                self, middleware_test_client, prompt_id, feature_setting
            ):
                default_model = _feature(feature_setting).default_model_identifiers[0]

                with capture_logs() as logs:
                    response = middleware_test_client.post(
                        f"/v1/prompts/{prompt_id}",
                        json={
                            "model_metadata": {
                                "provider": "gitlab",
                                "identifier": default_model,
                                "feature_setting": feature_setting,
                            }
                        },
                    )

                assert response.status_code == 200
                assert response.json()["name"] == default_model
                assert [
                    entry
                    for entry in logs
                    if entry["event"].startswith("Model allowlist")
                ] == []

            @pytest.mark.parametrize(
                "feature_allowlist_mode", ["enforce"], indirect=True
            )
            def test_categorize_question_runs_on_the_chat_model(
                self, middleware_test_client
            ):
                assert (
                    "claude_haiku_4_5_20251001"
                    not in _feature("categorize_question").allowed_model_identifiers
                )

                with capture_logs() as logs:
                    response = middleware_test_client.post(
                        "/v1/prompts/categorize_question",
                        json={
                            "model_metadata": {
                                "provider": "gitlab",
                                "identifier": "claude_haiku_4_5_20251001",
                                "feature_setting": "duo_chat",
                            }
                        },
                    )

                assert response.status_code == 200
                assert [
                    entry
                    for entry in logs
                    if entry["event"].startswith("Model allowlist")
                ] == []

        class TestPromptVersions:
            """The allowlist is the `models_from` of the prompt version that runs, not the entry of its prompt."""

            AGENT_PLATFORM_MODEL = {
                "provider": "gitlab",
                "identifier": "claude_fable_5_1_vertex",
                "feature_setting": "summarize_review",
            }

            @pytest.fixture(autouse=True)
            def model_of_another_feature(self):
                assert (
                    "claude_fable_5_1_vertex"
                    in _feature("duo_agent_platform").allowed_model_identifiers
                )
                assert (
                    "claude_fable_5_1_vertex"
                    not in _feature("summarize_review").allowed_model_identifiers
                )

            @pytest.mark.parametrize(
                "feature_allowlist_mode", ["enforce"], indirect=True
            )
            def test_enforce_mode_serves_a_model_that_the_version_allows(
                self, middleware_test_client
            ):
                response = middleware_test_client.post(
                    "/v1/prompts/summarize_review",
                    json={
                        "model_metadata": self.AGENT_PLATFORM_MODEL,
                        "prompt_version": "3.0.0",
                    },
                )

                assert response.status_code == 200
                assert response.json()["name"] == "claude_fable_5_1_vertex"

            @pytest.mark.parametrize(
                "feature_allowlist_mode", ["enforce"], indirect=True
            )
            def test_enforce_mode_rejects_a_model_that_the_version_does_not_allow(
                self, middleware_test_client
            ):
                response = middleware_test_client.post(
                    "/v1/prompts/summarize_review",
                    json={
                        "model_metadata": self.AGENT_PLATFORM_MODEL,
                        "prompt_version": "^2.0.0",
                    },
                )

                assert response.status_code == 403
                assert response.json() == {
                    "detail": "Model 'claude_fable_5_1_vertex' is not available for 'summarize_review'"
                }

            @pytest.mark.parametrize(
                "feature_allowlist_mode", ["fallback"], indirect=True
            )
            def test_fallback_mode_serves_the_default_of_the_version(
                self, middleware_test_client
            ):
                response = middleware_test_client.post(
                    "/v1/prompts/summarize_review",
                    json={
                        "model_metadata": self.AGENT_PLATFORM_MODEL,
                        "prompt_version": "^2.0.0",
                    },
                )

                assert (
                    response.json()["name"]
                    == _feature("summarize_review").default_model_identifiers[0]
                )

        class TestUncheckedRoute:
            @pytest.mark.parametrize(
                "feature_allowlist_mode", ["enforce"], indirect=True
            )
            def test_sets_no_model_metadata_until_the_route_checks_it(
                self, model_metadata_context
            ):
                app = FastAPI(
                    middleware=[
                        Middleware(RawContextMiddleware),
                        Middleware(ModelConfigMiddleware),
                    ]
                )

                @app.post("/v1/prompts/{prompt_id:path}")
                async def unchecked(request: Request):
                    await request.body()
                    return {
                        "model_metadata_set": model_metadata_context.get() is not None
                    }

                response = TestClient(app).post(
                    "/v1/prompts/chat/explain_code",
                    json={"model_metadata": CODE_COMPLETIONS_MODEL},
                )

                assert response.json() == {"model_metadata_set": False}

        class TestOtherPrompts:
            PATHS = [
                "/v1/prompts/security_review",
                "/v2/prompts/security_review",
            ]

            @pytest.mark.parametrize(
                "feature_allowlist_mode", ["log", "fallback", "enforce"], indirect=True
            )
            @pytest.mark.parametrize("path", PATHS)
            def test_notes_the_model_and_serves_it(self, middleware_test_client, path):
                assert (
                    "codestral_2508_fireworks"
                    not in _feature("security_review").allowed_model_identifiers
                )

                with capture_logs() as logs:
                    response = middleware_test_client.post(
                        path,
                        json={"model_metadata": CODE_COMPLETIONS_MODEL},
                    )

                assert response.status_code == 200
                assert response.json() == {
                    "prompt_id": "security_review",
                    "name": "codestral_2508_fireworks",
                }
                assert _allowlist_logs(logs, "Model allowlist note") == [
                    (
                        "prompt_feature_model_not_allowed",
                        "security_review",
                        "security_review",
                        path,
                    )
                ]

            @pytest.mark.parametrize(
                ("path", "model_metadata"),
                [
                    pytest.param(
                        PATHS[0],
                        {
                            "provider": "gitlab",
                            "identifier": "codestral_2508_fireworks",
                            "feature_setting": "security_review",
                        },
                        id="client-sends-the-prompt-feature",
                    ),
                    pytest.param(
                        "/test",
                        {
                            "provider": "gitlab",
                            "identifier": "codestral_2508_fireworks",
                            "feature_setting": "code_completions",
                        },
                        id="not-a-prompt-route",
                    ),
                ],
            )
            def test_notes_nothing(self, middleware_test_client, path, model_metadata):
                with capture_logs() as logs:
                    middleware_test_client.post(
                        path, json={"model_metadata": model_metadata}
                    )

                assert _allowlist_logs(logs, "Model allowlist note") == []


BOUNDARY_SONNET = "claude_sonnet_5_5"


BOUNDARY_SONNET_BEDROCK = "claude_sonnet_5_5_bedrock"


BOUNDARY_VERTEX = "Gemini Enterprise Agent Platform"


BOUNDARY_AMAZON_Q = {
    "provider": "amazon_q",
    "name": "amazon_q",
    "role_arn": "arn:aws:iam::123456789012:role/q-developer",
}


BOUNDARY_PROMPT_ID = "code_suggestions/completions"


BOUNDARY_SELF_HOSTED = {
    "provider": "openai",
    "name": "mistral",
    "identifier": "custom_openai/mistral",
    "endpoint": "http://127.0.0.1:9/v1",
    "api_key": "",
    "feature_setting": "code_completions",
}


def _boundary_claim(*levels: dict[str, Any], **switches: bool) -> dict[str, Any]:
    return {
        "v": 1,
        "gitlab_hosted_models_allowed": switches.get("gitlab_hosted", True),
        "self_hosted_models_allowed": switches.get("self_hosted", True),
        "levels": list(levels) or [{"set_by": "acme", "policy_version": 7}],
    }


def _boundary_named(
    identifier: Optional[str] = None, feature_setting: str = "code_completions"
) -> dict[str, Any]:
    metadata = {"provider": "gitlab", "feature_setting": feature_setting}
    if identifier:
        metadata["identifier"] = identifier
    return metadata


class _BoundaryResolvedBoundary:
    """Set the boundary the way the authentication middleware does, from the test's claim."""

    def __init__(
        self,
        app: ASGIApp,
        claim: Optional[dict[str, Any]],
        allowed_refs: Optional[frozenset[str]] = None,
    ):
        self.app = app
        self.claim = claim
        self.allowed_refs = allowed_refs

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        scope["user"] = StarletteUser(
            CloudConnectorUser(
                True,
                global_user_id="user-1",
                claims=UserClaims(scopes=["complete_code"]),
            )
        )
        model_boundary_ctx.set(
            None
            if self.claim is None
            else parse_model_boundary(self.claim, self.allowed_refs)
        )
        await self.app(scope, receive, send)


def _boundary_refusal_body(response) -> dict[str, Any]:
    assert response.status_code == 403
    body = response.json()
    assert "detail" not in body
    assert body.pop("message")
    return body


# The client's model metadata, as GitLab-hosted and as self-hosted, with an identifier its type doesn't expect, and the
# whole metadata of the wrong type. A refusal echoes the requested model, so it must never carry the raw value; the
# other fields only reach validation, a 422.
UNEXPECTED_METADATA_BASES = {
    "gitlab": {
        "provider": "gitlab",
        "identifier": "claude_sonnet_5_5",
        "feature_setting": "code_completions",
    },
    "self-hosted": {
        "provider": "openai",
        "name": "mistral",
        "identifier": "custom_openai/mistral",
        "endpoint": "http://127.0.0.1:9/v1",
        "feature_setting": "code_completions",
    },
}
UNEXPECTED_METADATA_VALUES: dict[str, Any] = {
    "list": [],
    "object": {},
    "null": None,
    "nan": float("nan"),
    "large-int": 10**40,
}
UNEXPECTED_METADATA_CASES = [
    *(
        pytest.param(base, "identifier", name, id=f"{base}:identifier={name}")
        for base in UNEXPECTED_METADATA_BASES
        for name in ("nan", "list", "object", "large-int")
    ),
    *(
        pytest.param("gitlab", None, name, id=f"metadata={name}")
        for name in ("list", "null")
    ),
]


class TestModelBoundary:
    """The model boundary on the HTTP gateway: resolved once after authentication, then checked before the feature
    allowlist, by the default pick and in ``Prompt.__init__``. A refusal is HTTP 403 with its fields at the top level.
    """

    @pytest.fixture(autouse=True)
    def catalog(self):
        with patch.object(
            ModelSelectionConfig,
            "instance",
            return_value=ModelSelectionConfig(default_models_override={}),
        ):
            yield

    @pytest.fixture(name="claim")
    def claim_fixture(self) -> Optional[dict[str, Any]]:
        return None

    @pytest.fixture(name="allowed_refs")
    def allowed_refs_fixture(self) -> Optional[frozenset[str]]:
        """The same token's ``gitlab_allowed_model_refs``; None when it has none."""
        return None

    @pytest.fixture(name="client")
    def client_fixture(self, claim, allowed_refs):
        current_model_metadata_context.set(None)
        app = FastAPI(
            middleware=[
                Middleware(RawContextMiddleware),
                Middleware(
                    _BoundaryResolvedBoundary, claim=claim, allowed_refs=allowed_refs
                ),
                Middleware(ModelConfigMiddleware),
            ]
        )
        setup_custom_exception_handlers(app)
        registry = LocalPromptRegistry.from_local_yaml(
            prompt_template_factories={},
            model_factories={},
            internal_event_client=Mock(),
            model_limits=ConfigModelLimits(),
        )

        @app.post("/served")
        async def served(request: Request):
            await request.body()
            metadata = current_model_metadata_context.get()
            return {"name": metadata.name if metadata else None}

        @app.post("/v1/prompts/{prompt_id:path}")
        async def prompts(request: Request, prompt_id: str):
            body = await request.json()
            return await _invoke(
                request=request,
                config=Mock(),
                prompt_request=PromptRequest(inputs=body["inputs"]),
                prompt_id=prompt_id,
                current_user=request.user,
                prompt_registry=registry,
                process_chunk=str,
                internal_event_category=__name__,
            )

        return TestClient(app)

    @pytest.mark.usefixtures("cloud_gateway", "feature_allowlist_mode")
    class TestBeforeTheAllowlist:
        @pytest.mark.parametrize(
            "feature_allowlist_mode", ["fallback", "enforce"], indirect=True
        )
        @pytest.mark.parametrize(
            "claim",
            [
                _boundary_claim(
                    {"set_by": "acme", "policy_version": 7, "families": ["GPT"]}
                )
            ],
        )
        def test_a_named_model_the_boundary_blocks_is_refused_not_replaced(
            self, client
        ):
            # gpt_5_6_sol isn't in the code_completions allowlist, whose fallback would serve the default instead.
            response = client.post(
                "/served", json={"model_metadata": _boundary_named("gpt_5_6_sol")}
            )

            assert _boundary_refusal_body(response) == {
                "error": "model_not_allowed",
                "rule": "boundary.family",
                "set_by": "acme",
                "policy_version": 7,
                "requested_model": "gpt_5_6_sol",
            }

        @pytest.mark.parametrize("feature_allowlist_mode", ["fallback"], indirect=True)
        @pytest.mark.parametrize(
            "claim",
            [
                _boundary_claim(
                    {"set_by": "acme", "policy_version": 7, "families": ["GPT"]}
                )
            ],
        )
        def test_a_refusal_is_logged_as_fields(self, client):
            with patch(
                "ai_gateway.api.middleware.model_config.starlette_context"
            ) as context:
                response = client.post(
                    "/served", json={"model_metadata": _boundary_named("gpt_5_6_sol")}
                )

            assert response.status_code == 403
            context.__setitem__.assert_any_call(
                "http_exception_details", response.json()["message"]
            )
            context.update.assert_called_once_with(
                {
                    "model_boundary_outcome": "refused",
                    "model_boundary_rule": "boundary.family",
                    "model_boundary_set_by": "acme",
                    "model_boundary_policy_version": 7,
                    "model_boundary_requested_model": "gpt_5_6_sol",
                }
            )

        @pytest.mark.parametrize("feature_allowlist_mode", ["fallback"], indirect=True)
        @pytest.mark.parametrize(
            "claim",
            [
                _boundary_claim(
                    {"set_by": "acme", "policy_version": 7, "providers": ["Anthropic"]}
                )
            ],
        )
        def test_a_blocked_provider_runs_another_variant(self, client):
            response = client.post(
                "/served", json={"model_metadata": _boundary_named(BOUNDARY_SONNET)}
            )

            assert response.status_code == 200
            assert response.json() == {"name": BOUNDARY_SONNET_BEDROCK}

        @pytest.mark.parametrize(
            "feature_allowlist_mode", ["fallback", "enforce"], indirect=True
        )
        @pytest.mark.parametrize(
            "claim",
            [
                _boundary_claim(
                    {"set_by": "instance", "policy_version": 5}, self_hosted=False
                )
            ],
        )
        def test_a_self_hosted_request_is_refused_by_its_switch_first(self, client):
            # A gateway without custom models would otherwise refuse the `openai` provider with its own 403.
            response = client.post(
                "/served", json={"model_metadata": BOUNDARY_SELF_HOSTED}
            )

            body = _boundary_refusal_body(response)
            assert (body["rule"], body["set_by"], body["policy_version"]) == (
                "boundary.self_hosted",
                "instance",
                5,
            )

        @pytest.mark.parametrize("feature_allowlist_mode", ["fallback"], indirect=True)
        @pytest.mark.parametrize(
            "claim",
            [
                _boundary_claim(
                    {"set_by": "instance", "policy_version": 5}, gitlab_hosted=False
                )
            ],
        )
        @pytest.mark.parametrize("identifier", [BOUNDARY_SONNET, None])
        def test_gitlab_hosted_off_refuses_a_named_and_a_default_model(
            self, client, identifier
        ):
            response = client.post(
                "/served", json={"model_metadata": _boundary_named(identifier)}
            )

            assert _boundary_refusal_body(response)["rule"] == "boundary.gitlab_hosted"

        @pytest.mark.parametrize("feature_allowlist_mode", ["fallback"], indirect=True)
        @pytest.mark.parametrize(
            "claim",
            [
                _boundary_claim(
                    {
                        "set_by": "acme",
                        "policy_version": 7,
                        "families": ["Codestral", "Claude"],
                    }
                )
            ],
        )
        def test_a_default_with_nothing_left_is_refused(self, client):
            body = _boundary_refusal_body(
                client.post("/served", json={"model_metadata": _boundary_named()})
            )

            assert (body["rule"], body["requested_model"]) == (
                "boundary.empty",
                "__default__code_completions",
            )

        @pytest.mark.parametrize(
            "feature_allowlist_mode", ["fallback", "enforce"], indirect=True
        )
        @pytest.mark.parametrize(
            "claim",
            [
                _boundary_claim(
                    {
                        "set_by": "acme",
                        "policy_version": 7,
                        "providers": ["Anthropic", BOUNDARY_VERTEX],
                    }
                )
            ],
        )
        def test_a_reroute_never_takes_a_variant_the_feature_cannot_serve(self, client):
            # Only claude_sonnet_5_5_bedrock is left, and review_merge_request_dap can't serve it: the allowlist would
            # swap in the feature's default (fallback) or refuse with its own body (enforce).
            response = client.post(
                "/served",
                json={
                    "model_metadata": _boundary_named(
                        BOUNDARY_SONNET, feature_setting="review_merge_request_dap"
                    )
                },
            )

            assert _boundary_refusal_body(response) == {
                "error": "model_not_allowed",
                "rule": "boundary.provider",
                "set_by": "acme",
                "policy_version": 7,
                "requested_model": BOUNDARY_SONNET,
            }

        @pytest.mark.parametrize(
            "feature_allowlist_mode", ["fallback", "enforce"], indirect=True
        )
        @pytest.mark.parametrize(
            "claim",
            [
                _boundary_claim(
                    {"set_by": "acme", "policy_version": 7, "families": ["Codestral"]}
                )
            ],
        )
        @pytest.mark.parametrize("allowed_refs", [frozenset({BOUNDARY_SONNET})])
        def test_a_default_outside_the_pool_passes_the_allowlist_claim(self, client):
            # The whole pool is Codestral. The first selectable model, claude_sonnet_4_5_20250929, is outside the
            # token's allowlist claim, so the pick moves on to one inside it.
            response = client.post(
                "/served", json={"model_metadata": _boundary_named()}
            )

            assert response.status_code == 200
            assert response.json() == {"name": BOUNDARY_SONNET}

        @pytest.mark.parametrize(
            "feature_allowlist_mode", ["log", "off"], indirect=True
        )
        @pytest.mark.parametrize(
            "claim",
            [
                _boundary_claim(
                    {"set_by": "acme", "policy_version": 7, "families": ["Claude"]}
                )
            ],
        )
        def test_a_custom_provider_label_gets_no_bypass_without_custom_models(
            self, client
        ):
            # `litellm` is a self-hosted provider, but this gateway serves no custom models, so the GitLab-managed
            # model would run on GitLab's keys.
            response = client.post(
                "/served",
                json={
                    "model_metadata": {"provider": "litellm", "name": "claude_opus_5"}
                },
            )

            body = _boundary_refusal_body(response)
            assert (body["rule"], body["requested_model"]) == (
                "boundary.family",
                "claude_opus_5",
            )

        @pytest.mark.parametrize("feature_allowlist_mode", ["fallback"], indirect=True)
        def test_no_boundary_changes_nothing(self, client):
            response = client.post(
                "/served", json={"model_metadata": _boundary_named("gpt_5_6_sol")}
            )

            assert response.status_code == 200
            assert response.json()["name"] != "gpt_5_6_sol"

    @pytest.mark.parametrize(
        "claim",
        [
            _boundary_claim(
                {"set_by": "instance", "policy_version": 5, "countries": ["CN"]}
            ),
            _boundary_claim(
                {"set_by": "instance", "policy_version": 5}, gitlab_hosted=False
            ),
        ],
        ids=["country-block", "gitlab-hosted-off"],
    )
    def test_amazon_q_is_outside_the_boundary(self, client):
        response = client.post(
            "/served", json={"model_metadata": dict(BOUNDARY_AMAZON_Q)}
        )

        assert response.status_code == 200
        assert response.json() == {"name": "amazon_q"}

    @pytest.mark.usefixtures("custom_models_gateway")
    @pytest.mark.parametrize(
        "claim",
        [
            _boundary_claim(
                {"set_by": "acme", "policy_version": 7, "families": ["Claude"]}
            )
        ],
    )
    def test_a_gateway_with_custom_models_checks_only_the_self_hosted_switch(
        self, client
    ):
        response = client.post(
            "/served",
            json={"model_metadata": {"provider": "litellm", "name": "claude_opus_5"}},
        )

        assert response.status_code == 200

    class TestPromptRoute:
        @pytest.mark.parametrize(
            "claim",
            [
                _boundary_claim(
                    {
                        "set_by": "acme",
                        "policy_version": 7,
                        "families": ["Codestral", "Claude"],
                    }
                )
            ],
        )
        def test_a_request_with_no_model_metadata_gets_the_refusal_at_the_top_level(
            self, client
        ):
            response = client.post(
                f"/v1/prompts/{BOUNDARY_PROMPT_ID}", json={"inputs": {"prefix": "def"}}
            )

            assert _boundary_refusal_body(response) == {
                "error": "model_not_allowed",
                "rule": "boundary.empty",
                "set_by": "acme",
                "policy_version": 7,
                "requested_model": "__default__code_completions",
            }

    @pytest.mark.parametrize(
        "claim",
        [
            _boundary_claim(
                {"set_by": "acme", "policy_version": 7, "families": ["Claude"]},
                self_hosted=False,
            )
        ],
    )
    @pytest.mark.parametrize(("base", "field", "name"), UNEXPECTED_METADATA_CASES)
    def test_unexpected_model_metadata_is_refused_or_not_applied(
        self, client, base, field, name
    ):
        value = UNEXPECTED_METADATA_VALUES[name]
        metadata = (
            value
            if field is None
            else {**UNEXPECTED_METADATA_BASES[base], field: value}
        )

        response = client.post(
            "/served",
            content=json.dumps({"model_metadata": metadata}),
            headers={"content-type": "application/json"},
        )

        assert response.status_code in (200, 403, 422), response.text
        if response.status_code == 403:
            body = json.loads(response.text)
            assert body["error"] == "model_not_allowed"
            assert body["requested_model"] is None or isinstance(
                body["requested_model"], str
            )

    @staticmethod
    def _prompt_parts():
        """A registry whose Anthropic factory is a mock, and metadata built before any boundary was known."""
        model_factory = Mock()
        registry = LocalPromptRegistry.from_local_yaml(
            prompt_template_factories={},
            model_factories={ModelClassProvider.ANTHROPIC: model_factory},
            internal_event_client=Mock(),
            model_limits=ConfigModelLimits(),
        )
        definition = ModelSelectionConfig.instance().get_model(BOUNDARY_SONNET)
        metadata = ModelMetadata(
            llm_definition=definition, name=BOUNDARY_SONNET, provider="gitlab"
        )
        return registry, model_factory, metadata

    def test_prompt_init_refuses_a_blocked_model_it_is_built_with(self):
        """Metadata built before the boundary was known still can't run a blocked model."""
        registry, model_factory, metadata = self._prompt_parts()
        model_boundary_ctx.set(
            parse_model_boundary(
                _boundary_claim(
                    {"set_by": "acme", "policy_version": 7, "models": [BOUNDARY_SONNET]}
                )
            )
        )

        try:
            with pytest.raises(ModelBoundaryRefusal) as error:
                registry.get(BOUNDARY_PROMPT_ID, None, model_metadata=metadata)
        finally:
            model_boundary_ctx.set(None)

        assert error.value.rule == "boundary.model"
        assert error.value.requested_model == BOUNDARY_SONNET
        model_factory.assert_not_called()

    def test_prompt_init_without_a_boundary_passes_the_model_to_the_factory(self):
        registry, model_factory, metadata = self._prompt_parts()
        model_boundary_ctx.set(None)

        # The mock model fails the Prompt's own validation, after the check has passed it to the factory.
        with suppress(ValidationError):
            registry.get(BOUNDARY_PROMPT_ID, None, model_metadata=metadata)

        model_factory.assert_called_once()

    class TestResolvedAfterAuthentication:
        INSTANCE = "https://gitlab.example.com"

        @staticmethod
        async def _authenticate(claims: UserClaims, headers: dict[str, str]):
            backend = MiddlewareAuthentication.AuthBackend(
                Mock(), False, False, Mock(skip_path=lambda _: False)
            )
            user = CloudConnectorUser(authenticated=True, claims=claims)
            conn = HTTPConnection(
                {
                    "type": "http",
                    "path": "/v1/prompts/x",
                    "headers": [
                        (b"authorization", b"Bearer token"),
                        *((k.encode(), v.encode()) for k, v in headers.items()),
                    ],
                }
            )
            with (
                patch.object(
                    backend, "cloud_connector_auth", return_value=(user, None)
                ),
                patch("ai_gateway.api.middleware.authentication.starlette_context", {}),
            ):
                await backend.authenticate(conn)
            return model_boundary_ctx.get()

        @pytest.mark.asyncio
        async def test_reads_the_claim_of_an_instance_signed_token(self, monkeypatch):
            monkeypatch.setattr(
                "ai_gateway.api.middleware.authentication.get_config",
                lambda: Mock(gitlab_url=self.INSTANCE),
            )
            claims = UserClaims(
                issuer=self.INSTANCE, extra={MODEL_BOUNDARY_CLAIM: _boundary_claim()}
            )

            boundary = await self._authenticate(
                claims, {MODEL_BOUNDARY_HEADER: "not json"}
            )

            assert boundary is not None
            assert not boundary.malformed
            assert boundary.levels[0].set_by == "acme"

        @pytest.mark.asyncio
        async def test_reads_the_header_beside_a_customers_dot_token(self, monkeypatch):
            monkeypatch.delenv(
                "DUO_WORKFLOW_AUTH__OIDC_CUSTOMER_PORTAL_URL", raising=False
            )
            monkeypatch.delenv("AIGW_CUSTOMER_PORTAL_URL", raising=False)
            monkeypatch.setattr(
                "ai_gateway.api.middleware.authentication.get_config",
                lambda: Mock(gitlab_url=self.INSTANCE),
            )
            claims = UserClaims(issuer="https://customers.gitlab.com")
            header = json.dumps(
                {
                    MODEL_BOUNDARY_CLAIM: _boundary_claim(
                        {"set_by": "instance", "policy_version": 4}
                    )
                }
            )

            boundary = await self._authenticate(claims, {MODEL_BOUNDARY_HEADER: header})

            assert boundary is not None
            assert boundary.levels[0].policy_version == 4

        @pytest.mark.asyncio
        async def test_no_claim_leaves_the_request_without_a_boundary(
            self, monkeypatch
        ):
            monkeypatch.setattr(
                "ai_gateway.api.middleware.authentication.get_config",
                lambda: Mock(gitlab_url=self.INSTANCE),
            )
            model_boundary_ctx.set(parse_model_boundary(_boundary_claim()))

            assert (
                await self._authenticate(UserClaims(issuer=self.INSTANCE), {}) is None
            )

    @pytest.mark.parametrize(
        "boundary",
        [
            _boundary_claim(
                {"set_by": "instance", "policy_version": 5, "countries": ["CN"]}
            ),
            _boundary_claim(
                {"set_by": "instance", "policy_version": 5}, gitlab_hosted=False
            ),
        ],
        ids=["country-block", "gitlab-hosted-off"],
    )
    def test_prompt_init_leaves_amazon_q_outside_the_boundary(self, boundary):
        model_factory = Mock()
        registry = LocalPromptRegistry.from_local_yaml(
            prompt_template_factories={},
            model_factories={ModelClassProvider.AMAZON_Q: model_factory},
            internal_event_client=Mock(),
            model_limits=ConfigModelLimits(),
        )
        definition = ModelSelectionConfig.instance().get_model("amazon_q")
        metadata = AmazonQModelMetadata(llm_definition=definition, **BOUNDARY_AMAZON_Q)
        model_boundary_ctx.set(parse_model_boundary(boundary))

        try:
            # The mock model fails the Prompt's own validation, after the check has passed it to the factory.
            with suppress(ValidationError):
                registry.get("chat/explain_code", None, model_metadata=metadata)
            model_factory.assert_called_once()
        finally:
            model_boundary_ctx.set(None)

    class TestLegacyCodeGenerations:
        """``/v2/code/generations`` without a ``prompt_id`` builds no Prompt, so each branch checks the boundary
        itself."""

        @staticmethod
        def _build(provider: Optional[KindModelProvider], name: Optional[str]):
            factories = {"anthropic": Mock(), "litellm": Mock()}
            payload = Mock(
                prompt_id=None,
                model_provider=provider,
                model_name=name,
                model_endpoint="http://127.0.0.1:9/v1",
                model_api_key="",
            )
            _build_code_generations(
                payload,
                Mock(),
                Mock(),
                factories["anthropic"],
                factories["litellm"],
                Mock(),
                Mock(),
                Mock(),
            )
            return factories

        BRANCHES = [
            pytest.param(
                KindModelProvider.ANTHROPIC,
                "claude-sonnet-4-5",
                "anthropic",
                _boundary_claim(
                    {"set_by": "acme", "policy_version": 7, "families": ["GPT"]}
                ),
                "boundary.family",
                id="anthropic",
            ),
            pytest.param(
                KindModelProvider.LITELLM,
                "mistral",
                "litellm",
                _boundary_claim(
                    {"set_by": "instance", "policy_version": 5}, self_hosted=False
                ),
                "boundary.self_hosted",
                id="litellm",
            ),
        ]

        @pytest.mark.parametrize(
            ("provider", "name", "branch", "boundary", "rule"), BRANCHES
        )
        def test_each_branch_is_refused_before_its_model_is_built(
            self, provider, name, branch, boundary, rule
        ):
            model_boundary_ctx.set(parse_model_boundary(boundary))
            try:
                with pytest.raises(ModelBoundaryRefusal) as error:
                    self._build(provider, name)
            finally:
                model_boundary_ctx.set(None)

            assert (error.value.rule, error.value.requested_model) == (rule, name)

        @pytest.mark.parametrize(
            ("provider", "name", "branch", "boundary", "rule"), BRANCHES
        )
        def test_no_boundary_changes_nothing(
            self, provider, name, branch, boundary, rule
        ):
            model_boundary_ctx.set(None)

            factories = self._build(provider, name)

            factories[branch].assert_called_once()

        @pytest.mark.usefixtures("cloud_gateway")
        @pytest.mark.parametrize(
            ("provider", "name", "model"),
            [
                pytest.param(
                    KindModelProvider.ANTHROPIC,
                    "claude-sonnet-4-5",
                    "claude-sonnet-4-5",
                    id="anthropic",
                ),
                pytest.param(
                    KindModelProvider.LITELLM, "mistral", "mistral", id="litellm"
                ),
            ],
        )
        def test_any_models_block_refuses_a_model_outside_the_catalog(
            self, provider, name, model
        ):
            model_boundary_ctx.set(
                parse_model_boundary(
                    _boundary_claim(
                        {"set_by": "acme", "policy_version": 7},
                        {
                            "set_by": "acme/platform",
                            "policy_version": 9,
                            "models": ["claude_opus_5"],
                        },
                    )
                )
            )
            try:
                with pytest.raises(ModelBoundaryRefusal) as error:
                    self._build(provider, name)
            finally:
                model_boundary_ctx.set(None)

            assert (
                error.value.rule,
                error.value.set_by,
                error.value.policy_version,
            ) == (
                "boundary.model",
                "acme/platform",
                9,
            )

        @pytest.mark.usefixtures("custom_models_gateway")
        def test_a_models_block_leaves_litellm_alone_on_a_custom_models_gateway(self):
            model_boundary_ctx.set(
                parse_model_boundary(
                    _boundary_claim(
                        {
                            "set_by": "acme",
                            "policy_version": 7,
                            "models": ["claude_opus_5"],
                        }
                    )
                )
            )
            try:
                factories = self._build(KindModelProvider.LITELLM, "mistral")
            finally:
                model_boundary_ctx.set(None)

            factories["litellm"].assert_called_once()
