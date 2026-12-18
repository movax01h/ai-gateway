import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import patch

import litellm
import pytest
from langchain_core.messages import HumanMessage

from ai_gateway.models.permanent_errors import is_permanent_model_error
from ai_gateway.models.v2.chat_litellm import ChatLiteLLM
from ai_gateway.models.v2.completion_litellm import CompletionLiteLLM
from ai_gateway.prompts.base import _RETRY_STOP_AFTER_ATTEMPT, _ainvoke_with_retry

SCALING_UP_ERROR = {
    "message": (
        "Deployment is currently scaled to zero and is scaling up. "
        "Please retry your request in a few minutes."
    ),
    "code": "DEPLOYMENT_SCALING_UP",
    "type": "error",
}
OVERLOADED_ERROR = {"message": "Service temporarily unavailable", "type": "error"}


class UnavailableServer:
    """Answers every request with a 503 and counts the requests."""

    def __init__(self, error: dict):
        self.requests = 0
        server = self
        body = json.dumps({"error": error}).encode()

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                server.requests += 1
                self.rfile.read(int(self.headers.get("content-length", 0)))
                self.send_response(503)
                self.send_header("content-type", "application/json")
                self.send_header("content-length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *_args):
                pass

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self._server.server_port}/v1"
        self._thread = threading.Thread(target=self._server.serve_forever)
        self._thread.start()

    def close(self):
        self._server.shutdown()
        self._server.server_close()
        self._thread.join()


@pytest.fixture(name="unavailable_server")
def unavailable_server_fixture(request):
    server = UnavailableServer(request.param)
    yield server
    server.close()


@pytest.fixture(name="no_openai_credentials")
def no_openai_credentials_fixture(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_ADMIN_KEY", raising=False)
    monkeypatch.setattr(litellm, "api_key", None)
    monkeypatch.setattr(litellm, "openai_key", None)


def _chat_model(provider: str, **kwargs) -> ChatLiteLLM:
    return ChatLiteLLM(model="test-model", custom_llm_provider=provider, **kwargs)


def _completion_model(provider: str, **kwargs) -> CompletionLiteLLM:
    return CompletionLiteLLM(
        model="test-model",
        custom_llm_provider=provider,
        completion_type="text",
        **kwargs,
    )


def _no_backoff():
    """Fail at the first backoff, instead of sitting through a retry loop's whole budget."""
    return patch("asyncio.sleep", side_effect=AssertionError("backed off to retry"))


CHAT_INPUT = [HumanMessage("Hi")]
COMPLETION_INPUT = [HumanMessage([{"prefix": "def a", "suffix": "pass"}])]


def _error(cls, message: str) -> Exception:
    return cls(message=message, model="test-model", llm_provider="test")


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        pytest.param(
            _error(
                litellm.InternalServerError,
                "OpenAIException - Missing credentials. Please pass an `api_key`",
            ),
            True,
            id="missing_credentials",
        ),
        pytest.param(
            _error(litellm.ServiceUnavailableError, json.dumps(SCALING_UP_ERROR)),
            True,
            id="deployment_scaling_up",
        ),
        pytest.param(
            _error(litellm.InternalServerError, "Internal server error"),
            False,
            id="transient_500",
        ),
        pytest.param(
            _error(litellm.ServiceUnavailableError, json.dumps(OVERLOADED_ERROR)),
            False,
            id="transient_503",
        ),
        pytest.param(
            _error(litellm.RateLimitError, "DEPLOYMENT_SCALING_UP"),
            False,
            id="marker_on_another_error_class",
        ),
        pytest.param(ValueError("Missing credentials."), False, id="not_a_model_error"),
    ],
)
def test_is_permanent_model_error(error, expected):
    assert is_permanent_model_error(error) is expected


@pytest.mark.asyncio
@pytest.mark.usefixtures("no_openai_credentials")
@pytest.mark.parametrize(
    ("create_model", "provider", "model_input"),
    [
        pytest.param(_chat_model, "openai", CHAT_INPUT, id="chat"),
        pytest.param(
            _completion_model,
            "text-completion-openai",
            COMPLETION_INPUT,
            id="completion",
        ),
    ],
)
async def test_missing_credentials_are_not_retried(create_model, provider, model_input):
    """Drives the real SDK, whose wording is all that identifies this error, so an upgrade that rewords it fails
    here."""
    # The client is never built, so nothing is sent. The address only keeps a regression local.
    model = create_model(provider, api_base="http://127.0.0.1:1/v1")
    attempts = 0

    async def invoke():
        nonlocal attempts
        attempts += 1
        return await model.ainvoke(model_input)

    with (
        _no_backoff(),
        pytest.raises(litellm.InternalServerError, match="Missing credentials"),
    ):
        await _ainvoke_with_retry(invoke)

    assert attempts == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("unavailable_server", [SCALING_UP_ERROR], indirect=True)
@pytest.mark.parametrize(
    ("create_model", "model_input"),
    [
        pytest.param(_chat_model, CHAT_INPUT, id="chat"),
        pytest.param(_completion_model, COMPLETION_INPUT, id="completion"),
    ],
)
async def test_deployment_scaling_up_sends_one_request(
    unavailable_server, create_model, model_input
):
    """Neither the Fireworks retry loop nor the prompt retry loop around it may repeat the request."""
    model = create_model(
        "fireworks_ai", api_base=unavailable_server.url, api_key="test-key"
    )

    with (
        _no_backoff(),
        pytest.raises(litellm.ServiceUnavailableError, match="DEPLOYMENT_SCALING_UP"),
    ):
        await _ainvoke_with_retry(lambda: model.ainvoke(model_input))

    assert unavailable_server.requests == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("unavailable_server", [OVERLOADED_ERROR], indirect=True)
async def test_other_service_unavailable_errors_are_still_retried(unavailable_server):
    model = _chat_model("openai", api_base=unavailable_server.url, api_key="test-key")
    attempts = 0

    async def invoke():
        nonlocal attempts
        attempts += 1
        return await model.ainvoke(CHAT_INPUT)

    with (
        patch("asyncio.sleep"),
        pytest.raises(litellm.ServiceUnavailableError),
    ):
        await _ainvoke_with_retry(invoke)

    assert attempts == _RETRY_STOP_AFTER_ATTEMPT
