# pylint: disable=import-outside-toplevel
import asyncio
import json
from datetime import datetime, timedelta, timezone
from email.utils import format_datetime
from unittest.mock import AsyncMock, patch

import pytest
from langchain_core.tools import ToolException
from structlog.testing import capture_logs

from contract import contract_pb2
from duo_workflow_service.executor.action import ToolExceptionWithResponse
from duo_workflow_service.executor.outbox import (
    ClientStreamClosedError,
    Outbox,
    OutgoingMessageTooLargeError,
)
from duo_workflow_service.gitlab.executor_http_client import (
    RESOURCE_NOT_AVAILABLE_MESSAGE,
    ExecutorGitLabHttpClient,
    ExecutorRequestTimeoutError,
    GitLabGraphQLError,
    RetryableStatusError,
    _ExecutorClientError,
    _is_retryable_error,
    _RetryAfter,
    _WaitRetryAfter,
)
from duo_workflow_service.gitlab.http_client import GitLabHttpResponse


@pytest.fixture(autouse=True, name="mock_tenacity_sleep")
def mock_tenacity_sleep_fixture():
    """Patch asyncio.sleep to return immediately for retry wait tests.

    Retry tests back off by 3s/9s/27s. Tenacity's async sleep path calls asyncio.sleep() via a lazy import inside
    _portable_async_sleep, so patching asyncio.sleep directly is the correct interception point. This drops each retry-
    triggering test from ~39s to <5ms without affecting retry logic correctness.

    Yields the mock so tests can assert on the backoff schedule.
    """
    sleep_mock = AsyncMock(return_value=None)
    with patch("asyncio.sleep", new=sleep_mock):
        yield sleep_mock


def http_action_response(
    body: str, status_code: int = 200, headers: dict | None = None
):
    """Build the ActionResponse an executor returns for a runHTTPRequest action."""
    action_response = contract_pb2.ActionResponse()
    action_response.httpResponse.statusCode = status_code
    action_response.httpResponse.body = body
    if headers:
        action_response.httpResponse.headers.update(headers)
    return action_response


def plain_text_action_response(response: str):
    """Build the ActionResponse returned by executors that answer with plain text."""
    action_response = contract_pb2.ActionResponse()
    action_response.plainTextResponse.response = response
    return action_response


@pytest.fixture(name="client")
def client_fixture():
    outbox = Outbox()
    return ExecutorGitLabHttpClient(outbox)


@pytest.fixture(name="mock_execute_http_response")
def mock_execute_http_response_fixture():
    return AsyncMock()


@pytest.fixture(name="monkeypatch_execute_http_response")
def monkeypatch_execute_http_response_fixture(monkeypatch, mock_execute_http_response):
    monkeypatch.setattr(
        "duo_workflow_service.gitlab.executor_http_client._execute_action_and_get_action_response",
        mock_execute_http_response,
    )
    return mock_execute_http_response


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "method, path, body, params, parse_json, mock_return_value, expected_body",
    [
        (
            "GET",
            "/api/v4/projects/1",
            None,
            None,
            True,
            '{"key": "value"}',
            {"key": "value"},
        ),
        (
            "GET",
            "/api/v4/projects/1/jobs/102/trace",
            None,
            None,
            False,
            "Non-JSON response",
            "Non-JSON response",
        ),
        (
            "GET",
            "/api/v4/projects",
            None,
            {"per_page": 100},
            True,
            '{"projects": []}',
            {"projects": []},
        ),
        (
            "POST",
            "/api/v4/test",
            '{ "test": 1 }',
            None,
            True,
            '{"key": "value"}',
            {"key": "value"},
        ),
        (
            "PUT",
            "/api/v4/test",
            '{ "test": 1 }',
            None,
            True,
            '{"key": "value"}',
            {"key": "value"},
        ),
        (
            "PATCH",
            "/api/v4/test",
            '{ "test": 1 }',
            None,
            True,
            '{"key": "value"}',
            {"key": "value"},
        ),
    ],
)
async def test_executor_gitlab_http_client(
    client,
    monkeypatch_execute_http_response,
    method,
    path,
    body,
    params,
    parse_json,
    mock_return_value,
    expected_body,
):
    # ExecutorGitLabHttpClient always returns GitLabHttpResponse
    action_response = contract_pb2.ActionResponse()
    action_response.httpResponse.statusCode = 200
    action_response.httpResponse.body = mock_return_value
    monkeypatch_execute_http_response.return_value = action_response

    expected_path = path
    if params:
        from urllib.parse import urlencode

        query_string = urlencode(params)
        expected_path = f"{path}?{query_string}"

    if method == "GET":
        result = await client.aget(
            path,
            params=params,
            parse_json=parse_json,
        )
    elif method == "POST":
        result = await client.apost(path, body, parse_json=parse_json)
    elif method == "PUT":
        result = await client.aput(path, body, parse_json=parse_json)
    elif method == "PATCH":
        result = await client.apatch(path, body, parse_json=parse_json)
    else:
        pytest.fail(f"Unexpected HTTP method: {method}")
        result = None

    # Verify the action was called correctly
    monkeypatch_execute_http_response.assert_called_once()
    call_args = monkeypatch_execute_http_response.call_args[0]

    assert "outbox" in call_args[0]
    assert call_args[0]["outbox"] == client.outbox

    assert isinstance(call_args[1], contract_pb2.Action)
    assert call_args[1].runHTTPRequest.path == expected_path
    assert call_args[1].runHTTPRequest.method == method

    actual_body = call_args[1].runHTTPRequest.body
    if body is None:
        # If body is expected to be None, accept either None or empty string
        assert actual_body in (
            None,
            "",
        ), f"Expected body to be None or empty string, got: {actual_body!r}"
    else:
        assert actual_body == body

    # ExecutorGitLabHttpClient always returns GitLabHttpResponse
    assert isinstance(result, GitLabHttpResponse)
    assert result.status_code == 200
    assert result.body == expected_body


@pytest.mark.asyncio
async def test_executor_gitlab_http_client_json_decode_error(
    client,
    monkeypatch_execute_http_response,
):
    # Setup non-JSON response
    invalid_json = "This is not valid JSON"

    action_response = contract_pb2.ActionResponse()
    action_response.httpResponse.statusCode = 200
    action_response.httpResponse.body = invalid_json
    monkeypatch_execute_http_response.return_value = action_response

    # Call with parse_json=True to trigger JSON decode error
    result = await client.aget("/api/v4/test", parse_json=True)

    # Should return empty dict when JSON parsing fails
    assert isinstance(result, GitLabHttpResponse)
    assert result.status_code == 200
    assert result.body == {}


@pytest.mark.asyncio
async def test_executor_gitlab_http_client_with_object_hook(
    client,
    monkeypatch_execute_http_response,
):
    # Setup a JSON string that will be decoded
    json_str = '{"key": "value", "nested": {"id": 1}}'

    action_response = contract_pb2.ActionResponse()
    action_response.httpResponse.statusCode = 200
    action_response.httpResponse.body = json_str
    monkeypatch_execute_http_response.return_value = action_response

    # Create a simple object hook
    def custom_hook(obj):
        if "id" in obj:
            obj["id"] = f"ID-{obj['id']}"
        return obj

    # Call with the object hook
    result = await client.aget("/api/v4/test", parse_json=True, object_hook=custom_hook)

    # Check that the hook was applied
    assert isinstance(result, GitLabHttpResponse)
    assert result.status_code == 200
    assert result.body["key"] == "value"
    assert result.body["nested"]["id"] == "ID-1"


@pytest.mark.asyncio
async def test_graphql_basic_query(client, monkeypatch_execute_http_response):
    mock_response = json.dumps(
        {
            "data": {
                "group": {
                    "name": "Test Group",
                    "projects": {
                        "nodes": [
                            {"id": "gid://gitlab/Project/1", "name": "Project 1"},
                            {"id": "gid://gitlab/Project/2", "name": "Project 2"},
                        ]
                    },
                }
            }
        }
    )
    monkeypatch_execute_http_response.return_value = http_action_response(mock_response)

    query = """
    query GetGroupProjects($fullPath: ID!) {
        group(fullPath: $fullPath) {
            name
            projects {
                nodes {
                    id
                    name
                }
            }
        }
    }
    """
    variables = {"fullPath": "test-group"}

    result = await client.graphql(query, variables)

    assert result["group"]["name"] == "Test Group"
    assert len(result["group"]["projects"]["nodes"]) == 2
    assert result["group"]["projects"]["nodes"][0]["name"] == "Project 1"

    monkeypatch_execute_http_response.assert_called_once()
    call_args = monkeypatch_execute_http_response.call_args[0]

    assert call_args[0]["outbox"] == client.outbox

    http_request = call_args[1].runHTTPRequest
    assert http_request.path == "/api/graphql"
    assert http_request.method == "POST"

    payload = json.loads(http_request.body)
    assert payload["query"] == query
    assert payload["variables"] == variables


@pytest.mark.asyncio
async def test_graphql_without_variables(client, monkeypatch_execute_http_response):
    mock_response = json.dumps(
        {
            "data": {
                "currentUser": {"username": "test-user", "email": "test@example.com"}
            }
        }
    )
    monkeypatch_execute_http_response.return_value = http_action_response(mock_response)

    query = """
    query {
        currentUser {
            username
            email
        }
    }
    """

    result = await client.graphql(query)

    assert result["currentUser"]["username"] == "test-user"
    assert result["currentUser"]["email"] == "test@example.com"

    monkeypatch_execute_http_response.assert_called_once()
    call_args = monkeypatch_execute_http_response.call_args[0]

    http_request = call_args[1].runHTTPRequest
    assert http_request.path == "/api/graphql"
    assert http_request.method == "POST"

    payload = json.loads(http_request.body)
    assert payload["query"] == query
    assert payload["variables"] == {}  # Empty variables object


@pytest.mark.asyncio
async def test_graphql_invalid_json_response(client, monkeypatch_execute_http_response):
    monkeypatch_execute_http_response.return_value = http_action_response(
        "This is not valid JSON"
    )

    # Define query
    query = """
    query {
        currentUser {
            username
        }
    }
    """

    with pytest.raises(Exception) as excinfo:
        await client.graphql(query)

    assert "Invalid JSON response from GraphQL" in str(excinfo.value)


@pytest.mark.asyncio
async def test_graphql_with_errors(client, monkeypatch_execute_http_response):
    mock_response = json.dumps(
        {
            "errors": [
                {
                    "message": "Access denied",
                    "locations": [{"line": 2, "column": 3}],
                    "path": ["group"],
                }
            ],
            "data": None,
        }
    )
    monkeypatch_execute_http_response.return_value = http_action_response(mock_response)

    query = """
    query {
        group(fullPath: "private-group") {
            name
        }
    }
    """

    with pytest.raises(GitLabGraphQLError) as excinfo:
        await client.graphql(query)

    assert "GraphQL errors" in str(excinfo.value)
    assert "Access denied" in str(excinfo.value)
    assert excinfo.value.errors[0]["message"] == "Access denied"
    assert not excinfo.value.is_resource_not_available()


@pytest.mark.asyncio
async def test_executor_gitlab_http_client_success(
    client, monkeypatch_execute_http_response
):
    action_response = contract_pb2.ActionResponse()
    action_response.httpResponse.statusCode = 200
    action_response.httpResponse.body = '{"key": "value"}'

    monkeypatch_execute_http_response.return_value = action_response

    result = await client.aget("/api/v4/test", parse_json=True)

    expected_response = GitLabHttpResponse(
        status_code=200,
        body={"key": "value"},
    )

    assert isinstance(result, GitLabHttpResponse)
    assert result.status_code == expected_response.status_code
    assert result.body == expected_response.body

    monkeypatch_execute_http_response.assert_called_once()


@pytest.mark.asyncio
async def test_executor_gitlab_http_client_http_connection_error(
    client, monkeypatch_execute_http_response
):
    """Test that non-retryable ToolExceptions propagate immediately."""
    monkeypatch_execute_http_response.side_effect = ToolException("Permission denied")

    with pytest.raises(ToolException, match="Permission denied"):
        await client.aget("/api/v4/test")

    monkeypatch_execute_http_response.assert_called_once()


@pytest.mark.asyncio
async def test_http_call_retries_on_timeout_and_succeeds(
    client, monkeypatch_execute_http_response
):
    """Test that _call retries when the executor returns a timeout ToolException."""
    success_response = contract_pb2.ActionResponse()
    success_response.httpResponse.statusCode = 200
    success_response.httpResponse.body = '{"key": "value"}'

    monkeypatch_execute_http_response.side_effect = [
        ToolException("HTTP action error: request timed out"),
        success_response,
    ]

    with patch("duo_workflow_service.gitlab.executor_http_client.logger"):
        result = await client.aget("/api/v4/test")

    assert result.status_code == 200
    assert result.body == {"key": "value"}
    assert monkeypatch_execute_http_response.call_count == 2


@pytest.mark.asyncio
async def test_http_call_exhausts_retries_on_repeated_timeouts(
    client, monkeypatch_execute_http_response
):
    """Test that _call raises after all retry attempts are exhausted."""
    monkeypatch_execute_http_response.side_effect = ToolException(
        "HTTP action error: request timed out"
    )

    with patch("duo_workflow_service.gitlab.executor_http_client.logger"):
        with pytest.raises(ToolException, match="request timed out"):
            await client.aget("/api/v4/test")

    assert monkeypatch_execute_http_response.call_count == 4


@pytest.mark.asyncio
async def test_http_call_does_not_retry_non_timeout_errors(
    client, monkeypatch_execute_http_response
):
    """Test that _call does NOT retry for non-timeout errors."""
    monkeypatch_execute_http_response.side_effect = ToolException("Permission denied")

    with pytest.raises(ToolException, match="Permission denied"):
        await client.aget("/api/v4/test")

    monkeypatch_execute_http_response.assert_called_once()


@pytest.mark.asyncio
async def test_http_call_retries_on_asyncio_timeout_and_succeeds(
    client, monkeypatch_execute_http_response
):
    """Test that _call retries when the executor raises asyncio.TimeoutError directly."""
    success_response = contract_pb2.ActionResponse()
    success_response.httpResponse.statusCode = 200
    success_response.httpResponse.body = '{"key": "value"}'

    monkeypatch_execute_http_response.side_effect = [
        asyncio.TimeoutError(),
        success_response,
    ]

    with patch("duo_workflow_service.gitlab.executor_http_client.logger"):
        result = await client.aget("/api/v4/test")

    assert result.status_code == 200
    assert result.body == {"key": "value"}
    assert monkeypatch_execute_http_response.call_count == 2


@pytest.mark.asyncio
async def test_graphql_retries_on_timeout_and_succeeds(
    client, monkeypatch_execute_http_response
):
    """Test that graphql retries when asyncio.TimeoutError is raised."""
    success_response = json.dumps({"data": {"currentUser": {"username": "alice"}}})

    call_count = 0

    async def side_effect(*_args, **_kwargs):
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            raise asyncio.TimeoutError()
        return http_action_response(success_response)

    monkeypatch_execute_http_response.side_effect = side_effect

    with patch("duo_workflow_service.gitlab.executor_http_client.logger"):
        result = await client.graphql("{ currentUser { username } }")

    assert result["currentUser"]["username"] == "alice"
    assert call_count == 2


@pytest.mark.asyncio
async def test_graphql_exhausts_retries_on_repeated_timeouts(
    client, monkeypatch_execute_http_response
):
    """Test that graphql raises after all retry attempts are exhausted."""
    monkeypatch_execute_http_response.side_effect = asyncio.TimeoutError()

    with patch("duo_workflow_service.gitlab.executor_http_client.logger"):
        with pytest.raises(Exception, match="GraphQL request timed out"):
            await client.graphql("{ currentUser { username } }")

    assert monkeypatch_execute_http_response.call_count == 4


@pytest.mark.asyncio
async def test_graphql_makes_one_attempt_when_retries_are_off(
    client, monkeypatch_execute_http_response
):
    monkeypatch_execute_http_response.side_effect = asyncio.TimeoutError()

    with pytest.raises(Exception, match="GraphQL request timed out after 5.0 seconds"):
        await client.graphql(
            "{ currentUser { username } }", timeout=5.0, retry_transient_errors=False
        )

    assert monkeypatch_execute_http_response.call_count == 1


# ---------------------------------------------------------------------------
# Tests for the DWS-side timeout on REST calls
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "method_name, kwargs",
    [
        ("aget", {"path": "/api/v4/test"}),
        ("apost", {"path": "/api/v4/test", "body": "{}"}),
    ],
)
async def test_rest_call_fails_at_once_when_client_stream_is_closed(
    mock_tenacity_sleep: AsyncMock, method_name: str, kwargs: dict
):
    """A request made after the client stream closed is never sent, retried or timed out."""
    client = ExecutorGitLabHttpClient(Outbox(), rest_timeout=60)
    client.outbox.mark_client_stream_closed()

    with pytest.raises(ClientStreamClosedError):
        await getattr(client, method_name)(**kwargs)

    assert client.outbox._queue.empty()
    mock_tenacity_sleep.assert_not_awaited()


@pytest.mark.asyncio
async def test_pending_rest_call_fails_when_client_stream_closes(
    mock_tenacity_sleep: AsyncMock,
):
    """A request already waiting on the executor fails as soon as the client stream closes, without waiting out its
    timeout."""
    client = ExecutorGitLabHttpClient(Outbox(), rest_timeout=60)
    request = asyncio.create_task(client.apost(path="/api/v4/test", body="{}"))
    # The action reaching the queue means the request is now waiting for a response.
    await client.outbox.get()

    client.outbox.mark_client_stream_closed()

    with pytest.raises(ClientStreamClosedError):
        await asyncio.wait_for(request, timeout=1)
    mock_tenacity_sleep.assert_not_awaited()
    assert client.outbox._action_response == {}


@pytest.fixture(name="silent_executor_client")
def silent_executor_client_fixture() -> ExecutorGitLabHttpClient:
    """A client whose executor never answers, with a short timeout to keep the test fast."""
    return ExecutorGitLabHttpClient(Outbox(), rest_timeout=0.01)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "method_name, kwargs, method, attempts",
    [
        # Safe methods are retried on timeout.
        ("aget", {"path": "/api/v4/test", "params": {"q": "secret"}}, "GET", 4),
        # A timed-out write has most likely already reached Rails, so retrying it
        # could duplicate it: the timeout surfaces after one attempt.
        ("apost", {"path": "/api/v4/test", "body": "{}"}, "POST", 1),
        ("aput", {"path": "/api/v4/test", "body": "{}"}, "PUT", 1),
        ("apatch", {"path": "/api/v4/test", "body": "{}"}, "PATCH", 1),
    ],
)
async def test_rest_call_times_out_when_executor_never_answers(
    silent_executor_client: ExecutorGitLabHttpClient,
    mock_tenacity_sleep: AsyncMock,
    method_name: str,
    kwargs: dict,
    method: str,
    attempts: int,
):
    """An executor that never answers a REST request is timed out per attempt, retried for safe methods only, then
    surfaced, and no timed-out request is left registered in the outbox."""
    with (
        patch("duo_workflow_service.gitlab.executor_http_client.logger"),
        patch(
            "duo_workflow_service.gitlab.executor_http_client.get_workflow_id",
            return_value="wf-1",
        ),
        capture_logs() as cap_logs,
    ):
        with pytest.raises(ExecutorRequestTimeoutError) as exc_info:
            await getattr(silent_executor_client, method_name)(**kwargs)

    assert isinstance(exc_info.value, ToolException)
    assert exc_info.value.method == method
    assert exc_info.value.path == "/api/v4/test"
    assert "timed out after 0.01 seconds" in str(exc_info.value)
    # Every attempt is sent to the executor, and every one times out.
    outbox = silent_executor_client.outbox
    assert outbox._queue.qsize() == attempts
    assert mock_tenacity_sleep.await_count == attempts - 1
    assert outbox._action_response == {}
    assert outbox._legacy_action_response == {}
    timeouts = [
        log for log in cap_logs if log["event"] == "Executor HTTP request timed out"
    ]
    assert (
        timeouts
        == [
            {
                "event": "Executor HTTP request timed out",
                "log_level": "warning",
                "workflow_id": "wf-1",
                "method": method,
                # Logged without the query string.
                "path": "/api/v4/test",
                "timeout_s": 0.01,
            }
        ]
        * attempts
    )


@pytest.mark.asyncio
async def test_rest_call_uses_its_own_timeout(mock_tenacity_sleep: AsyncMock):
    client = ExecutorGitLabHttpClient(Outbox(), rest_timeout=60)

    with patch("duo_workflow_service.gitlab.executor_http_client.logger"):
        with pytest.raises(
            ExecutorRequestTimeoutError, match="timed out after 0.01 seconds"
        ):
            await client.apost(path="/api/v4/test", body="{}", timeout=0.01)

    assert client.outbox._queue.qsize() == 1
    assert client.outbox._action_response == {}


@pytest.mark.asyncio
async def test_rest_call_makes_one_attempt_when_retries_are_off(
    client, monkeypatch_execute_http_response, mock_tenacity_sleep: AsyncMock
):
    monkeypatch_execute_http_response.return_value = http_action_response(
        "Service Unavailable", status_code=503
    )

    with patch("duo_workflow_service.gitlab.executor_http_client.logger"):
        result = await client.apost(
            "/api/v4/test",
            body="{}",
            parse_json=False,
            retry_transient_errors=False,
        )

    assert result.status_code == 503
    assert result.body == "Service Unavailable"
    assert monkeypatch_execute_http_response.call_count == 1
    mock_tenacity_sleep.assert_not_awaited()


@pytest.mark.asyncio
async def test_graphql_timeout_deregisters_request_from_outbox(
    silent_executor_client: ExecutorGitLabHttpClient,
):
    """A GraphQL attempt that times out leaves no request registered in the outbox."""
    with patch("duo_workflow_service.gitlab.executor_http_client.logger"):
        with pytest.raises(Exception, match="GraphQL request timed out"):
            await silent_executor_client.graphql(
                "{ currentUser { username } }", timeout=0.01
            )

    outbox = silent_executor_client.outbox
    assert outbox._queue.qsize() == 4
    assert outbox._action_response == {}
    assert outbox._legacy_action_response == {}


@pytest.mark.asyncio
async def test_rest_retry_receives_legacy_response_after_timeout():
    """A legacy executor that doesn't echo ``requestID`` has its response delivered to the retry, not to the timed-out
    attempt it would otherwise be matched with."""
    outbox = Outbox()
    client = ExecutorGitLabHttpClient(outbox, rest_timeout=0.01)

    with patch("duo_workflow_service.gitlab.executor_http_client.logger"):
        request = asyncio.create_task(client.aget("/api/v4/test"))

        timed_out = await outbox.get()
        # The first attempt's timeout is already running; give the retry time to be answered.
        client._rest_timeout = 5.0
        retry = await outbox.get()

        assert timed_out.requestID not in outbox._action_response
        assert timed_out.requestID not in outbox._legacy_action_response
        assert list(outbox._legacy_action_response) == [retry.requestID]

        legacy_response = http_action_response('{"key": "value"}')
        outbox.set_action_response(
            contract_pb2.ClientEvent(actionResponse=legacy_response)
        )
        result = await request

    assert result.status_code == 200
    assert result.body == {"key": "value"}
    assert outbox._action_response == {}
    assert outbox._legacy_action_response == {}


@pytest.mark.asyncio
async def test_rest_call_retries_after_executor_timeout_and_succeeds(
    client, monkeypatch_execute_http_response
):
    """A GET attempt that times out on the DWS side is retried like any other timeout."""

    responses = iter([None, http_action_response('{"key": "value"}')])

    async def first_attempt_never_answered(*_args, **_kwargs):
        response = next(responses)
        if response is None:
            await asyncio.Event().wait()
        return response

    monkeypatch_execute_http_response.side_effect = first_attempt_never_answered
    client._rest_timeout = 0.01

    with patch("duo_workflow_service.gitlab.executor_http_client.logger"):
        result = await client.aget("/api/v4/test")

    assert result.status_code == 200
    assert result.body == {"key": "value"}
    assert monkeypatch_execute_http_response.call_count == 2


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "method_name, kwargs",
    [
        ("apost", {"path": "/api/v4/test", "body": "{}"}),
        ("apatch", {"path": "/api/v4/test", "body": "{}"}),
    ],
)
async def test_rest_write_retries_on_5xx_but_not_after_timeout(
    client, monkeypatch_execute_http_response, method_name: str, kwargs: dict
):
    """A write is still retried on a 5xx response, but a DWS-side timeout surfaces at once without a retry."""

    # A 503, then an attempt the executor never answers, then a success that must not be reached.
    responses = iter(
        [http_action_response("{}", status_code=503), None, http_action_response("{}")]
    )

    async def answer(*_args, **_kwargs):
        response = next(responses)
        if response is None:
            await asyncio.Event().wait()
        return response

    monkeypatch_execute_http_response.side_effect = answer
    client._rest_timeout = 0.01

    with patch("duo_workflow_service.gitlab.executor_http_client.logger"):
        with pytest.raises(ExecutorRequestTimeoutError):
            await getattr(client, method_name)(**kwargs)

    # The 503 is retried; the timeout of the retry is not.
    assert monkeypatch_execute_http_response.call_count == 2


@pytest.mark.parametrize(
    "env, expected",
    [({}, 60.0), ({"DUO_WORKFLOW_EXECUTOR_HTTP__REST_TIMEOUT_SECONDS": "5"}, 5.0)],
)
def test_rest_timeout_is_configurable(monkeypatch, env: dict, expected: float):
    monkeypatch.delenv(
        "DUO_WORKFLOW_EXECUTOR_HTTP__REST_TIMEOUT_SECONDS", raising=False
    )
    for name, value in env.items():
        monkeypatch.setenv(name, value)

    assert ExecutorGitLabHttpClient(Outbox())._rest_timeout == expected


# ---------------------------------------------------------------------------
# Tests for _is_retryable_error
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "exc, expected",
    [
        (asyncio.TimeoutError(), True),
        (RetryableStatusError(500, "Internal Server Error", {}), True),
        (RetryableStatusError(503, "Service Unavailable", {}), True),
        (Exception("HTTP action error: request timed out"), True),
        (Exception("GraphQL request timed out after 10.0 seconds"), True),
        (ExecutorRequestTimeoutError("GET", "/api/v4/test", 60.0), True),
        (ExecutorRequestTimeoutError("HEAD", "/api/v4/test", 60.0), True),
        (ExecutorRequestTimeoutError("OPTIONS", "/api/v4/test", 60.0), True),
        (ExecutorRequestTimeoutError("get", "/api/v4/test", 60.0), True),
        (ExecutorRequestTimeoutError("POST", "/api/v4/test", 60.0), False),
        (ExecutorRequestTimeoutError("PUT", "/api/v4/test", 60.0), False),
        (ExecutorRequestTimeoutError("PATCH", "/api/v4/test", 60.0), False),
        (ExecutorRequestTimeoutError("DELETE", "/api/v4/test", 60.0), False),
        (ToolException("HTTP action error: connection refused"), True),
        (ToolException("HTTP action error: connection reset by peer"), True),
        (ToolException("HTTP action error: broken pipe"), True),
        (ToolException("HTTP action error: network unreachable"), True),
        (
            ToolException("HTTP action error: failed to establish a new connection"),
            True,
        ),
        (
            _ExecutorClientError(
                ToolExceptionWithResponse(
                    "HTTP action error: read ECONNRESET", server_error="read ECONNRESET"
                ),
                retryable=True,
            ),
            True,
        ),
        # Only the flag decides, not the network keywords in the message.
        (
            _ExecutorClientError(
                ToolExceptionWithResponse(
                    "HTTP action error: request timed out",
                    server_error="request timed out",
                ),
                retryable=False,
            ),
            False,
        ),
        (ToolException("Permission denied"), False),
        (ToolException("Access denied"), False),
        (ToolException("Not found"), False),
        (Exception("JSON decode error"), False),
    ],
)
def test_is_retryable_error(exc, expected):
    assert _is_retryable_error(exc) == expected


# ---------------------------------------------------------------------------
# Tests for 5xx retry behaviour in _call
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_http_call_retries_on_500_and_succeeds(
    client, monkeypatch_execute_http_response
):
    """Test that _call retries when the executor returns a 500 status code."""
    error_response = contract_pb2.ActionResponse()
    error_response.httpResponse.statusCode = 500
    error_response.httpResponse.body = "Internal Server Error"

    success_response = contract_pb2.ActionResponse()
    success_response.httpResponse.statusCode = 200
    success_response.httpResponse.body = '{"key": "value"}'

    monkeypatch_execute_http_response.side_effect = [error_response, success_response]

    with patch("duo_workflow_service.gitlab.executor_http_client.logger"):
        result = await client.aget("/api/v4/test")

    assert result.status_code == 200
    assert result.body == {"key": "value"}
    assert monkeypatch_execute_http_response.call_count == 2


@pytest.mark.asyncio
async def test_http_call_retries_on_503_and_succeeds(
    client, monkeypatch_execute_http_response
):
    """Test that _call retries when the executor returns a 503 status code."""
    error_response = contract_pb2.ActionResponse()
    error_response.httpResponse.statusCode = 503
    error_response.httpResponse.body = "Service Unavailable"

    success_response = contract_pb2.ActionResponse()
    success_response.httpResponse.statusCode = 200
    success_response.httpResponse.body = '{"result": "ok"}'

    monkeypatch_execute_http_response.side_effect = [error_response, success_response]

    with patch("duo_workflow_service.gitlab.executor_http_client.logger"):
        result = await client.aget("/api/v4/test")

    assert result.status_code == 200
    assert result.body == {"result": "ok"}
    assert monkeypatch_execute_http_response.call_count == 2


@pytest.mark.asyncio
async def test_http_call_exhausts_retries_on_repeated_500s(
    client, monkeypatch_execute_http_response
):
    """Test that _call returns a 500 GitLabHttpResponse after all retries are exhausted."""
    error_response = contract_pb2.ActionResponse()
    error_response.httpResponse.statusCode = 500
    error_response.httpResponse.body = "Internal Server Error"

    monkeypatch_execute_http_response.return_value = error_response

    with patch("duo_workflow_service.gitlab.executor_http_client.logger"):
        result = await client.aget("/api/v4/test", parse_json=False)

    assert isinstance(result, GitLabHttpResponse)
    assert result.status_code == 500
    assert result.body == "Internal Server Error"
    assert monkeypatch_execute_http_response.call_count == 4


@pytest.mark.asyncio
async def test_http_call_exhausts_retries_on_repeated_500s_with_json_body(
    client, monkeypatch_execute_http_response
):
    """Test that _call returns a parsed-JSON body when parse_json=True and retries are exhausted."""
    error_response = contract_pb2.ActionResponse()
    error_response.httpResponse.statusCode = 500
    error_response.httpResponse.body = '{"error": "Internal Server Error"}'

    monkeypatch_execute_http_response.return_value = error_response

    with patch("duo_workflow_service.gitlab.executor_http_client.logger"):
        result = await client.aget("/api/v4/test")  # parse_json=True by default

    assert isinstance(result, GitLabHttpResponse)
    assert result.status_code == 500
    assert result.body == {"error": "Internal Server Error"}
    assert monkeypatch_execute_http_response.call_count == 4


@pytest.mark.asyncio
@pytest.mark.parametrize("status_code", [400, 403, 404, 422])
async def test_http_call_does_not_retry_non_retryable_4xx_errors(
    client, monkeypatch_execute_http_response, status_code
):
    """Test that _call does NOT retry 4xx client errors other than 401 and 429."""
    error_response = contract_pb2.ActionResponse()
    error_response.httpResponse.statusCode = status_code
    error_response.httpResponse.body = '{"message": "Client error"}'

    monkeypatch_execute_http_response.return_value = error_response

    result = await client.aget("/api/v4/test")

    assert result.status_code == status_code
    monkeypatch_execute_http_response.assert_called_once()


@pytest.mark.asyncio
async def test_http_call_retries_on_401_and_succeeds(
    client, monkeypatch_execute_http_response
):
    """_call retries a 401, which is transient while a read replica lags behind the primary.

    The same OAuth token succeeds once the replica catches up, so retrying turns a failed checkpoint or audit-event POST
    into a successful one.
    """
    unauthorized_response = contract_pb2.ActionResponse()
    unauthorized_response.httpResponse.statusCode = 401
    unauthorized_response.httpResponse.body = '{"message": "401 Unauthorized"}'

    success_response = contract_pb2.ActionResponse()
    success_response.httpResponse.statusCode = 201
    success_response.httpResponse.body = '{"id": 1}'

    monkeypatch_execute_http_response.side_effect = [
        unauthorized_response,
        success_response,
    ]

    with patch("duo_workflow_service.gitlab.executor_http_client.logger"):
        result = await client.apost(
            "/api/v4/ai/duo_workflows/workflows/1/checkpoints", body="{}"
        )

    assert result.status_code == 201
    assert result.body == {"id": 1}
    assert monkeypatch_execute_http_response.call_count == 2


@pytest.mark.asyncio
async def test_http_call_exhausts_retries_on_repeated_401s(
    client, monkeypatch_execute_http_response
):
    """A genuinely expired or revoked token keeps returning 401 and is surfaced to the caller."""
    unauthorized_response = contract_pb2.ActionResponse()
    unauthorized_response.httpResponse.statusCode = 401
    unauthorized_response.httpResponse.body = '{"message": "401 Unauthorized"}'

    monkeypatch_execute_http_response.return_value = unauthorized_response

    with patch("duo_workflow_service.gitlab.executor_http_client.logger"):
        result = await client.aget("/api/v4/test")

    assert isinstance(result, GitLabHttpResponse)
    assert result.status_code == 401
    assert result.body == {"message": "401 Unauthorized"}
    assert monkeypatch_execute_http_response.call_count == 4


# ---------------------------------------------------------------------------
# Tests for network-error retry behaviour in _call
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_http_call_retries_on_connection_refused_and_succeeds(
    client, monkeypatch_execute_http_response
):
    """Test that _call retries when a connection-refused ToolException is raised."""
    success_response = contract_pb2.ActionResponse()
    success_response.httpResponse.statusCode = 200
    success_response.httpResponse.body = '{"key": "value"}'

    monkeypatch_execute_http_response.side_effect = [
        ToolException("HTTP action error: connection refused"),
        success_response,
    ]

    with patch("duo_workflow_service.gitlab.executor_http_client.logger"):
        result = await client.aget("/api/v4/test")

    assert result.status_code == 200
    assert result.body == {"key": "value"}
    assert monkeypatch_execute_http_response.call_count == 2


@pytest.mark.asyncio
async def test_http_call_exhausts_retries_on_repeated_network_errors(
    client, monkeypatch_execute_http_response
):
    """Test that _call raises after all retries are exhausted on network errors."""
    monkeypatch_execute_http_response.side_effect = ToolException(
        "HTTP action error: connection reset by peer"
    )

    with patch("duo_workflow_service.gitlab.executor_http_client.logger"):
        with pytest.raises(ToolException, match="connection reset by peer"):
            await client.aget("/api/v4/test")

    assert monkeypatch_execute_http_response.call_count == 4


# ---------------------------------------------------------------------------
# Tests for network-error retry behaviour in graphql
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_graphql_retries_on_network_error_and_succeeds(
    client, monkeypatch_execute_http_response
):
    """Test that graphql retries when a network ToolException is raised."""
    success_response = json.dumps({"data": {"currentUser": {"username": "bob"}}})

    call_count = 0

    async def side_effect(*_args, **_kwargs):
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            raise ToolException("HTTP action error: connection refused")
        return http_action_response(success_response)

    monkeypatch_execute_http_response.side_effect = side_effect

    with patch("duo_workflow_service.gitlab.executor_http_client.logger"):
        result = await client.graphql("{ currentUser { username } }")

    assert result["currentUser"]["username"] == "bob"
    assert call_count == 2


@pytest.mark.asyncio
async def test_graphql_exhausts_retries_on_repeated_network_errors(
    client, monkeypatch_execute_http_response
):
    """Test that graphql raises after all retries are exhausted on network errors."""
    monkeypatch_execute_http_response.side_effect = ToolException(
        "HTTP action error: connection reset by peer"
    )

    with patch("duo_workflow_service.gitlab.executor_http_client.logger"):
        with pytest.raises(ToolException, match="connection reset by peer"):
            await client.graphql("{ currentUser { username } }")

    assert monkeypatch_execute_http_response.call_count == 4


# ---------------------------------------------------------------------------
# Tests for HTTP-status retry behaviour in graphql
#
# GitLab answers `/api/graphql` with HTTP 401 and a body of
# `{"errors":[{"message":"Invalid token"}]}` when a Duo Agent Platform OAuth
# token is temporarily invisible to a lagging Postgres read replica.  Without a
# retry this surfaced as an unrecoverable `GraphQL errors: [...]` and killed the
# whole flow.
# ---------------------------------------------------------------------------


INVALID_TOKEN_BODY = json.dumps({"errors": [{"message": "Invalid token"}]})


@pytest.mark.asyncio
@pytest.mark.parametrize("status_code", [401, 500, 503])
async def test_graphql_retries_on_retryable_status_and_succeeds(
    client, monkeypatch_execute_http_response, status_code
):
    """Graphql retries retryable HTTP statuses and returns the eventual success."""
    monkeypatch_execute_http_response.side_effect = [
        http_action_response(INVALID_TOKEN_BODY, status_code=status_code),
        http_action_response(
            json.dumps({"data": {"currentUser": {"username": "carol"}}})
        ),
    ]

    with patch("duo_workflow_service.gitlab.executor_http_client.logger"):
        result = await client.graphql("{ currentUser { username } }")

    assert result["currentUser"]["username"] == "carol"
    assert monkeypatch_execute_http_response.call_count == 2


@pytest.mark.asyncio
async def test_graphql_exhausts_retries_on_repeated_401s(
    client, monkeypatch_execute_http_response
):
    """Graphql surfaces the HTTP status once the retry budget is spent."""
    monkeypatch_execute_http_response.return_value = http_action_response(
        INVALID_TOKEN_BODY, status_code=401
    )

    with patch("duo_workflow_service.gitlab.executor_http_client.logger"):
        with pytest.raises(Exception, match="GraphQL request failed with HTTP 401"):
            await client.graphql("{ currentUser { username } }")

    assert monkeypatch_execute_http_response.call_count == 4


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "body, expected_message",
    [
        (
            json.dumps(
                {
                    "errors": [
                        {
                            "message": "Workflow not found",
                            "extensions": {"code": "WORKFLOW_NOT_FOUND"},
                        }
                    ]
                }
            ),
            "Workflow not found",
        ),
        (
            json.dumps(
                {"errors": [{"message": "You don't have permission to access this"}]}
            ),
            "You don't have permission",
        ),
    ],
)
async def test_graphql_does_not_retry_errors_returned_with_http_200(
    client, monkeypatch_execute_http_response, body, expected_message
):
    """GraphQL-level errors come back with HTTP 200 and must fail fast, not retry."""
    monkeypatch_execute_http_response.return_value = http_action_response(body)

    with pytest.raises(Exception) as excinfo:
        await client.graphql("{ currentUser { username } }")

    assert expected_message in str(excinfo.value)
    monkeypatch_execute_http_response.assert_called_once()


@pytest.mark.asyncio
async def test_graphql_does_not_retry_non_retryable_status(
    client, monkeypatch_execute_http_response
):
    """A 403 is a genuine authorization failure and must not be retried."""
    monkeypatch_execute_http_response.return_value = http_action_response(
        json.dumps({"errors": [{"message": "Forbidden"}]}), status_code=403
    )

    with pytest.raises(Exception, match="GraphQL errors"):
        await client.graphql("{ currentUser { username } }")

    monkeypatch_execute_http_response.assert_called_once()


@pytest.mark.asyncio
async def test_graphql_accepts_plain_text_response(
    client, monkeypatch_execute_http_response
):
    """Executors that answer runHTTPRequest with plainTextResponse carry no status code."""
    monkeypatch_execute_http_response.return_value = plain_text_action_response(
        json.dumps({"data": {"currentUser": {"username": "dave"}}})
    )

    result = await client.graphql("{ currentUser { username } }")

    assert result["currentUser"]["username"] == "dave"


@pytest.mark.asyncio
async def test_graphql_raises_when_response_type_missing(
    client, monkeypatch_execute_http_response
):
    """An ActionResponse with neither response type is a protocol violation."""
    monkeypatch_execute_http_response.return_value = contract_pb2.ActionResponse()

    with pytest.raises(ToolException, match="expected response fields"):
        await client.graphql("{ currentUser { username } }")


@pytest.mark.asyncio
async def test_retry_backoff_schedule_covers_replica_lag_window(
    client, monkeypatch_execute_http_response, mock_tenacity_sleep
):
    """The retry budget must be 3s/9s/27s across 4 attempts.

    GitLab pins a freshly minted OAuth token to the database primary for only 30s
    (Gitlab::Database::LoadBalancing::Sticking::EXPIRATION). These waits add 39s on top of that, so a
    replica lagging by up to ~69s no longer fails the flow.
    """
    monkeypatch_execute_http_response.return_value = http_action_response(
        INVALID_TOKEN_BODY, status_code=401
    )

    with patch("duo_workflow_service.gitlab.executor_http_client.logger"):
        with pytest.raises(Exception, match="GraphQL request failed with HTTP 401"):
            await client.graphql("{ currentUser { username } }")

    waits = [call.args[0] for call in mock_tenacity_sleep.call_args_list]

    assert waits == [3, 9, 27]
    assert monkeypatch_execute_http_response.call_count == 4


# ---------------------------------------------------------------------------
# Tests for 429 retry behaviour and Retry-After handling
#
# GitLab's throttled responder answers 429 with a `text/plain` body and a
# `Retry-After` header holding `period - (now % period)` -- the seconds left in
# the current quota window. Workhorse forwards every response header verbatim,
# so honouring it is strictly better than guessing.
# ---------------------------------------------------------------------------


THROTTLED_BODY = "Retry later\n"


@pytest.mark.parametrize(
    "value, expected",
    [
        # delta-seconds, the form GitLab sends
        ("42", 42.0),
        ("0", 0.0),
        ("  7  ", 7.0),
        # a negative delta is clamped rather than turned into a negative wait
        ("-5", 0.0),
        # an executor that joins repeated headers must not defeat parsing
        ("42, 42", 42.0),
        # absent or unparsable falls back to the exponential ladder
        ("", None),
        ("   ", None),
        ("soon", None),
        ("4.5", None),
    ],
)
def test_retry_after_parses_delta_seconds(value, expected):
    assert _RetryAfter({"Retry-After": value}).seconds() == expected


@pytest.mark.parametrize(
    "headers",
    [
        pytest.param({}, id="no-headers"),
        pytest.param({"Content-Type": "text/plain"}, id="unrelated-header"),
        pytest.param(None, id="headers-missing-entirely"),
        pytest.param("not-a-mapping", id="headers-not-a-mapping"),
    ],
)
def test_retry_after_absent_header_yields_none(headers):
    """Without a usable header there is nothing to honour, so the ladder takes over."""
    assert _RetryAfter(headers).seconds() is None


@pytest.mark.parametrize("name", ["Retry-After", "retry-after", "RETRY-AFTER"])
def test_retry_after_matches_header_name_case_insensitively(name):
    """Workhorse canonicalises the name, but other executors need not."""
    assert _RetryAfter({name: "42"}).seconds() == 42.0


def test_retry_after_parses_http_date():
    """RFC 7231 also permits an HTTP-date; handle it rather than silently ignoring it."""
    retry_at = datetime.now(timezone.utc) + timedelta(seconds=30)

    parsed = _RetryAfter(
        {"Retry-After": format_datetime(retry_at, usegmt=True)}
    ).seconds()

    assert parsed is not None
    assert 25 <= parsed <= 30


def test_retry_after_clamps_past_http_date():
    """A date already in the past means "retry now", not a negative wait."""
    retry_at = datetime.now(timezone.utc) - timedelta(seconds=30)

    parsed = _RetryAfter(
        {"Retry-After": format_datetime(retry_at, usegmt=True)}
    ).seconds()

    assert parsed == 0.0


def test_retry_after_measures_http_date_from_wait_time():
    """The date form is relative, so it must be read when we are about to sleep, not when the error was raised."""

    class _FrozenRetryAfter(_RetryAfter):
        def _now(self):
            return datetime(2026, 1, 1, tzinfo=timezone.utc)

    retry_at = datetime(2026, 1, 1, 0, 0, 42, tzinfo=timezone.utc)

    parsed = _FrozenRetryAfter(
        {"Retry-After": format_datetime(retry_at, usegmt=True)}
    ).seconds()

    assert parsed == 42.0


def test_retry_after_treats_http_date_without_timezone_as_utc():
    """RFC 7231 says an HTTP-date with no zone is UTC; a naive datetime must not be compared to an aware one."""

    class _FrozenRetryAfter(_RetryAfter):
        def _now(self):
            return datetime(2026, 1, 1, tzinfo=timezone.utc)

    parsed = _FrozenRetryAfter({"Retry-After": "Thu, 01 Jan 2026 00:00:42"}).seconds()

    assert parsed == 42.0


@pytest.mark.asyncio
async def test_http_call_retries_429_and_succeeds(
    client, monkeypatch_execute_http_response
):
    """A 429 is a rate limit, i.e. "try again later", so it must be retried."""
    monkeypatch_execute_http_response.side_effect = [
        http_action_response(THROTTLED_BODY, status_code=429),
        http_action_response('{"key": "value"}'),
    ]

    with patch("duo_workflow_service.gitlab.executor_http_client.logger"):
        result = await client.aget("/api/v4/test")

    assert result.status_code == 200
    assert result.body == {"key": "value"}
    assert monkeypatch_execute_http_response.call_count == 2


@pytest.mark.asyncio
async def test_http_call_exhausts_retries_on_repeated_429s(
    client, monkeypatch_execute_http_response
):
    """A namespace that stays over quota gets the 429 back once the budget is spent."""
    monkeypatch_execute_http_response.return_value = http_action_response(
        THROTTLED_BODY, status_code=429, headers={"Retry-After": "5"}
    )

    with patch("duo_workflow_service.gitlab.executor_http_client.logger"):
        result = await client.aget("/api/v4/test", parse_json=False)

    assert isinstance(result, GitLabHttpResponse)
    assert result.status_code == 429
    assert result.body == THROTTLED_BODY
    assert monkeypatch_execute_http_response.call_count == 4


@pytest.mark.asyncio
@pytest.mark.parametrize("header_name", ["Retry-After", "retry-after", "RETRY-AFTER"])
async def test_http_call_honours_retry_after_header(
    client, monkeypatch_execute_http_response, mock_tenacity_sleep, header_name
):
    """The server's own reset window is used instead of the exponential ladder.

    The header name is matched case-insensitively: Workhorse canonicalises it, but other executors need not.
    """
    monkeypatch_execute_http_response.side_effect = [
        http_action_response(
            THROTTLED_BODY, status_code=429, headers={header_name: "12"}
        ),
        http_action_response('{"key": "value"}'),
    ]

    with patch("duo_workflow_service.gitlab.executor_http_client.logger"):
        result = await client.aget("/api/v4/test")

    assert result.status_code == 200
    # 12s from the header, not the 3s first rung of the ladder.
    assert [call.args[0] for call in mock_tenacity_sleep.call_args_list] == [12.0]


@pytest.mark.asyncio
async def test_http_call_caps_retry_after(
    client, monkeypatch_execute_http_response, mock_tenacity_sleep
):
    """A long reset window must not stall a single call indefinitely."""
    monkeypatch_execute_http_response.side_effect = [
        http_action_response(
            THROTTLED_BODY, status_code=429, headers={"Retry-After": "600"}
        ),
        http_action_response('{"key": "value"}'),
    ]

    with patch("duo_workflow_service.gitlab.executor_http_client.logger"):
        await client.aget("/api/v4/test")

    assert [call.args[0] for call in mock_tenacity_sleep.call_args_list] == [
        _WaitRetryAfter.MAX_SECONDS
    ]


@pytest.mark.asyncio
async def test_http_call_falls_back_to_ladder_without_retry_after(
    client, monkeypatch_execute_http_response, mock_tenacity_sleep
):
    """Without the header there is nothing to honour, so the exponential ladder applies."""
    monkeypatch_execute_http_response.return_value = http_action_response(
        THROTTLED_BODY, status_code=429
    )

    with patch("duo_workflow_service.gitlab.executor_http_client.logger"):
        await client.aget("/api/v4/test", parse_json=False)

    assert [call.args[0] for call in mock_tenacity_sleep.call_args_list] == [3, 9, 27]


@pytest.mark.asyncio
async def test_retry_after_is_honoured_for_5xx_too(
    client, monkeypatch_execute_http_response, mock_tenacity_sleep
):
    """Retry-After is not specific to 429; a 503 may carry it as well."""
    monkeypatch_execute_http_response.side_effect = [
        http_action_response(
            "Service Unavailable", status_code=503, headers={"Retry-After": "8"}
        ),
        http_action_response('{"key": "value"}'),
    ]

    with patch("duo_workflow_service.gitlab.executor_http_client.logger"):
        await client.aget("/api/v4/test")

    assert [call.args[0] for call in mock_tenacity_sleep.call_args_list] == [8.0]


@pytest.mark.asyncio
async def test_timeout_retries_ignore_retry_after(
    client, monkeypatch_execute_http_response, mock_tenacity_sleep
):
    """A timeout carries no status response, so it keeps the exponential ladder."""
    monkeypatch_execute_http_response.side_effect = [
        asyncio.TimeoutError(),
        http_action_response('{"key": "value"}'),
    ]

    with patch("duo_workflow_service.gitlab.executor_http_client.logger"):
        await client.aget("/api/v4/test")

    assert [call.args[0] for call in mock_tenacity_sleep.call_args_list] == [3]


@pytest.mark.asyncio
async def test_graphql_retries_429_and_succeeds(
    client, monkeypatch_execute_http_response, mock_tenacity_sleep
):
    """Graphql() honours Retry-After on a throttled /api/graphql call."""
    monkeypatch_execute_http_response.side_effect = [
        http_action_response(
            THROTTLED_BODY, status_code=429, headers={"Retry-After": "15"}
        ),
        http_action_response(
            json.dumps({"data": {"currentUser": {"username": "eve"}}})
        ),
    ]

    with patch("duo_workflow_service.gitlab.executor_http_client.logger"):
        result = await client.graphql("{ currentUser { username } }")

    assert result["currentUser"]["username"] == "eve"
    assert [call.args[0] for call in mock_tenacity_sleep.call_args_list] == [15.0]


@pytest.mark.asyncio
async def test_graphql_exhausts_retries_on_repeated_429s(
    client, monkeypatch_execute_http_response
):
    """Graphql() surfaces the throttle once the budget is spent."""
    monkeypatch_execute_http_response.return_value = http_action_response(
        THROTTLED_BODY, status_code=429, headers={"Retry-After": "5"}
    )

    with patch("duo_workflow_service.gitlab.executor_http_client.logger"):
        with pytest.raises(Exception, match="GraphQL request failed with HTTP 429"):
            await client.graphql("{ currentUser { username } }")

    assert monkeypatch_execute_http_response.call_count == 4


@pytest.mark.asyncio
async def test_call_oversized_payload_propagates_typed_error_without_retry(client):
    """An oversized outgoing payload is permanent: no retry, no ToolException conversion - the typed error must reach
    the checkpointer so a failed save is loud."""
    error = OutgoingMessageTooLargeError("Message size too large")

    with patch(
        "duo_workflow_service.gitlab.executor_http_client._execute_action_and_get_action_response",
        new=AsyncMock(side_effect=error),
    ) as mock_execute:
        with pytest.raises(OutgoingMessageTooLargeError):
            await client.apost(path="/api/v4/test", body="{}")

    # Not classified as transient by _is_retryable_error: exactly one attempt.
    mock_execute.assert_awaited_once()


@pytest.mark.parametrize(
    "errors,expected",
    [
        ([{"message": RESOURCE_NOT_AVAILABLE_MESSAGE}], True),
        (
            [
                {"message": RESOURCE_NOT_AVAILABLE_MESSAGE},
                {"message": RESOURCE_NOT_AVAILABLE_MESSAGE},
            ],
            True,
        ),
        ([{"message": "Internal server error"}], False),
        (
            [
                {"message": RESOURCE_NOT_AVAILABLE_MESSAGE},
                {"message": "Internal server error"},
            ],
            False,
        ),
        ([], False),
    ],
)
def test_graphql_error_is_resource_not_available(errors, expected):
    assert GitLabGraphQLError(errors).is_resource_not_available() is expected


# ---------------------------------------------------------------------------
# Tests for requests the executor got no response from GitLab for (status 0)
# ---------------------------------------------------------------------------

# Requests that are safe to send again: a GET, and a POST its caller marks idempotent.
SAFE_REQUESTS = [
    pytest.param("aget", {"path": "/api/v4/test"}, id="GET"),
    pytest.param(
        "apost",
        {
            "path": "/api/v4/ai/duo_workflows/workflows/1/checkpoints",
            "body": "{}",
            "idempotent": True,
        },
        id="idempotent POST",
    ),
]

# Writes that might already have reached GitLab when the executor reports a failure.
UNSAFE_REQUESTS = [
    pytest.param("apost", {"path": "/api/v4/test", "body": "{}"}, id="POST"),
    pytest.param("aput", {"path": "/api/v4/test", "body": "{}"}, id="PUT"),
    pytest.param("apatch", {"path": "/api/v4/test", "body": "{}"}, id="PATCH"),
]

# How the Node executor reports a dropped connection under node-fetch.
NETWORK_FAILURE = (
    "request to https://gitlab.com/api/v4/test failed, reason: read ECONNRESET"
)


def client_failure_response(error: str) -> contract_pb2.ActionResponse:
    """Build the ActionResponse an executor returns when it got no response from GitLab.

    The Node executor reports status code 0, an empty body, and the reason in ``error``.
    """
    action_response = http_action_response("", status_code=0)
    action_response.httpResponse.error = error
    return action_response


@pytest.fixture(name="executor_replies")
def executor_replies_fixture(client):
    """Answer the actions ``client`` sends with the ``ActionResponse`` objects set as this mock's side effect.

    Patches the outbox rather than ``_execute_action_and_get_action_response``, so the real function turns an
    ``httpResponse.error`` into the exception the client handles.
    """
    replies = AsyncMock()

    async def answer(action):
        return contract_pb2.ClientEvent(actionResponse=await replies(action))

    with patch.object(
        client.outbox, "put_action_and_wait_for_response", side_effect=answer
    ):
        yield replies


# Failures a retry can fix, as executors report them.
TRANSIENT_FAILURES = [
    NETWORK_FAILURE,
    "request to https://gitlab.com/api/v4/test failed, reason: socket hang up",
    "request to https://gitlab.com/api/v4/test failed, reason: connect ETIMEDOUT 172.65.251.78:443",
    "request to https://gitlab.com/api/v4/test failed, reason: getaddrinfo EAI_AGAIN gitlab.com",
    "Request to https://gitlab.com/api/v4/test timed out after 15 seconds",
    "The socket connection was closed unexpectedly. For more information, pass `verbose: true` in the second "
    "argument to fetch()",
    "request timed out",
    # A request path can contain a marker, here "epipe": the reason still decides.
    "request to https://gitlab.example.com/api/v4/projects/acme%2Faws-codepipeline-demo failed, reason: read "
    "ECONNRESET",
    "Request to https://gitlab.example.com/api/v4/projects/acme%2Fepipe timed out after 30 seconds",
]


@pytest.mark.asyncio
@pytest.mark.parametrize("error", [*TRANSIENT_FAILURES, ""])
@pytest.mark.parametrize("method_name, kwargs", SAFE_REQUESTS)
async def test_client_failure_is_retried_for_safe_requests(
    client, executor_replies, method_name: str, kwargs: dict, error: str
):
    """A request that is safe to send again is retried after a transient failure, or a failure without a reason."""
    executor_replies.side_effect = [
        client_failure_response(error),
        http_action_response('{"key": "value"}'),
    ]

    with patch("duo_workflow_service.gitlab.executor_http_client.logger"):
        result = await getattr(client, method_name)(**kwargs)

    assert result.status_code == 200
    assert result.body == {"key": "value"}
    assert executor_replies.call_count == 2


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error", [*TRANSIENT_FAILURES, "read: connection reset by peer"]
)
@pytest.mark.parametrize("method_name, kwargs", UNSAFE_REQUESTS)
async def test_client_failure_is_not_retried_for_unsafe_requests(
    client, executor_replies, method_name: str, kwargs: dict, error: str
):
    """A write that might already have reached GitLab is not sent again: the executor's error surfaces at once.

    Not even when the reason matches the network keywords that other errors are retried on.
    """
    executor_replies.side_effect = [
        client_failure_response(error),
        http_action_response("{}"),
    ]

    with pytest.raises(ToolExceptionWithResponse) as raised:
        await getattr(client, method_name)(**kwargs)

    assert raised.value.server_error == error
    executor_replies.assert_called_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("method_name, kwargs", UNSAFE_REQUESTS)
async def test_client_failure_without_reason_is_not_retried_for_unsafe_requests(
    client, executor_replies, method_name: str, kwargs: dict
):
    """Without a reason, an unsafe write returns the status 0 response at once, as before."""
    executor_replies.side_effect = [
        client_failure_response(""),
        http_action_response("{}"),
    ]

    result = await getattr(client, method_name)(**kwargs, parse_json=False)

    assert result.status_code == 0
    executor_replies.assert_called_once()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error",
    [
        "Command was interrupted by the user",
        "The user aborted a request.",
        "This operation was aborted",
        "request aborted: context canceled",
        "response body exceeded size limit (4194304 bytes)",
        "request to https://gitlab.example.com/api/v4/test failed, reason: self signed certificate in certificate "
        "chain",
        "request to https://gitlab.example.com/api/v4/test failed, reason: unable to verify the first certificate",
        "request to https://gitlab.example.com/api/v4/test failed, reason: Client network socket disconnected before "
        "secure TLS connection was established",
        "request to https://gitlab.example.com/api/v4/test failed, reason: getaddrinfo ENOTFOUND gitlab.example.com",
        "request to https://gitlab.example.com/api/v4/test failed, reason: connect ECONNREFUSED 127.0.0.1:3128",
        "fetch failed",
        # A marker in the request URL, here "epipe", does not make a permanent failure transient.
        "request to https://gitlab.example.com/api/v4/projects/acme%2Faws-codepipeline-demo failed, reason: "
        "getaddrinfo ENOTFOUND gitlab.example.com",
        "https://gitlab.example.com/api/v4/projects/acme%2Faws-codepipeline-demo",
    ],
)
@pytest.mark.parametrize("method_name, kwargs", SAFE_REQUESTS)
async def test_cancelled_or_permanent_client_failure_is_not_retried(
    client, executor_replies, method_name: str, kwargs: dict, error: str
):
    """Only a failure a retry can fix is retried: not a cancellation, a misconfigured client or an unknown reason."""
    executor_replies.side_effect = [
        client_failure_response(error),
        http_action_response("{}"),
    ]

    with pytest.raises(ToolExceptionWithResponse) as raised:
        await getattr(client, method_name)(**kwargs)

    assert raised.value.server_error == error
    executor_replies.assert_called_once()


@pytest.mark.asyncio
async def test_plain_text_reply_to_http_request_is_not_retried(
    client, executor_replies
):
    """A plainTextResponse carries no status code, so its unset status 0 is not a request the executor got no
    response for: it is not sent again."""
    executor_replies.side_effect = [
        plain_text_action_response('{"key": "value"}'),
        http_action_response('{"key": "value"}'),
    ]

    await client.aget(path="/api/v4/test", parse_json=False)

    executor_replies.assert_called_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("method_name, kwargs", SAFE_REQUESTS)
async def test_client_failure_raises_with_reason_once_retries_are_exhausted(
    client, executor_replies, method_name: str, kwargs: dict
):
    """Once the retry budget is spent, the executor's error is raised with its reason."""
    executor_replies.return_value = client_failure_response(NETWORK_FAILURE)

    with patch("duo_workflow_service.gitlab.executor_http_client.logger"):
        with pytest.raises(ToolExceptionWithResponse) as raised:
            await getattr(client, method_name)(**kwargs)

    assert str(raised.value) == f"HTTP action error: {NETWORK_FAILURE}"
    assert raised.value.server_error == NETWORK_FAILURE
    assert executor_replies.call_count == 4


@pytest.mark.asyncio
@pytest.mark.parametrize("method_name, kwargs", SAFE_REQUESTS)
async def test_client_failure_without_reason_returns_status_0_once_retries_are_exhausted(
    client, executor_replies, method_name: str, kwargs: dict
):
    """Without a reason to raise, the last status 0 response is returned once the retry budget is spent."""
    executor_replies.return_value = client_failure_response("")

    with patch("duo_workflow_service.gitlab.executor_http_client.logger"):
        result = await getattr(client, method_name)(**kwargs, parse_json=False)

    assert result.status_code == 0
    assert executor_replies.call_count == 4


def test_client_failure_retry_log_omits_query_string():
    """The message tenacity logs before a retry drops the query string from the URL the executor quotes."""
    reason = "request to https://gitlab.com/api/v4/projects/1/issues?search=secret failed, reason: read ECONNRESET"

    error = _ExecutorClientError(
        ToolExceptionWithResponse(f"HTTP action error: {reason}", server_error=reason),
        retryable=True,
    )

    assert str(error) == (
        "HTTP action error: request to https://gitlab.com/api/v4/projects/1/issues failed, reason: read ECONNRESET"
    )
