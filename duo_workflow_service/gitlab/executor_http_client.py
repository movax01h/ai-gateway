import asyncio
import json
import logging
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Any, Callable, Dict, Optional, Union
from urllib.parse import urlencode

import structlog
from langchain_core.tools import ToolException
from pydantic_settings import BaseSettings, SettingsConfigDict
from tenacity import (
    RetryCallState,
    before_sleep_log,
    retry,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential,
)
from tenacity.wait import wait_base

from contract import contract_pb2
from duo_workflow_service.executor.action import (
    _execute_action_and_get_action_response,
)
from duo_workflow_service.executor.outbox import ClientStreamClosedError, Outbox
from duo_workflow_service.gitlab.http_client import GitlabHttpClient, GitLabHttpResponse
from lib.context.workflow import get_workflow_id

logger = logging.getLogger(__name__)
_structured_log = structlog.stdlib.get_logger("executor_http_client")


class ExecutorHttpClientSettings(BaseSettings):
    """Settings for HTTP requests DWS relays through the executor."""

    model_config = SettingsConfigDict(env_prefix="DUO_WORKFLOW_EXECUTOR_HTTP__")

    rest_timeout_seconds: float = 60.0
    """How long DWS waits for the executor to answer one REST request attempt.

    The executor is the client, so DWS must not wait on it indefinitely. Each retry attempt gets its own timeout.
    """


class ExecutorRequestTimeoutError(ToolException):
    """Raised when the executor does not answer a relayed REST request within the DWS-side timeout.

    A ``ToolException`` so that tools surface it to the model like any other executor action error.
    """

    def __init__(self, method: str, path: str, timeout: float) -> None:
        super().__init__(
            f"Executor HTTP request {method} {path} timed out after {timeout} seconds"
        )
        self.method = method
        self.path = path
        self.timeout = timeout


# Retry budget: 4 attempts with 3s / 9s / 27s of backoff between them (39s total).
#
# The dominant transient failure in production is GitLab.com Postgres replica
# lag.  A Duo Agent Platform OAuth token is created on the primary and pinned
# there via `Gitlab::Database::LoadBalancing::Sticking`, whose Redis entry
# expires after 30 seconds.  Once it expires, token lookups fall back to a read
# replica; during a lag spike that replica does not have the token row yet and
# GitLab answers 401.  A 39s retry budget on top of the 30s sticking window
# covers replica lag up to ~69s, which is the bulk of the observed spikes.
_MAX_RETRY_ATTEMPTS = 4
_RETRY_WAIT_MULTIPLIER = 3
_RETRY_WAIT_EXP_BASE = 3
_RETRY_WAIT_MIN_SECONDS = 3
_RETRY_WAIT_MAX_SECONDS = 27

# HTTP status codes that are retried in addition to 5xx.
#
# 401: replica lag makes a valid, unexpired token temporarily invisible to
# GitLab; the same token succeeds again once the replica catches up.  A token
# that is genuinely expired or revoked keeps returning 401 and is surfaced to
# the caller once the retry budget is spent.
#
# 429: a rate limit, which is by definition "try again later".  GitLab's
# throttled responder tells us exactly how much later via `Retry-After`, so
# these waits are driven by the header rather than by the ladder above.
_RETRYABLE_STATUS_CODES = frozenset({401, 429})

# Methods whose DWS-side timeout (ExecutorRequestTimeoutError) is retried.
#
# A timeout is the failure where the request most likely already reached
# Rails: retrying a slow POST that creates an issue, note or MR would likely
# create a duplicate. So only safe methods are retried on timeout; the rest
# surface the timeout at once. Status responses (5xx, 401, 429) are still
# retried for every method.
_TIMEOUT_RETRYABLE_METHODS = frozenset({"GET", "HEAD", "OPTIONS"})

# Network-error keywords that indicate a transient connectivity problem.
_NETWORK_ERROR_KEYWORDS = (
    "connection refused",
    "connection reset",
    "connection aborted",
    "broken pipe",
    "network unreachable",
    "name or service not known",
    "temporary failure in name resolution",
    "failed to establish",
    "remote end closed connection",
    "cannot connect to host",
)


# Message GitLab returns for any failed authorization check on a GraphQL resolver.
RESOURCE_NOT_AVAILABLE_MESSAGE = (
    "The resource that you are attempting to access does not exist or you "
    "don't have permission to perform this action"
)


class GitLabGraphQLError(Exception):
    """Raised when a GraphQL response carries top-level ``errors``."""

    def __init__(self, errors: list[dict]):
        super().__init__(f"GraphQL errors: {errors}")
        self.errors = errors

    def is_resource_not_available(self) -> bool:
        """Whether every error is an authorization rejection.

        GitLab raises these before a mutation writes anything, unlike other top-level errors, which can also come from
        after the write.
        """
        return bool(self.errors) and all(
            isinstance(error, dict)
            and error.get("message") == RESOURCE_NOT_AVAILABLE_MESSAGE
            for error in self.errors
        )


class _RetryableStatusError(Exception):
    """Raised internally to trigger a retry when the executor returns a retryable HTTP status code.

    This exception is never propagated to callers.  :meth:`ExecutorGitLabHttpClient._call` catches it
    after all retry attempts are exhausted and converts it back to a :class:`GitLabHttpResponse`
    carrying the original status code; :meth:`ExecutorGitLabHttpClient.graphql` converts it to a
    descriptive :class:`Exception`.
    """

    def __init__(self, status_code: int, body: str, headers: Any) -> None:
        super().__init__(f"Retryable HTTP status: {status_code}")
        self.status_code = status_code
        self.body = body
        self.headers = headers


def _is_retryable_status(status_code: int) -> bool:
    return status_code >= 500 or status_code in _RETRYABLE_STATUS_CODES


class _RetryAfter:
    """The delay a response asked the client to wait for, per its RFC 7231 `Retry-After` header.

    Wraps one set of response headers and answers a single question -- "how long did the server ask us to wait?" --
    leaving what to do about that answer to :class:`_WaitRetryAfter`.
    """

    HEADER = "retry-after"

    def __init__(self, headers: Any) -> None:
        self._headers = headers

    def seconds(self) -> Optional[float]:
        """Return the requested delay in seconds, or None when the header is absent or unparsable."""
        value = self._header_value()

        return None if value is None else self._parse(value)

    def _header_value(self) -> Optional[str]:
        """Find the header, matching case-insensitively.

        Workhorse canonicalises the name to `Retry-After`, but other executors are free to use a different case.
        """
        try:
            items = self._headers.items()
        except AttributeError:
            return None

        for name, value in items:
            if name.lower() == self.HEADER:
                return value

        return None

    def _parse(self, value: str) -> Optional[float]:
        """Convert a header value to a delay in seconds.

        RFC 7231 permits either delta-seconds or an HTTP-date. GitLab sends delta-seconds, but the date form is handled
        too rather than being silently ignored.
        """
        candidate = (value or "").strip()
        if not candidate:
            return None

        for parse in (self._as_delta, self._as_http_date):
            seconds = parse(candidate)
            if seconds is not None:
                return seconds

        # An executor that joins repeated headers yields e.g. "42, 42"; read the
        # first value. Attempted last, because an HTTP-date contains a comma of
        # its own and splitting on it first would mangle the date into "Wed".
        head = candidate.split(",")[0].strip()

        return self._as_delta(head) if head != candidate else None

    def _as_delta(self, value: str) -> Optional[float]:
        """Parse the delta-seconds form, clamping a negative delay to "retry now"."""
        try:
            return max(0.0, float(int(value)))
        except ValueError:
            return None

    def _as_http_date(self, value: str) -> Optional[float]:
        """Parse the HTTP-date form into a delay measured from now, clamped at zero."""
        try:
            retry_at = parsedate_to_datetime(value)
        except (TypeError, ValueError):
            return None

        # An HTTP-date without a timezone is UTC by definition (RFC 7231).
        if retry_at.tzinfo is None:
            retry_at = retry_at.replace(tzinfo=timezone.utc)

        return max(0.0, (retry_at - self._now()).total_seconds())

    def _now(self) -> datetime:
        return datetime.now(timezone.utc)


class _WaitRetryAfter(wait_base):
    """Wait for the duration the server asked for, falling back to exponential backoff.

    A `Retry-After` header is a direct instruction about when the resource becomes available again, so it beats any
    locally chosen interval. Anything else -- a timeout, a network error, or a status response without the header --
    falls through to `fallback`.

    The header is read at wait time rather than when the error is raised, so the HTTP-date form is measured against the
    moment we are about to sleep, and responses that never lead to a wait are never parsed.
    """

    # Upper bound on how long a `Retry-After` header can hold up a request.
    #
    # GitLab computes the value as `period - (now % period)` (see
    # `Gitlab::RackAttack::RequestThrottleData#retry_after`), so it can be as
    # large as the whole throttle period.  Waiting for the quota window to
    # actually reset makes the next attempt very likely to succeed -- one
    # well-timed wait beats three badly-timed ones -- but the cap stops a
    # rate-limited namespace from stalling a single tool call for minutes.
    MAX_SECONDS = 30

    def __init__(self, fallback: wait_base) -> None:
        self._fallback = fallback

    def __call__(self, retry_state: RetryCallState) -> float:
        outcome = retry_state.outcome
        error = outcome.exception() if outcome and outcome.failed else None

        requested = (
            _RetryAfter(error.headers).seconds()
            if isinstance(error, _RetryableStatusError)
            else None
        )

        if requested is None:
            return self._fallback(retry_state)

        return min(requested, self.MAX_SECONDS)


def _is_retryable_error(exc: BaseException) -> bool:
    """Return True if the exception represents a transient, retryable error.

    Retryable conditions:
    - DWS-side REST timeouts (``ExecutorRequestTimeoutError``), for safe methods only (GET, HEAD, OPTIONS)
    - Other timeout errors (asyncio.TimeoutError or messages containing "timed out")
    - Network connectivity errors (connection refused, reset, etc.)
    - Retryable HTTP statuses: 5xx, and 401 caused by database replica lag

    ``ClientStreamClosedError`` is never retried.
    """
    # The executor can never answer once the client stream is closed.
    if isinstance(exc, ClientStreamClosedError):
        return False
    # Checked before the "timed out" message match below, which would retry it
    # regardless of method.
    if isinstance(exc, ExecutorRequestTimeoutError):
        return exc.method.upper() in _TIMEOUT_RETRYABLE_METHODS
    if isinstance(exc, (asyncio.TimeoutError, _RetryableStatusError)):
        return True
    if isinstance(exc, Exception):
        message = str(exc).lower()
        if "timed out" in message:
            return True
        if any(keyword in message for keyword in _NETWORK_ERROR_KEYWORDS):
            return True
    return False


_retry_on_transient_error = retry(
    reraise=True,
    stop=stop_after_attempt(_MAX_RETRY_ATTEMPTS),
    wait=_WaitRetryAfter(
        fallback=wait_exponential(
            multiplier=_RETRY_WAIT_MULTIPLIER,
            exp_base=_RETRY_WAIT_EXP_BASE,
            min=_RETRY_WAIT_MIN_SECONDS,
            max=_RETRY_WAIT_MAX_SECONDS,
        )
    ),
    retry=retry_if_exception(_is_retryable_error),
    before_sleep=before_sleep_log(logger, logging.WARNING),
)


class ExecutorGitLabHttpClient(GitlabHttpClient):
    """GitLab HTTP client implementation that uses the executor service."""

    def __init__(self, outbox: Outbox, rest_timeout: Optional[float] = None) -> None:
        self.outbox = outbox
        self._rest_timeout = (
            rest_timeout
            if rest_timeout is not None
            else ExecutorHttpClientSettings().rest_timeout_seconds
        )

    async def _call(
        self,
        path: str,
        method: str,
        parse_json: bool = True,
        data: Optional[str] = None,
        params: Optional[Dict[str, Any]] = None,
        object_hook: Union[Callable, None] = None,
        timeout: Optional[float] = None,
        retry_transient_errors: bool = True,
    ) -> Any:
        # Logged without the query string, which can carry user-supplied values.
        log_path = path.split("?", 1)[0]
        if params:
            query_string = urlencode(params)
            path = f"{path}?{query_string}"

        async def _call_once() -> Any:
            attempt_timeout = timeout if timeout is not None else self._rest_timeout
            # The executor is the client: one that never answers must not stall DWS,
            # e.g. before it reaches completion billing.
            try:
                action_response = await self._run_http_action(
                    contract_pb2.Action(
                        runHTTPRequest=contract_pb2.RunHTTPRequest(
                            path=path, method=method, body=data
                        )
                    ),
                    timeout=attempt_timeout,
                )
            except asyncio.TimeoutError:
                _structured_log.warning(
                    "Executor HTTP request timed out",
                    workflow_id=get_workflow_id(),
                    method=method,
                    path=log_path,
                    timeout_s=attempt_timeout,
                )
                raise ExecutorRequestTimeoutError(method, log_path, attempt_timeout)
            status_code = action_response.httpResponse.statusCode
            if _is_retryable_status(status_code):
                raise _RetryableStatusError(
                    status_code,
                    action_response.httpResponse.body,
                    action_response.httpResponse.headers,
                )
            body = self._parse_response(
                action_response.httpResponse.body,
                parse_json=parse_json,
                object_hook=object_hook,
            )
            return GitLabHttpResponse(
                status_code=status_code,
                body=body,
                headers=action_response.httpResponse.headers,
            )

        request = (
            _retry_on_transient_error(_call_once)
            if retry_transient_errors
            else _call_once
        )

        try:
            return await request()
        except _RetryableStatusError as exc:
            # All retry attempts exhausted.  Return the last response as a
            # regular response so callers can inspect the status code, matching
            # the pre-retry behaviour.
            body = self._parse_response(
                exc.body,
                parse_json=parse_json,
                object_hook=object_hook,
            )
            return GitLabHttpResponse(
                status_code=exc.status_code,
                body=body,
                headers=exc.headers,
            )

    async def graphql(
        self,
        query: str,
        variables: Optional[dict] = None,
        timeout: float = 10.0,
        retry_transient_errors: bool = True,
    ) -> Any:
        payload = {
            "query": query,
            "variables": variables or {},
        }

        async def _graphql_once() -> str:
            try:
                action_response = await self._run_http_action(
                    contract_pb2.Action(
                        runHTTPRequest=contract_pb2.RunHTTPRequest(
                            path="/api/graphql",
                            method="POST",
                            body=json.dumps(payload),
                        )
                    ),
                    timeout=timeout,
                )
            except asyncio.TimeoutError:
                raise Exception(f"GraphQL request timed out after {timeout} seconds")

            return self._graphql_response_body(action_response)

        request = (
            _retry_on_transient_error(_graphql_once)
            if retry_transient_errors
            else _graphql_once
        )

        try:
            response = await request()
        except _RetryableStatusError as exc:
            # All retry attempts exhausted.  GraphQL callers have no status code
            # to inspect, so surface the status in the message instead.
            raise Exception(
                f"GraphQL request failed with HTTP {exc.status_code}: {exc.body}"
            ) from exc

        try:
            data = json.loads(response)
        except json.JSONDecodeError:
            raise Exception(f"Invalid JSON response from GraphQL: {response}")

        if "errors" in data:
            raise GitLabGraphQLError(data["errors"])

        return data["data"]

    async def _run_http_action(
        self, action: contract_pb2.Action, timeout: float
    ) -> contract_pb2.ActionResponse:
        """Send ``action`` to the executor and wait up to ``timeout`` seconds for its response.

        On timeout the request is deregistered from the outbox before ``asyncio.TimeoutError`` propagates. Older
        executors (Language Server before 8.20, VS Code before 6.49.7) don't echo ``requestID``, so the outbox hands
        each of their responses to the first pending ``runHTTPRequest``. A timed-out request left registered would
        take the response meant for its retry, and shift every later request in the session by one.
        """
        try:
            return await asyncio.wait_for(
                _execute_action_and_get_action_response(
                    {"outbox": self.outbox}, action
                ),
                timeout=timeout,
            )
        except asyncio.TimeoutError as error:
            # put_action assigns the request ID on this same Action object.
            if action.requestID:
                self.outbox.fail_action(action.requestID, error)
            raise

    @staticmethod
    def _graphql_response_body(
        action_response: contract_pb2.ActionResponse,
    ) -> str:
        """Extract the GraphQL response body, retrying on retryable HTTP statuses.

        Unlike ``_execute_action``, which discards the status code and returns only the body, this
        inspects ``httpResponse.statusCode`` so that a 401 caused by database replica lag can be
        retried instead of being surfaced as an unrecoverable ``GraphQL errors: [{'message': 'Invalid
        token'}]``.

        Executors that answer ``runHTTPRequest`` with a ``plainTextResponse`` carry no status code, so
        their body is returned as-is.
        """
        response_type = action_response.WhichOneof("response_type")

        if response_type == "httpResponse":
            status_code = action_response.httpResponse.statusCode
            if _is_retryable_status(status_code):
                raise _RetryableStatusError(
                    status_code,
                    action_response.httpResponse.body,
                    action_response.httpResponse.headers,
                )
            return action_response.httpResponse.body

        if response_type == "plainTextResponse":
            return action_response.plainTextResponse.response

        raise ToolException("Executor doesn't return expected response fields")
