import json
import logging
from abc import ABC, abstractmethod
from typing import Any, Callable, Dict, Mapping, Optional, Union

import httpx
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.types import Send

from duo_workflow_service.tracking.errors import log_exception

# Setup logger
logger = logging.getLogger(__name__)

# Substring of the ToolException raised when Workhorse aborts a `runHTTPRequest`
# action because the upstream Rails response didn't fit within a single gRPC
# message. See `ActionResponseBodyLimit` / `nullResponseWriter` in
# workhorse/internal/ai_assist/duoworkflow/actions.go: Workhorse deliberately
# aborts (rather than truncates) oversized responses, since gRPC itself caps
# message size at 4MB. It surfaces for list pages whose size is bounded by item
# *count*, not by response *byte size*.
_RESPONSE_SIZE_LIMIT_ERROR_MARKER = "exceeded size limit"


def is_response_size_limit_error(exc: BaseException) -> bool:
    """Whether `exc` is Workhorse's oversized gRPC-message guard tripping."""
    return _RESPONSE_SIZE_LIMIT_ERROR_MARKER in str(exc)


class GitLabHttpResponse:
    def __init__(
        self,
        status_code: int,
        body: Any,
        headers: Optional[Mapping[str, str]] = None,
    ):
        self.status_code = status_code
        self.body = body
        # Executors differ in how they case header names: the Node executor lowercases them, Workhorse canonicalises
        # them. httpx.Headers makes every lookup case-insensitive, so callers can use either form.
        # GitLab returns UTF-8 header values (e.g. X-Gitlab-File-Path), while httpx defaults to ASCII.
        self.headers = httpx.Headers(headers or {}, encoding="utf-8")

    def is_success(self) -> bool:
        """Check if the HTTP response indicates success (2xx status codes)."""
        return 200 <= self.status_code < 300


_MESSAGE_TYPES = {
    "SystemMessage": SystemMessage,
    "HumanMessage": HumanMessage,
    "AIMessage": AIMessage,
    "ToolMessage": ToolMessage,
}


def checkpoint_decoder(json_object: dict):
    if (
        json_object.get("type") == "Send"
        and "node" in json_object
        and "arg" in json_object
    ):
        # Reconstruct the `Send` packets encoded by `CustomEncoder` so that
        # `channel_values["__pregel_tasks"]` round-trips back to
        # `list[Send]`, as required by langgraph's task-preparation code
        # (e.g. `isinstance(value, Send)` checks / `.node`/`.arg` access).
        return Send(json_object["node"], json_object["arg"])

    if not ("type" in json_object and "content" in json_object):
        return json_object

    message_type = json_object.pop("type")
    message_cls = _MESSAGE_TYPES.get(message_type)
    if message_cls is None:
        json_object["type"] = message_type
        return json_object

    return message_cls(**json_object)


class GitlabHttpClient(ABC):
    """Abstract base class defining the interface for GitLab HTTP clients."""

    async def aget(
        self,
        path: str,
        params: Optional[Dict[str, Any]] = None,
        parse_json: bool = True,
        object_hook: Union[Callable, None] = None,
    ) -> Any:
        return await self._call(
            path,
            "GET",
            parse_json=parse_json,
            params=params,
            object_hook=object_hook,
        )

    async def apost(
        self,
        path: str,
        body: str,
        parse_json: bool = True,
        timeout: Optional[float] = None,
        retry_transient_errors: bool = True,
        idempotent: bool = False,
    ) -> Any:
        """Send a POST request.

        Args:
            path: The API path to post to
            body: The request body
            parse_json: Whether to parse the response body as JSON
            idempotent: Whether sending the request twice has the same effect as sending it once. Only then may a
                request that got no response, and so might already have reached GitLab, be sent again.
        """
        return await self._call(
            path,
            "POST",
            parse_json=parse_json,
            data=body,
            timeout=timeout,
            retry_transient_errors=retry_transient_errors,
            idempotent=idempotent,
        )

    async def aput(
        self,
        path: str,
        body: str,
        parse_json: bool = True,
    ) -> Any:
        return await self._call(
            path,
            "PUT",
            parse_json=parse_json,
            data=body,
        )

    async def apatch(
        self,
        path: str,
        body: str,
        parse_json: bool = True,
    ) -> Any:
        return await self._call(
            path,
            "PATCH",
            parse_json=parse_json,
            data=body,
        )

    def _parse_response(
        self,
        response: Any,
        parse_json: bool = True,
        object_hook: Union[Callable, None] = None,
    ) -> Union[Dict[str, Any], list, str, None]:
        """Parse the response from the API call.

        Args:
            response: The raw response (string or other data)
            parse_json: Whether to parse the response as JSON
            object_hook: Optional JSON decoder hook for custom object deserialization

        Returns:
            Parsed response data (dict/list) if parsing succeeds,
            the raw response if ``parse_json`` is False,
            or an empty dict if the response is not a string/dict or the JSON
            cannot be decoded (the decode error is logged)
        """
        if not parse_json:
            return response

        try:
            if isinstance(response, str):
                if object_hook:
                    return json.loads(response, object_hook=object_hook)
                return json.loads(response)
            elif isinstance(response, (dict)):
                return response  # Already parsed JSON (dict)

            return {}
        except json.JSONDecodeError as e:
            log_exception(
                e,
                extra={
                    "context": "JSON decode error",
                    "response_type": type(response),
                    "content": repr(response),
                },
            )
            return {}

    @abstractmethod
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
        idempotent: bool = False,
    ) -> Any:
        pass

    @abstractmethod
    async def graphql(
        self,
        query: str,
        variables: Optional[dict] = None,
        timeout: float = 10.0,
        retry_transient_errors: bool = True,
    ) -> Any:
        """Execute a GraphQL request against the GitLab API."""
        pass
