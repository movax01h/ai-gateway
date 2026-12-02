import asyncio
import json
from typing import Any, Callable

import structlog
from langchain_core.tools import ToolException

from duo_workflow_service.gitlab.http_client import GitlabHttpClient
from duo_workflow_service.monitoring import duo_workflow_metrics

_HARNESS = "duo-agent-platform"

_EVALUATIONS_ENDPOINT = "/api/v4/projects/:id/ai_agent/tool_call_evaluations"

_CHECK_TIMEOUT_SECONDS = 5.0

_MAX_CONCURRENT_CHECKS = 10

_DECISIONS = ("allow", "ask", "deny")

log = structlog.stdlib.get_logger("tool_call_policy")


def other_tool_call(tool_name: str) -> dict[str, Any]:
    return {"tool": {"name": tool_name, "facet": "other"}}


def command_tool_call(tool_name: str, raw: str) -> dict[str, Any]:
    return {"tool": {"name": tool_name, "facet": "command"}, "command": {"raw": raw}}


def mcp_tool_call(tool_name: str, server: str, tool: str) -> dict[str, Any]:
    return {
        "tool": {"name": tool_name, "facet": "mcp"},
        "mcp": {"server": server, "tool": tool},
    }


def file_tool_call(tool_name: str, operation: str, path: str) -> dict[str, Any]:
    return {
        "tool": {"name": tool_name, "facet": "file"},
        "file": {"operation": operation, "path": path},
    }


def file_tool_calls(
    tool_name: str, operation: str, paths: list[str | None]
) -> list[dict[str, Any]]:
    return [file_tool_call(tool_name, operation, path) for path in paths if path]


def as_directory(path: str | None) -> str | None:
    return f"{path.rstrip('/')}/" if path else None


class ToolCallBlockedByPolicy(ToolException):
    pass


class ToolCallPolicyUnavailable(ToolException):
    pass


class ToolCallPolicyCheck:
    def __init__(
        self, gitlab_client: GitlabHttpClient, project_id: int, session_id: str
    ):
        self._gitlab_client = gitlab_client
        self._project_id = project_id
        self._path = f"/api/v4/projects/{project_id}/ai_agent/tool_call_evaluations"
        self._session_id = session_id
        self._concurrent_checks = asyncio.Semaphore(_MAX_CONCURRENT_CHECKS)

    async def enforce_all(self, tool_calls: Callable[[], list[dict[str, Any]]]) -> None:
        await asyncio.gather(*(self.enforce(tool_call) for tool_call in tool_calls()))

    async def enforce(self, tool_call: dict[str, Any]) -> None:
        decision = await self._decision(tool_call)

        if decision["decision"] != "allow":
            log.info(
                "Tool call blocked by policy",
                tool_name=tool_call["tool"]["name"],
                tool_facet=tool_call["tool"]["facet"],
                decision=decision["decision"],
                project_id=self._project_id,
            )
            raise ToolCallBlockedByPolicy(
                decision.get("message")
                or f"{tool_call['tool']['name']} is blocked by a tool call policy."
            )

    async def _decision(self, tool_call: dict[str, Any]) -> dict[str, Any]:
        body = {"harness": _HARNESS, "session_id": self._session_id, **tool_call}

        try:
            async with self._concurrent_checks:
                with duo_workflow_metrics.time_gitlab_response(
                    endpoint=_EVALUATIONS_ENDPOINT, method="POST"
                ):
                    response = await self._gitlab_client.apost(
                        path=self._path,
                        body=json.dumps(body),
                        timeout=_CHECK_TIMEOUT_SECONDS,
                        retry_transient_errors=False,
                    )
        except Exception as error:
            raise self._unavailable(tool_call, exc_info=error) from error

        if response.status_code == 404:
            log.info(
                "Tool call policy check skipped because GitLab returned 404",
                tool_name=tool_call["tool"]["name"],
                tool_facet=tool_call["tool"]["facet"],
                project_id=self._project_id,
            )
            return {"decision": "allow"}

        decision = response.body if response.is_success() else None

        if not isinstance(decision, dict) or decision.get("decision") not in _DECISIONS:
            raise self._unavailable(tool_call, status_code=response.status_code)

        return decision

    def _unavailable(
        self, tool_call: dict[str, Any], **context: Any
    ) -> ToolCallPolicyUnavailable:
        tool_name = tool_call["tool"]["name"]
        log.warning(
            "Tool call policy evaluation failed, refusing the tool call",
            tool_name=tool_name,
            **context,
        )

        return ToolCallPolicyUnavailable(
            f"{tool_name} was not run because GitLab could not check its tool call "
            "policies. Try again later."
        )


class NoToolCallPolicyCheck:
    async def enforce_all(
        self, _tool_calls: Callable[[], list[dict[str, Any]]]
    ) -> None:
        return None
