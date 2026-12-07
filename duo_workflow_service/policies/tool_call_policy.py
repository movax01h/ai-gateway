import asyncio
import json
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any, Callable

import structlog
from langchain_core.tools import ToolException

from duo_workflow_service.gitlab.http_client import GitlabHttpClient
from duo_workflow_service.monitoring import duo_workflow_metrics
from lib.context import (
    current_tool_call_id,
    get_approval_source,
)

_HARNESS = "duo-agent-platform"

_EVALUATIONS_ENDPOINT = "/api/v4/projects/:id/ai_agent/tool_call_evaluations"

_CHECK_TIMEOUT_SECONDS = 5.0

_MAX_CONCURRENT_CHECKS = 10

_DECISIONS = ("allow", "ask", "deny")

ACCEPTED_DECISIONS = ("allow",)

ACCEPTED_DECISIONS_AFTER_APPROVAL = ("allow", "ask")

_VERDICT_REASONS = {
    ("ask", "ask"): "policy_ask",
    ("deny", "deny"): "policy_deny",
}

log = structlog.stdlib.get_logger("tool_call_policy")


def log_applied_verdict(
    tool_name: str, tool_call_id: str | None, policy_decision: str, decision: str
) -> None:
    log.info(
        "Tool call policy verdict applied",
        tool_name=tool_name,
        tool_call_id=tool_call_id,
        policy_decision=policy_decision,
        decision=decision,
        reason=_VERDICT_REASONS[(policy_decision, decision)],
        outcome="failure" if decision == "deny" else "unknown",
    )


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


@dataclass(frozen=True)
class ToolCallVerdict:
    decision: str
    message: str = ""

    def stricter(self, other: "ToolCallVerdict") -> "ToolCallVerdict":
        if _DECISIONS.index(other.decision) > _DECISIONS.index(self.decision):
            return other

        return self


ALLOW = ToolCallVerdict("allow")

ASK = ToolCallVerdict("ask")

_verdicts_by_tool_call: ContextVar[dict[tuple[str, str], ToolCallVerdict] | None] = (
    ContextVar("tool_call_policy_verdicts", default=None)
)


def init_tool_call_policy_verdicts() -> None:
    _verdicts_by_tool_call.set({})


def record_tool_call_policy_verdict(
    tool_call_id: str | None, tool_name: str, verdict: ToolCallVerdict
) -> None:
    verdicts = _verdicts_by_tool_call.get()

    if verdicts is not None and tool_call_id:
        verdicts[(tool_call_id, tool_name)] = verdict


def _recorded_verdict(
    tool_call_id: str | None, tool_name: str
) -> ToolCallVerdict | None:
    return (_verdicts_by_tool_call.get() or {}).get((tool_call_id or "", tool_name))


class ToolCallBlockedByPolicy(ToolException):
    pass


class ToolCallPolicyUnavailable(ToolException):
    pass


class ToolCallPolicyCheck:
    def __init__(
        self,
        gitlab_client: GitlabHttpClient,
        project_id: int,
        session_id: str,
        can_ask_user: bool,
        tool_call_id: str | None = None,
        user_approved: bool = False,
        accepted_decisions: tuple[str, ...] = ACCEPTED_DECISIONS,
    ):
        self._gitlab_client = gitlab_client
        self._project_id = project_id
        self._path = f"/api/v4/projects/{project_id}/ai_agent/tool_call_evaluations"
        self._session_id = session_id
        self._can_ask_user = can_ask_user
        self._tool_call_id = tool_call_id
        self._user_approved = user_approved
        self._accepted_decisions = accepted_decisions
        self._concurrent_checks = asyncio.Semaphore(_MAX_CONCURRENT_CHECKS)

    async def enforce_before_run(
        self, tool_name: str, tool_calls: Callable[[], list[dict[str, Any]]]
    ) -> None:
        verdict = _recorded_verdict(current_tool_call_id.get(), tool_name)

        if verdict is None:
            await self.enforce_all(tool_calls)
        else:
            self._enforce_verdict(tool_name, verdict)

    async def enforce_all(self, tool_calls: Callable[[], list[dict[str, Any]]]) -> None:
        await asyncio.gather(*(self.enforce(tool_call) for tool_call in tool_calls()))

    async def enforce(self, tool_call: dict[str, Any]) -> None:
        self._enforce_verdict(
            tool_call["tool"]["name"],
            await self.verdict(tool_call),
            tool_facet=tool_call["tool"]["facet"],
        )

    def _enforce_verdict(
        self, tool_name: str, verdict: ToolCallVerdict, **context: Any
    ) -> None:
        tool_call_id = current_tool_call_id.get()

        if verdict.decision not in self._accepted_decisions:
            log.info(
                "Tool call blocked by policy",
                tool_name=tool_name,
                tool_call_id=tool_call_id,
                decision=verdict.decision,
                project_id=self._project_id,
                outcome="failure",
                **context,
            )
            raise ToolCallBlockedByPolicy(
                verdict.message or f"{tool_name} is blocked by a tool call policy."
            )

        if verdict.decision == "ask":
            log.info(
                "Tool call allowed after the user approved a policy ask",
                tool_name=tool_name,
                tool_call_id=tool_call_id,
                project_id=self._project_id,
                policy_decision="ask",
                approval_source=get_approval_source(tool_call_id),
                outcome="success",
                **context,
            )

    async def strictest_verdict(
        self, tool_calls: Callable[[], list[dict[str, Any]]]
    ) -> ToolCallVerdict:
        verdicts = await asyncio.gather(
            *(self.verdict(tool_call) for tool_call in tool_calls())
        )
        verdict = ALLOW
        for each in verdicts:
            verdict = verdict.stricter(each)

        return verdict

    async def verdict(self, tool_call: dict[str, Any]) -> ToolCallVerdict:
        decision = await self._decision(tool_call)

        return ToolCallVerdict(decision["decision"], decision.get("message") or "")

    async def _decision(self, tool_call: dict[str, Any]) -> dict[str, Any]:
        body = {
            "harness": _HARNESS,
            "session_id": self._session_id,
            "can_ask_user": self._can_ask_user,
            "user_approved": self._user_approved,
            **tool_call,
        }
        if self._tool_call_id:
            body["tool_call_id"] = self._tool_call_id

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
    async def enforce_before_run(
        self, _tool_name: str, _tool_calls: Callable[[], list[dict[str, Any]]]
    ) -> None:
        return None

    async def enforce_all(
        self, _tool_calls: Callable[[], list[dict[str, Any]]]
    ) -> None:
        return None

    async def strictest_verdict(
        self, _tool_calls: Callable[[], list[dict[str, Any]]]
    ) -> ToolCallVerdict:
        return ALLOW
