import asyncio
import contextlib
import json
from functools import partial
from typing import Type
from unittest.mock import AsyncMock, MagicMock, call, patch

import pytest
from pydantic import BaseModel, Field

from duo_workflow_service.components.tools_registry import _AGENT_PRIVILEGES
from duo_workflow_service.gitlab.executor_http_client import (
    ExecutorRequestTimeoutError,
)
from duo_workflow_service.gitlab.http_client import GitLabHttpResponse
from duo_workflow_service.policies.tool_call_policy import (
    ACCEPTED_DECISIONS_AFTER_APPROVAL,
    ALLOW,
    ASK,
    NoToolCallPolicyCheck,
    ToolCallBlockedByPolicy,
    ToolCallPolicyCheck,
    ToolCallPolicyUnavailable,
    ToolCallVerdict,
    _verdicts_by_tool_call,
    init_tool_call_policy_verdicts,
    log_applied_verdict,
    record_tool_call_policy_verdict,
)
from duo_workflow_service.tools.command import RunCommand, ShellCommand
from duo_workflow_service.tools.commit import CreateCommit, CreateCommitAction
from duo_workflow_service.tools.duo_base_tool import (
    DuoBaseTool,
)
from duo_workflow_service.tools.filesystem import (
    EditFile,
    ListDir,
    Mkdir,
    ReadFile,
    ReadFileChunked,
    ReadFiles,
    WriteFile,
)
from duo_workflow_service.tools.git import Command as GitCommand
from duo_workflow_service.tools.mcp_tools import McpTool
from duo_workflow_service.tools.planner import PlannerTool
from duo_workflow_service.tools.repository_files import (
    GetRepositoryFile,
    GetRepositoryFiles,
)
from duo_workflow_service.tools.search_system import Grep
from duo_workflow_service.tools.testing import RunTests
from duo_workflow_service.tools.toolset import Toolset
from lib.context import (
    approval_sources,
    init_approval_sources,
    record_approval_source,
    running_tool_call,
)
from lib.feature_flags.context import FeatureFlag, current_feature_flag_context

TOOL_CALL = {
    "tool": {"name": "run_command", "facet": "command"},
    "command": {"raw": "npm publish"},
}


@pytest.fixture(name="gitlab_client")
def gitlab_client_fixture():
    return AsyncMock()


@pytest.fixture(name="check")
def check_fixture(gitlab_client):
    return ToolCallPolicyCheck(
        gitlab_client=gitlab_client,
        project_id=2,
        session_id="workflow-1",
        can_ask_user=True,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("decision", ["deny", "ask"])
async def test_enforce_refuses_the_call_with_the_policy_message(
    gitlab_client, check, decision
):
    gitlab_client.apost.return_value = GitLabHttpResponse(
        status_code=200,
        body={"decision": decision, "message": "Publishing is blocked by policy"},
    )

    with (
        patch("duo_workflow_service.policies.tool_call_policy.log") as log,
        pytest.raises(ToolCallBlockedByPolicy, match="Publishing is blocked by policy"),
        running_tool_call("call_publish"),
    ):
        await check.enforce(TOOL_CALL)

    log.info.assert_called_once_with(
        "Tool call blocked by policy",
        tool_name="run_command",
        tool_call_id="call_publish",
        tool_facet="command",
        decision=decision,
        project_id=2,
        outcome="failure",
    )


@pytest.mark.asyncio
async def test_enforce_names_the_tool_when_the_policy_has_no_message(
    gitlab_client, check
):
    gitlab_client.apost.return_value = GitLabHttpResponse(
        status_code=200, body={"decision": "deny"}
    )

    with pytest.raises(
        ToolCallBlockedByPolicy, match="run_command is blocked by a tool call policy"
    ):
        await check.enforce(TOOL_CALL)


@pytest.mark.asyncio
async def test_enforce_asks_gitlab_about_the_tool_call_once_and_quickly(
    gitlab_client, check
):
    gitlab_client.apost.return_value = GitLabHttpResponse(
        status_code=200, body={"decision": "allow"}
    )

    await check.enforce(TOOL_CALL)

    call = gitlab_client.apost.await_args.kwargs
    assert call["path"] == "/api/v4/projects/2/ai_agent/tool_call_evaluations"
    assert json.loads(call["body"]) == {
        "harness": "duo-agent-platform",
        "session_id": "workflow-1",
        "can_ask_user": True,
        "user_approved": False,
        **TOOL_CALL,
    }
    assert call["timeout"] == 5.0
    assert call["retry_transient_errors"] is False


@pytest.mark.asyncio
async def test_enforce_tells_gitlab_which_call_it_checks_and_that_the_user_approved_it(
    gitlab_client,
):
    gitlab_client.apost.return_value = GitLabHttpResponse(
        status_code=200, body={"decision": "allow"}
    )
    check = ToolCallPolicyCheck(
        gitlab_client=gitlab_client,
        project_id=2,
        session_id="workflow-1",
        can_ask_user=True,
        tool_call_id="call_publish",
        user_approved=True,
    )

    await check.enforce(TOOL_CALL)

    body = json.loads(gitlab_client.apost.await_args.kwargs["body"])
    assert body["tool_call_id"] == "call_publish"
    assert body["user_approved"] is True


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "response",
    [
        GitLabHttpResponse(status_code=200, body={"decision": "allow"}),
        GitLabHttpResponse(status_code=404, body={"message": "404 Not Found"}),
    ],
    ids=["allow", "endpoint_not_found"],
)
async def test_enforce_lets_the_call_run(gitlab_client, check, response):
    gitlab_client.apost.return_value = response

    await check.enforce(TOOL_CALL)


@pytest.mark.asyncio
async def test_enforce_logs_a_check_skipped_on_not_found(gitlab_client, check):
    gitlab_client.apost.return_value = GitLabHttpResponse(
        status_code=404, body={"message": "404 Not Found"}
    )

    with patch("duo_workflow_service.policies.tool_call_policy.log") as log:
        await check.enforce(TOOL_CALL)

    log.info.assert_called_once_with(
        "Tool call policy check skipped because GitLab returned 404",
        tool_name="run_command",
        tool_facet="command",
        project_id=2,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "response",
    [
        GitLabHttpResponse(status_code=500, body={"message": "500 Internal Error"}),
        GitLabHttpResponse(status_code=403, body={"message": "403 Forbidden"}),
        GitLabHttpResponse(status_code=200, body="not json"),
        GitLabHttpResponse(status_code=200, body={}),
        GitLabHttpResponse(
            status_code=200, body={"decision": "warn", "message": "Careful"}
        ),
    ],
    ids=["server_error", "forbidden", "unparsed_body", "no_decision", "unknown"],
)
async def test_enforce_refuses_the_call_when_gitlab_gives_no_decision(
    gitlab_client, check, response
):
    gitlab_client.apost.return_value = response

    with pytest.raises(
        ToolCallPolicyUnavailable,
        match="run_command was not run because GitLab could not check its tool call policies",
    ):
        await check.enforce(TOOL_CALL)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error",
    [
        ExecutorRequestTimeoutError("POST", "/api/v4/projects/2", 5.0),
        RuntimeError("executor went away"),
    ],
    ids=["timeout", "error"],
)
async def test_enforce_refuses_the_call_when_the_request_fails(
    gitlab_client, check, error
):
    gitlab_client.apost.side_effect = error

    with pytest.raises(ToolCallPolicyUnavailable) as exc_info:
        await check.enforce(TOOL_CALL)

    assert exc_info.value.__cause__ is error


@pytest.mark.asyncio
async def test_enforce_times_the_evaluation(gitlab_client, check):
    gitlab_client.apost.return_value = GitLabHttpResponse(
        status_code=200, body={"decision": "allow"}
    )

    with patch(
        "duo_workflow_service.policies.tool_call_policy.duo_workflow_metrics"
    ) as metrics:
        await check.enforce(TOOL_CALL)

    metrics.time_gitlab_response.assert_called_once_with(
        endpoint="/api/v4/projects/:id/ai_agent/tool_call_evaluations", method="POST"
    )
    metrics.time_gitlab_response.return_value.__enter__.assert_called_once()


@pytest.mark.asyncio
async def test_enforce_all_checks_every_tool_call_at_once(gitlab_client, check):
    started = []
    all_started = asyncio.Event()

    async def apost(**_kwargs):
        started.append(True)
        if len(started) == 2:
            all_started.set()
        await asyncio.wait_for(all_started.wait(), timeout=1)
        return GitLabHttpResponse(status_code=200, body={"decision": "allow"})

    gitlab_client.apost.side_effect = apost

    await check.enforce_all(lambda: [TOOL_CALL, TOOL_CALL])

    assert gitlab_client.apost.await_count == 2


@pytest.mark.asyncio
async def test_enforce_all_sends_at_most_ten_checks_at_once(gitlab_client, check):
    in_flight = 0
    most_in_flight = 0

    async def apost(**_kwargs):
        nonlocal in_flight, most_in_flight
        in_flight += 1
        most_in_flight = max(most_in_flight, in_flight)
        await asyncio.sleep(0)
        in_flight -= 1
        return GitLabHttpResponse(status_code=200, body={"decision": "allow"})

    gitlab_client.apost.side_effect = apost

    await check.enforce_all(lambda: [TOOL_CALL] * 25)

    assert gitlab_client.apost.await_count == 25
    assert most_in_flight == 10


@pytest.mark.asyncio
async def test_enforce_all_refuses_the_call_when_any_tool_call_is_refused(
    gitlab_client, check
):
    gitlab_client.apost.side_effect = [
        GitLabHttpResponse(status_code=200, body={"decision": "allow"}),
        GitLabHttpResponse(
            status_code=200, body={"decision": "deny", "message": "No keys"}
        ),
    ]

    with pytest.raises(ToolCallBlockedByPolicy, match="No keys"):
        await check.enforce_all(lambda: [TOOL_CALL, TOOL_CALL])


@pytest.mark.asyncio
async def test_strictest_verdict_checks_every_tool_call_at_once(gitlab_client, check):
    started = []
    all_started = asyncio.Event()

    async def apost(**_kwargs):
        started.append(True)
        if len(started) == 2:
            all_started.set()
        await asyncio.wait_for(all_started.wait(), timeout=1)
        return GitLabHttpResponse(
            status_code=200, body={"decision": "ask", "message": "Needs a yes"}
        )

    gitlab_client.apost.side_effect = apost

    assert await check.strictest_verdict(
        lambda: [TOOL_CALL, TOOL_CALL]
    ) == ToolCallVerdict("ask", "Needs a yes")


@pytest.mark.asyncio
async def test_enforce_lets_an_asked_call_run_once_the_user_approved_it(
    gitlab_client,
):
    check = ToolCallPolicyCheck(
        gitlab_client=gitlab_client,
        project_id=2,
        session_id="workflow-1",
        can_ask_user=True,
        accepted_decisions=ACCEPTED_DECISIONS_AFTER_APPROVAL,
    )
    gitlab_client.apost.return_value = GitLabHttpResponse(
        status_code=200, body={"decision": "ask", "message": "Publishing needs a yes"}
    )

    init_approval_sources()
    try:
        record_approval_source("call_publish", "user_explicit")
        with (
            patch("duo_workflow_service.policies.tool_call_policy.log") as log,
            running_tool_call("call_publish"),
        ):
            await check.enforce(TOOL_CALL)
    finally:
        approval_sources.set(None)

    log.info.assert_called_once_with(
        "Tool call allowed after the user approved a policy ask",
        tool_name="run_command",
        tool_call_id="call_publish",
        tool_facet="command",
        project_id=2,
        policy_decision="ask",
        approval_source="user_explicit",
        outcome="success",
    )


@pytest.mark.parametrize(
    ("policy_decision", "decision", "reason", "outcome"),
    [
        ("ask", "ask", "policy_ask", "unknown"),
        ("deny", "deny", "policy_deny", "failure"),
    ],
)
def test_log_applied_verdict(policy_decision, decision, reason, outcome):
    with patch("duo_workflow_service.policies.tool_call_policy.log") as log:
        log_applied_verdict("run_command", "call_publish", policy_decision, decision)

    log.info.assert_called_once_with(
        "Tool call policy verdict applied",
        tool_name="run_command",
        tool_call_id="call_publish",
        policy_decision=policy_decision,
        decision=decision,
        reason=reason,
        outcome=outcome,
    )


@pytest.mark.asyncio
async def test_enforce_refuses_a_denied_call_even_after_the_user_approved_it(
    gitlab_client,
):
    check = ToolCallPolicyCheck(
        gitlab_client=gitlab_client,
        project_id=2,
        session_id="workflow-1",
        can_ask_user=True,
        accepted_decisions=ACCEPTED_DECISIONS_AFTER_APPROVAL,
    )
    gitlab_client.apost.return_value = GitLabHttpResponse(
        status_code=200, body={"decision": "deny", "message": "Publishing is blocked"}
    )

    with pytest.raises(ToolCallBlockedByPolicy, match="Publishing is blocked"):
        await check.enforce(TOOL_CALL)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("response", "expected"),
    [
        (
            GitLabHttpResponse(
                status_code=200, body={"decision": "ask", "message": "Needs a yes"}
            ),
            ToolCallVerdict("ask", "Needs a yes"),
        ),
        (
            GitLabHttpResponse(
                status_code=200, body={"decision": "deny", "message": "Blocked"}
            ),
            ToolCallVerdict("deny", "Blocked"),
        ),
        (
            GitLabHttpResponse(status_code=200, body={"decision": "allow"}),
            ToolCallVerdict("allow"),
        ),
        (
            GitLabHttpResponse(status_code=404, body={"message": "404 Not Found"}),
            ToolCallVerdict("allow"),
        ),
    ],
    ids=["ask", "deny", "allow", "endpoint_not_found"],
)
async def test_verdict_is_the_policy_decision_and_message(
    gitlab_client, check, response, expected
):
    gitlab_client.apost.return_value = response

    assert await check.verdict(TOOL_CALL) == expected


@pytest.mark.parametrize(
    ("first", "second", "expected"),
    [
        (ALLOW, ASK, ASK),
        (ASK, ToolCallVerdict("deny", "Blocked"), ToolCallVerdict("deny", "Blocked")),
        (ToolCallVerdict("deny", "Blocked"), ALLOW, ToolCallVerdict("deny", "Blocked")),
        (ToolCallVerdict("ask", "Policy"), ASK, ToolCallVerdict("ask", "Policy")),
    ],
    ids=[
        "ask_beats_allow",
        "deny_beats_ask",
        "deny_beats_allow",
        "tie_keeps_the_first",
    ],
)
def test_the_stricter_verdict_wins(first, second, expected):
    assert first.stricter(second) == expected


@pytest.mark.asyncio
async def test_no_tool_call_policy_check_never_describes_the_tool_calls():
    tool_calls = MagicMock()

    await NoToolCallPolicyCheck().enforce_all(tool_calls)
    await NoToolCallPolicyCheck().enforce_before_run("run_command", tool_calls)

    tool_calls.assert_not_called()


@pytest.mark.asyncio
async def test_no_tool_call_policy_check_allows_without_describing_the_tool_calls():
    tool_calls = MagicMock()

    assert await NoToolCallPolicyCheck().strictest_verdict(tool_calls) == ALLOW
    tool_calls.assert_not_called()


TOOL_CALL_POLICIES = {FeatureFlag.AI_AGENT_TOOL_CALL_POLICIES.value}


class EchoTool(DuoBaseTool):
    name: str = "echo_tool"
    description: str = "Echoes its input"

    class ArgsSchema(BaseModel):
        raw: str = Field(description="The text to echo")

    args_schema: Type[BaseModel] = ArgsSchema

    async def _execute(self, raw):
        return f"ran {raw}"


class GovernedEchoTool(EchoTool):
    name: str = "governed_echo_tool"

    def _tool_call_descriptions(self, kwargs):
        return [
            {
                "tool": {"name": self.name, "facet": "command"},
                "command": {"raw": kwargs["raw"]},
            }
        ]


@pytest.fixture(name="tool_call_policy_check")
def tool_call_policy_check_fixture():
    with patch("duo_workflow_service.tools.duo_base_tool.ToolCallPolicyCheck") as check:
        check.return_value.enforce = AsyncMock()
        check.return_value.enforce_all = partial(
            ToolCallPolicyCheck.enforce_all, check.return_value
        )
        check.return_value.enforce_before_run = partial(
            ToolCallPolicyCheck.enforce_before_run, check.return_value
        )
        yield check


@pytest.fixture(name="tool_call_policies_enabled")
def tool_call_policies_enabled_fixture():
    token = current_feature_flag_context.set(TOOL_CALL_POLICIES)
    yield
    current_feature_flag_context.reset(token)


@pytest.mark.asyncio
@pytest.mark.usefixtures("tool_call_policies_enabled")
async def test_arun_enforces_tool_call_policies_before_running_the_tool(
    tool_call_policy_check,
):
    gitlab_client = MagicMock()
    tool = GovernedEchoTool(
        metadata={
            "gitlab_client": gitlab_client,
            "project": {"id": 2},
            "workflow_id": "workflow-1",
            "can_ask_user": True,
        }
    )

    result = await tool._arun(raw="npm publish")

    assert result == "ran npm publish"
    tool_call_policy_check.assert_called_once_with(
        gitlab_client=gitlab_client,
        project_id=2,
        session_id="workflow-1",
        can_ask_user=True,
        tool_call_id=None,
        user_approved=False,
        accepted_decisions=("allow",),
    )
    tool_call_policy_check.return_value.enforce.assert_awaited_once_with(
        {
            "tool": {"name": "governed_echo_tool", "facet": "command"},
            "command": {"raw": "npm publish"},
        }
    )


@pytest.mark.asyncio
@pytest.mark.usefixtures("tool_call_policies_enabled")
@pytest.mark.parametrize(
    ("metadata", "can_ask_user"),
    [
        ({"can_ask_user": True}, True),
        ({"can_ask_user": False}, False),
        ({}, False),
    ],
    ids=["session_can_ask", "session_cannot_ask", "not_known"],
)
async def test_arun_tells_gitlab_whether_the_session_can_ask_the_user(
    tool_call_policy_check, metadata, can_ask_user
):
    tool = GovernedEchoTool(
        metadata={"gitlab_client": MagicMock(), "project": {"id": 2}, **metadata}
    )

    await tool._arun(raw="npm publish")

    assert tool_call_policy_check.call_args.kwargs["can_ask_user"] is can_ask_user


@pytest.mark.asyncio
@pytest.mark.usefixtures("tool_call_policies_enabled")
async def test_arun_does_not_govern_or_run_a_tool_call_a_policy_blocks(
    tool_call_policy_check,
):
    tool_call_policy_check.return_value.enforce.side_effect = ToolCallBlockedByPolicy(
        "Blocked by policy"
    )
    tool = GovernedEchoTool(
        metadata={
            "gitlab_client": MagicMock(),
            "project": {"id": 2},
            "workflow_id": "1",
        }
    )

    with (
        patch(
            "duo_workflow_service.tools.duo_base_tool.enforce_target_tool_governance",
            AsyncMock(),
        ) as target_tool_governance,
        patch.object(GovernedEchoTool, "_execute", AsyncMock()) as execute,
    ):
        with pytest.raises(ToolCallBlockedByPolicy, match="Blocked by policy"):
            await tool._arun(raw="npm publish")

    target_tool_governance.assert_not_awaited()
    execute.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.usefixtures("tool_call_policies_enabled")
@pytest.mark.parametrize(
    ("tool_class", "tool_args"),
    [
        (EchoTool, {"raw": "npm publish"}),
        (ReadFiles, {"file_paths": []}),
    ],
    ids=["tool_without_a_description", "file_tool_without_paths"],
)
async def test_arun_checks_a_tool_call_without_a_description_by_name(
    tool_call_policy_check, tool_class, tool_args
):
    tool = tool_class(
        metadata={
            "gitlab_client": MagicMock(),
            "project": {"id": 2},
            "workflow_id": "1",
        }
    )

    with patch.object(tool_class, "_execute", AsyncMock(return_value="ran")):
        await tool._arun(**tool_args)

    tool_call_policy_check.return_value.enforce.assert_awaited_once_with(
        {"tool": {"name": tool.name, "facet": "other"}}
    )


@pytest.mark.asyncio
@pytest.mark.usefixtures("tool_call_policies_enabled")
@pytest.mark.parametrize(
    "tool_class",
    PlannerTool.__subclasses__(),
    ids=lambda tool_class: tool_class.__name__,
)
async def test_arun_does_not_check_planner_tools(tool_call_policy_check, tool_class):
    tool = tool_class(
        metadata={
            "gitlab_client": MagicMock(),
            "project": {"id": 2},
            "workflow_id": "1",
        }
    )

    with patch.object(tool_class, "_execute", AsyncMock(return_value="ran")):
        await tool._arun()

    tool_call_policy_check.return_value.enforce.assert_not_awaited()


def repository(paths):
    async def aget(**kwargs):
        if kwargs["path"].endswith("/repository/tree"):
            return GitLabHttpResponse(
                status_code=200,
                body=json.dumps(
                    [{"type": "blob", "path": path, "name": path} for path in paths]
                ),
                headers={"X-Next-Page": ""},
            )

        return GitLabHttpResponse(status_code=200, body={"content": ""})

    return aget


def repository_files_tool(gitlab_client):
    return GetRepositoryFiles(
        metadata={
            "gitlab_client": gitlab_client,
            "gitlab_host": "gitlab.com",
            "project": {"id": 2, "exclusion_rules": []},
            "workflow_id": "1",
        }
    )


def read(tool_name, path):
    return call(
        {
            "tool": {"name": tool_name, "facet": "file"},
            "file": {"operation": "read", "path": path},
        }
    )


@pytest.mark.asyncio
@pytest.mark.usefixtures("tool_call_policies_enabled")
async def test_get_repository_files_checks_the_files_its_patterns_match(
    tool_call_policy_check,
):
    gitlab_client = AsyncMock()
    gitlab_client.aget.side_effect = repository(["README.md", ".env"])
    tool = repository_files_tool(gitlab_client)

    await tool._arun(project_id="2", ref="main", file_paths=["README.md", "*"])

    assert tool_call_policy_check.return_value.enforce.await_args_list == [
        read(tool.name, "README.md"),
        read(tool.name, ".env"),
    ]


@pytest.mark.asyncio
@pytest.mark.usefixtures("tool_call_policies_enabled")
async def test_get_repository_files_reads_no_file_when_a_matched_file_is_blocked(
    tool_call_policy_check,
):
    async def enforce(tool_call):
        if tool_call.get("file", {}).get("path") == ".env":
            raise ToolCallBlockedByPolicy("Reading .env is blocked")

    tool_call_policy_check.return_value.enforce.side_effect = enforce
    gitlab_client = AsyncMock()
    gitlab_client.aget.side_effect = repository(["README.md", ".env"])
    tool = repository_files_tool(gitlab_client)

    with pytest.raises(ToolCallBlockedByPolicy, match="Reading .env is blocked"):
        await tool._arun(project_id="2", ref="main", file_paths=["*"])

    assert [
        request.kwargs["path"]
        for request in gitlab_client.aget.await_args_list
        if "/repository/files/" in request.kwargs["path"]
    ] == []


@pytest.mark.asyncio
@pytest.mark.usefixtures("tool_call_policies_enabled", "verdict_registry")
async def test_get_repository_files_checks_the_files_its_patterns_match_after_a_recorded_verdict(
    tool_call_policy_check,
):
    gitlab_client = AsyncMock()
    gitlab_client.aget.side_effect = repository(["README.md", ".env"])
    tool = repository_files_tool(gitlab_client)
    record_tool_call_policy_verdict("call-1", tool.name, ALLOW)

    with running_tool_call("call-1"):
        await tool._arun(project_id="2", ref="main", file_paths=["README.md", "*"])

    assert tool_call_policy_check.return_value.enforce.await_args_list == [
        read(tool.name, ".env"),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("metadata", "flags"),
    [
        ({"project": {"id": 2}}, set()),
        ({}, TOOL_CALL_POLICIES),
    ],
    ids=["flag_disabled", "no_project"],
)
async def test_arun_skips_tool_call_policies(tool_call_policy_check, metadata, flags):
    token = current_feature_flag_context.set(flags)
    tool = GovernedEchoTool(metadata={"gitlab_client": MagicMock(), **metadata})

    try:
        with patch.object(
            GovernedEchoTool, "_tool_call_descriptions", MagicMock()
        ) as descriptions:
            result = await tool._arun(raw="npm publish")
    finally:
        current_feature_flag_context.reset(token)

    assert result == "ran npm publish"
    tool_call_policy_check.assert_not_called()
    descriptions.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.usefixtures("tool_call_policies_enabled")
@pytest.mark.parametrize(
    ("tool_class", "tool_args", "raw"),
    [
        (
            RunCommand,
            {"program": "npm", "args": "publish --access public"},
            "npm publish --access public",
        ),
        (RunCommand, {"program": "ls"}, "ls"),
        (RunCommand, {"program": "npm", "args": "pub''lish"}, "npm publish"),
        (
            RunCommand,
            {"program": "npm", "args": ' "publish"  --tag  next'},
            "npm publish --tag next",
        ),
        (
            RunCommand,
            {"program": "git", "args": "commit -m 'fix the bug'"},
            "git commit -m 'fix the bug'",
        ),
        (ShellCommand, {"command": "cd ui && pnpm publish"}, "cd ui && pnpm publish"),
    ],
)
async def test_command_tools_ask_tool_call_policies_about_the_command(
    tool_call_policy_check, tool_class, tool_args, raw
):
    tool_call_policy_check.return_value.enforce.side_effect = ToolCallBlockedByPolicy(
        "Blocked by policy"
    )
    tool = tool_class(
        metadata={
            "gitlab_client": MagicMock(),
            "project": {"id": 2},
            "workflow_id": "1",
        }
    )

    with pytest.raises(ToolCallBlockedByPolicy):
        await tool._arun(**tool_args)

    tool_call_policy_check.return_value.enforce.assert_awaited_once_with(
        {"tool": {"name": "run_command", "facet": "command"}, "command": {"raw": raw}}
    )


@pytest.mark.parametrize(
    ("tool_class", "tool_args", "raw"),
    [
        (RunCommand, {"args": "-h"}, "-h"),
        (ShellCommand, {}, ""),
    ],
    ids=["run_command_without_program", "shell_command_without_command"],
)
def test_command_tools_describe_a_malformed_call_without_raising(
    tool_class, tool_args, raw
):
    assert tool_class()._tool_call_descriptions(tool_args)[0]["command"] == {"raw": raw}


@pytest.mark.parametrize(
    ("tool_class", "kwargs", "expected"),
    [
        (
            ReadFile,
            {"file_path": ".gitconfig"},
            [{"operation": "read", "path": ".gitconfig"}],
        ),
        (
            ReadFileChunked,
            {"file_path": ".gitconfig", "offset": 10},
            [{"operation": "read", "path": ".gitconfig"}],
        ),
        (
            ReadFiles,
            {"file_paths": ["README.md", ".env"]},
            [
                {"operation": "read", "path": "README.md"},
                {"operation": "read", "path": ".env"},
            ],
        ),
        (
            WriteFile,
            {"file_path": "a.rb", "contents": "x"},
            [{"operation": "write", "path": "a.rb"}],
        ),
        (
            EditFile,
            {"file_path": ".gitlab-ci.yml", "old_str": "a", "new_str": "b"},
            [{"operation": "edit", "path": ".gitlab-ci.yml"}],
        ),
        (
            Mkdir,
            {"directory_path": ".ssh"},
            [{"operation": "write", "path": ".ssh/"}],
        ),
        (
            ListDir,
            {"directory": ".ssh/"},
            [{"operation": "read", "path": ".ssh/"}],
        ),
        (Grep, {"keywords": "x"}, [{"operation": "read", "path": "./"}]),
        (
            GetRepositoryFiles,
            {"project_id": "2", "ref": "main", "file_paths": ["README.md", "*.pem"]},
            [{"operation": "read", "path": "README.md"}],
        ),
    ],
)
def test_file_tools_describe_every_path_they_touch(tool_class, kwargs, expected):
    tool = tool_class()

    assert tool._tool_call_descriptions(kwargs) == [
        {"tool": {"name": tool.name, "facet": "file"}, "file": file}
        for file in expected
    ]


@pytest.mark.parametrize(
    ("kwargs", "raw"),
    [
        (
            {"command": "push", "args": "--force origin main"},
            "git push --force origin main",
        ),
        (
            {"command": "git push", "args": "--force origin main"},
            "git push --force origin main",
        ),
        (
            {"command": "commit", "args": "-m 'fix the bug'"},
            "git commit -m 'fix the bug'",
        ),
    ],
    ids=["command_and_args", "leading_git", "quoted_args"],
)
def test_git_tool_describes_the_git_command_line_it_runs(kwargs, raw):
    assert GitCommand()._tool_call_descriptions(kwargs) == [
        {
            "tool": {"name": "run_git_command", "facet": "command"},
            "command": {"raw": raw},
        }
    ]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"project_id": "2", "ref": "main", "file_path": "certs/server.pem"},
        {"url": "https://gitlab.com/group/project/-/blob/main/certs/server.pem"},
    ],
    ids=["project_ref_and_path", "url"],
)
def test_get_repository_file_describes_the_file_it_reads(kwargs):
    tool = GetRepositoryFile(metadata={"gitlab_host": "gitlab.com"})

    assert tool._tool_call_descriptions(kwargs) == [
        {
            "tool": {"name": "get_repository_file", "facet": "file"},
            "file": {"operation": "read", "path": "certs/server.pem"},
        }
    ]


def test_get_repository_file_without_a_path_has_no_description():
    tool = GetRepositoryFile(metadata={"gitlab_host": "gitlab.com"})

    assert tool._tool_call_descriptions({"project_id": "2"}) == []


def test_create_commit_describes_every_file_its_actions_touch():
    actions = [
        {"action": "create", "file_path": "certs/new.pem", "content": "x"},
        CreateCommitAction(action="update", file_path="README.md", content="x"),
        {"action": "delete", "file_path": "old.rb"},
        {"action": "move", "file_path": "lib/b.rb", "previous_path": "lib/a.rb"},
    ]

    described = CreateCommit()._tool_call_descriptions({"actions": actions})

    assert [call["file"] for call in described] == [
        {"operation": "write", "path": "certs/new.pem"},
        {"operation": "edit", "path": "README.md"},
        {"operation": "delete", "path": "old.rb"},
        {"operation": "delete", "path": "lib/a.rb"},
        {"operation": "write", "path": "lib/b.rb"},
    ]
    assert {call["tool"]["facet"] for call in described} == {"file"}


@pytest.mark.parametrize(
    "actions",
    [
        None,
        [],
        [{"file_path": "no-action.rb"}],
        [{"action": "chmod", "file_path": "x"}],
    ],
    ids=["missing", "empty", "malformed", "unknown_action"],
)
def test_create_commit_without_file_actions_has_no_description(actions):
    assert CreateCommit()._tool_call_descriptions({"actions": actions}) == []


class McpFileArgs(BaseModel):
    project_id: str | None = None
    ref: str | None = None
    file_path: str | None = None


def mcp_tool(original_name):
    tool = McpTool(
        name=original_name,
        description="An MCP tool",
        args_schema=McpFileArgs,
        metadata={"gitlab_host": "gitlab.com"},
    )
    tool._original_mcp_name = original_name
    return tool


def test_gitlab_mcp_file_read_is_described_as_mcp_and_file():
    tool = mcp_tool("gitlab_get_repository_file")

    assert tool._tool_call_descriptions(
        {"project_id": "2", "ref": "main", "file_path": "certs/server.pem"}
    ) == [
        {
            "tool": {"name": "gitlab_get_repository_file", "facet": "mcp"},
            "mcp": {"server": "gitlab", "tool": "get_repository_file"},
        },
        {
            "tool": {"name": "get_repository_file", "facet": "file"},
            "file": {"operation": "read", "path": "certs/server.pem"},
        },
    ]


@pytest.mark.parametrize(
    ("original_name", "kwargs"),
    [
        ("gitlab_search", {"search": "certs/server.pem"}),
        ("gitlab_get_repository_file", {"project_id": "2"}),
    ],
    ids=["another_gitlab_tool", "a_file_read_without_a_path"],
)
def test_other_mcp_calls_are_described_only_as_mcp(original_name, kwargs):
    described = mcp_tool(original_name)._tool_call_descriptions(kwargs)

    assert [call["tool"]["facet"] for call in described] == ["mcp"]


@pytest.mark.parametrize(
    ("original_name", "expected"),
    [
        (
            "mcp__notes-server__delete_note",
            [{"server": "notes-server", "tool": "delete_note"}],
        ),
        (
            "mcp__library_docs__get_page",
            [{"server": "library_docs", "tool": "get_page"}],
        ),
        ("mcp-runcmd-server_run", [{"server": "mcp-runcmd-server", "tool": "run"}]),
        ("github_delete_repo", [{"server": "github", "tool": "delete_repo"}]),
        ("noseparator", []),
    ],
)
def test_mcp_tools_describe_their_server_and_tool(original_name, expected):
    assert mcp_tool(original_name)._tool_call_descriptions({}) == [
        {"tool": {"name": original_name, "facet": "mcp"}, "mcp": mcp}
        for mcp in expected
    ]


PATH_ARGUMENTS = {
    "file_path",
    "file_paths",
    "directory_path",
    "directory",
    "search_directory",
}


def test_every_file_tool_with_a_path_argument_describes_its_paths():
    undescribed = []
    for tool_class in _AGENT_PRIVILEGES["read_write_files"]:
        schema = tool_class.model_fields["args_schema"].default
        fields = set(getattr(schema, "model_fields", {}))
        described = (
            tool_class._tool_call_descriptions
            is not DuoBaseTool._tool_call_descriptions
        )
        if fields & PATH_ARGUMENTS and not described:
            undescribed.append(tool_class.model_fields["name"].default)

    assert not undescribed, (
        f"describe the paths these tools touch in _tool_call_descriptions: {undescribed}"
    )


@pytest.mark.asyncio
@pytest.mark.usefixtures("tool_call_policies_enabled")
async def test_arun_asks_about_every_path_of_a_multi_file_tool(tool_call_policy_check):
    tool = ReadFiles(
        metadata={
            "gitlab_client": MagicMock(),
            "project": {"id": 2},
            "workflow_id": "1",
        }
    )

    with patch.object(ReadFiles, "_execute", AsyncMock(return_value="read")):
        await tool._arun(file_paths=["README.md", ".env"])

    assert [
        call.args[0]["file"]["path"]
        for call in tool_call_policy_check.return_value.enforce.await_args_list
    ] == ["README.md", ".env"]


@pytest.fixture(name="approval_registry")
def approval_registry_fixture():
    init_approval_sources()
    yield
    approval_sources.set(None)


@pytest.fixture(name="verdict_registry")
def verdict_registry_fixture():
    init_tool_call_policy_verdicts()
    yield
    _verdicts_by_tool_call.set(None)


def governed_echo_tool(gitlab_client, decision):
    gitlab_client.apost.return_value = GitLabHttpResponse(
        status_code=200, body={"decision": decision}
    )

    return GovernedEchoTool(
        metadata={
            "gitlab_client": gitlab_client,
            "project": {"id": 2},
            "workflow_id": "workflow-1",
        }
    )


@pytest.mark.asyncio
@pytest.mark.usefixtures("tool_call_policies_enabled", "verdict_registry")
async def test_arun_runs_a_call_recorded_as_allowed_without_asking_gitlab(
    gitlab_client,
):
    tool = governed_echo_tool(gitlab_client, "deny")
    record_tool_call_policy_verdict("call-1", tool.name, ALLOW)

    with running_tool_call("call-1"):
        result = await tool._arun(raw="npm publish")

    assert result == "ran npm publish"
    gitlab_client.apost.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.usefixtures("tool_call_policies_enabled", "verdict_registry")
@pytest.mark.parametrize(
    ("message", "expected"),
    [
        ("No publishing", "No publishing"),
        ("", "governed_echo_tool is blocked by a tool call policy."),
    ],
    ids=["policy_message", "no_policy_message"],
)
async def test_arun_refuses_a_call_recorded_as_denied_without_asking_gitlab(
    gitlab_client, message, expected
):
    tool = governed_echo_tool(gitlab_client, "allow")
    record_tool_call_policy_verdict(
        "call-1", tool.name, ToolCallVerdict("deny", message)
    )

    with running_tool_call("call-1"):
        with pytest.raises(ToolCallBlockedByPolicy, match=expected):
            await tool._arun(raw="npm publish")

    gitlab_client.apost.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.usefixtures("tool_call_policies_enabled", "verdict_registry")
@pytest.mark.parametrize(
    "current_call", ["call-2", None], ids=["another_call", "no_current_call"]
)
async def test_arun_asks_gitlab_about_a_call_with_no_recorded_verdict(
    gitlab_client, current_call
):
    tool = governed_echo_tool(gitlab_client, "deny")
    record_tool_call_policy_verdict("call-1", tool.name, ALLOW)

    with running_tool_call(current_call):
        with pytest.raises(ToolCallBlockedByPolicy):
            await tool._arun(raw="npm publish")

    gitlab_client.apost.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.usefixtures("tool_call_policies_enabled", "verdict_registry")
async def test_arun_asks_gitlab_about_a_tool_that_another_tool_runs(gitlab_client):
    gitlab_client.apost.return_value = GitLabHttpResponse(
        status_code=200, body={"decision": "deny", "message": "No publishing"}
    )
    tool = RunTests(
        metadata={
            "gitlab_client": gitlab_client,
            "project": {"id": 2},
            "workflow_id": "workflow-1",
        }
    )
    record_tool_call_policy_verdict("call-1", tool.name, ALLOW)

    with running_tool_call("call-1"):
        with pytest.raises(ToolCallBlockedByPolicy, match="No publishing"):
            await tool._arun(command="npm publish")

    gitlab_client.apost.assert_awaited_once()
    body = json.loads(gitlab_client.apost.await_args.kwargs["body"])
    assert body["tool"] == {"name": "run_command", "facet": "command"}
    assert body["command"] == {"raw": "npm publish"}


@pytest.mark.asyncio
@pytest.mark.usefixtures("tool_call_policies_enabled")
async def test_arun_asks_gitlab_when_the_session_records_no_verdicts(gitlab_client):
    tool = governed_echo_tool(gitlab_client, "deny")
    record_tool_call_policy_verdict("call-1", tool.name, ALLOW)

    with running_tool_call("call-1"):
        with pytest.raises(ToolCallBlockedByPolicy):
            await tool._arun(raw="npm publish")

    gitlab_client.apost.assert_awaited_once()


class DefaultedEchoTool(GovernedEchoTool):
    class ArgsSchema(BaseModel):
        raw: str = Field(default="npm test", description="The text to echo")

    args_schema: Type[BaseModel] = ArgsSchema


@pytest.mark.asyncio
@pytest.mark.usefixtures("tool_call_policies_enabled")
@pytest.mark.parametrize(
    ("tool_options", "args", "raw"),
    [
        ({}, {}, "npm test"),
        ({"governed_echo_tool": {"raw": "npm ci"}}, {"raw": "npm publish"}, "npm ci"),
    ],
    ids=["schema_default", "tool_option"],
)
async def test_tool_call_policy_verdict_describes_the_args_the_tool_runs_with(
    gitlab_client, tool_options, args, raw
):
    gitlab_client.apost.return_value = GitLabHttpResponse(
        status_code=200, body={"decision": "allow"}
    )
    tool = DefaultedEchoTool(
        metadata={
            "gitlab_client": gitlab_client,
            "project": {"id": 2},
            "workflow_id": "workflow-1",
        }
    )
    toolset = Toolset(
        pre_approved={tool.name},
        all_tools={tool.name: tool},
        tool_options=tool_options,
        project={"id": 2},
    )
    given_args = dict(args)

    await toolset.tool_call_policy_verdict(tool.name, given_args)

    body = json.loads(gitlab_client.apost.await_args.kwargs["body"])
    assert body["command"] == {"raw": raw}
    assert given_args == args


def asking_tool(gitlab_client):
    gitlab_client.apost.return_value = GitLabHttpResponse(
        status_code=200, body={"decision": "ask", "message": "Publishing needs a yes"}
    )

    return GovernedEchoTool(
        metadata={
            "gitlab_client": gitlab_client,
            "project": {"id": 2},
            "workflow_id": "workflow-1",
        }
    )


@pytest.mark.asyncio
@pytest.mark.usefixtures("tool_call_policies_enabled", "approval_registry")
async def test_arun_runs_an_asked_call_the_user_approved(gitlab_client):
    tool = asking_tool(gitlab_client)
    record_approval_source("call-1", "user_explicit")

    with running_tool_call("call-1"):
        result = await tool._arun(raw="npm publish")

    assert result == "ran npm publish"


@pytest.mark.asyncio
@pytest.mark.usefixtures("tool_call_policies_enabled", "approval_registry")
@pytest.mark.parametrize(
    "current_call",
    ["call-2", "call-3", None],
    ids=["another_call", "preapproved_call", "no_current_call"],
)
async def test_arun_refuses_an_asked_call_the_user_did_not_approve(
    gitlab_client, current_call
):
    tool = asking_tool(gitlab_client)
    record_approval_source("call-1", "user_explicit")
    record_approval_source("call-3", "preapproved_config")

    with running_tool_call(current_call):
        with pytest.raises(ToolCallBlockedByPolicy, match="Publishing needs a yes"):
            await tool._arun(raw="npm publish")


@pytest.mark.asyncio
@pytest.mark.usefixtures("tool_call_policies_enabled", "approval_registry")
@pytest.mark.parametrize(
    ("approval_source", "user_approved"),
    [("user_explicit", True), ("preapproved_config", False)],
    ids=["user_approved_the_call", "preapproved_call"],
)
async def test_arun_tells_gitlab_whether_the_user_approved_the_call(
    gitlab_client, approval_source, user_approved
):
    tool = asking_tool(gitlab_client)
    record_approval_source("call-1", approval_source)

    with running_tool_call("call-1", tool.name):
        with contextlib.suppress(ToolCallBlockedByPolicy):
            await tool._arun(raw="npm publish")

    body = json.loads(gitlab_client.apost.await_args.kwargs["body"])
    assert body["tool_call_id"] == "call-1"
    assert body["user_approved"] is user_approved


@pytest.mark.asyncio
@pytest.mark.usefixtures(
    "tool_call_policies_enabled", "approval_registry", "verdict_registry"
)
async def test_arun_does_not_count_the_users_approval_for_a_tool_another_tool_runs(
    gitlab_client,
):
    gitlab_client.apost.return_value = GitLabHttpResponse(
        status_code=200, body={"decision": "deny", "message": "No publishing"}
    )
    tool = RunTests(
        metadata={
            "gitlab_client": gitlab_client,
            "project": {"id": 2},
            "workflow_id": "workflow-1",
        }
    )
    record_approval_source("call-1", "user_explicit")
    record_tool_call_policy_verdict("call-1", tool.name, ALLOW)

    with running_tool_call("call-1", tool.name):
        with pytest.raises(ToolCallBlockedByPolicy):
            await tool._arun(command="npm publish")

    body = json.loads(gitlab_client.apost.await_args.kwargs["body"])
    assert body["tool"] == {"name": "run_command", "facet": "command"}
    assert body["tool_call_id"] == "call-1"
    assert body["user_approved"] is False


@pytest.mark.asyncio
@pytest.mark.usefixtures("tool_call_policies_enabled", "approval_registry")
async def test_tool_call_policy_verdict_tells_gitlab_which_call_it_decides(
    gitlab_client,
):
    tool = asking_tool(gitlab_client)
    record_approval_source("call-1", "user_explicit")

    await tool.tool_call_policy_verdict({"raw": "npm publish"}, "call-1")

    body = json.loads(gitlab_client.apost.await_args.kwargs["body"])
    assert body["tool_call_id"] == "call-1"
    assert body["user_approved"] is False


@pytest.mark.asyncio
@pytest.mark.usefixtures("tool_call_policies_enabled")
async def test_tool_call_policy_verdict_is_the_strictest_of_its_paths(gitlab_client):
    gitlab_client.apost.side_effect = [
        GitLabHttpResponse(
            status_code=200, body={"decision": "ask", "message": "Secrets need a yes"}
        ),
        GitLabHttpResponse(
            status_code=200, body={"decision": "deny", "message": "No keys"}
        ),
        GitLabHttpResponse(status_code=200, body={"decision": "allow"}),
    ]
    tool = ReadFiles(
        metadata={
            "gitlab_client": gitlab_client,
            "project": {"id": 2},
            "workflow_id": "workflow-1",
        }
    )

    verdict = await tool.tool_call_policy_verdict(
        {"file_paths": [".env", "id_rsa", "README.md"]}
    )

    assert verdict == ToolCallVerdict("deny", "No keys")
    assert gitlab_client.apost.await_count == 3


@pytest.mark.asyncio
@pytest.mark.usefixtures("tool_call_policies_enabled")
async def test_toolset_asks_the_tool_for_its_verdict(gitlab_client):
    toolset = Toolset(
        pre_approved=set(), all_tools={"echo": asking_tool(gitlab_client)}
    )

    assert await toolset.tool_call_policy_verdict(
        "governed_echo_tool", {"raw": "npm publish"}
    ) == ToolCallVerdict("ask", "Publishing needs a yes")


@pytest.mark.asyncio
async def test_toolset_allows_a_tool_it_does_not_have():
    toolset = Toolset(pre_approved=set(), all_tools={})

    assert await toolset.tool_call_policy_verdict("unknown_tool", {}) == ALLOW
