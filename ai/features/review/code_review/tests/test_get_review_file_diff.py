import asyncio
import copy
import json
from unittest.mock import AsyncMock, patch

import pytest
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import ToolException
from langchain_core.utils.function_calling import convert_to_openai_tool

from ai.features.review.code_review.components import get_review_file_diff
from ai.features.review.code_review.components.get_review_file_diff import (
    GetReviewFileDiff,
    GetReviewFileDiffInput,
)
from duo_workflow_service.agent_platform.v1.components.agent.nodes.agent_node import (
    AgentNode,
)
from duo_workflow_service.agent_platform.v1.components.deterministic_step.validation import (
    select_validated_tool,
)
from duo_workflow_service.agent_platform.v1.flows import flow_config
from duo_workflow_service.agent_platform.v1.flows.flow_config import FlowConfig
from duo_workflow_service.gitlab.http_client import GitLabHttpResponse
from duo_workflow_service.tools.toolset import Toolset

_SMALL = "@@ -1 +1 @@\n-old\n+new"
# Larger than one response's size budget, so it can't share a response with another diff.
_LARGE = "@@ -1,1 +1,40001 @@\n a\n" + "+line\n" * 40000


def _diff(path, diff=_SMALL, **extra):
    return {
        "old_path": path,
        "new_path": path,
        "generated_file": False,
        "renamed_file": False,
        "diff": diff,
        **extra,
    }


@pytest.fixture(name="tool")
def tool_fixture(gitlab_client_mock, metadata):
    diffs = [
        _diff("a.rb"),
        _diff("large.rb", _LARGE),
        _diff("c.rb"),
        _diff("moved.rb", "", old_path="old.rb", renamed_file=True),
        _diff("generated.js", generated_file=True),
    ]
    gitlab_client_mock.aget = AsyncMock(
        return_value=GitLabHttpResponse(status_code=200, body=json.dumps(diffs))
    )
    return GetReviewFileDiff(metadata=metadata)


async def _fetch(tool, *paths):
    return await tool._execute(project_id=1, merge_request_iid=123, paths=list(paths))


@pytest.mark.asyncio
async def test_returns_plain_diffs_for_several_paths(tool):
    response = await _fetch(tool, "a.rb", "c.rb")

    assert "diff --git a/a.rb b/a.rb\n@@ -1 +1 @@\n-old\n+new" in response
    assert "diff --git a/c.rb b/c.rb" in response
    assert "<file_diff" not in response


@pytest.mark.asyncio
async def test_defers_paths_that_do_not_fit_in_one_response(tool):
    response = await _fetch(tool, "a.rb", "large.rb", "c.rb")

    assert "diff --git a/large.rb" not in response
    assert "Fetch these in another call:\n- large.rb" in response
    # A deferred path is not read yet, and a later path that fits is still returned.
    assert "diff --git a/c.rb b/c.rb" in response
    assert "2 of 4 changed files read. 2 left" in response


@pytest.mark.asyncio
async def test_returns_a_diff_larger_than_the_budget_when_it_comes_first(tool):
    response = await _fetch(tool, "large.rb")

    assert "diff --git a/large.rb b/large.rb" in response


@pytest.mark.asyncio
async def test_says_when_a_path_has_no_reviewable_diff(tool):
    response = await _fetch(tool, "generated.js", "missing.rb", "moved.rb")

    assert "No reviewable diff for generated.js" in response
    assert "No reviewable diff for missing.rb" in response
    # A pure rename is on the changed-files list, so asking for it counts as reading it.
    assert "1 of 4 changed files read" in response


@pytest.mark.asyncio
async def test_progress_counts_across_calls_until_every_file_is_read(tool):
    first = await _fetch(tool, "a.rb")
    second = await _fetch(tool, "a.rb", "large.rb", "c.rb", "moved.rb")

    assert first.endswith(
        "1 of 4 changed files read. 3 left to read before you submit, including:\n"
        "- large.rb\n- c.rb\n- moved.rb"
    )
    assert "3 of 4 changed files read" in second
    assert (await _fetch(tool, "large.rb")).endswith("All 4 changed files read.")


@pytest.mark.asyncio
async def test_fetches_the_merge_request_diffs_once_per_review(
    tool, gitlab_client_mock
):
    await _fetch(tool, "a.rb")
    await _fetch(tool, "c.rb")

    assert gitlab_client_mock.aget.await_count == 1


@pytest.mark.asyncio
async def test_calls_sent_in_one_turn_share_one_fetch(tool, gitlab_client_mock):
    await asyncio.gather(_fetch(tool, "a.rb"), _fetch(tool, "c.rb"))

    assert gitlab_client_mock.aget.await_count == 1


@pytest.mark.asyncio
async def test_a_call_for_another_merge_request_gets_its_own_diffs(
    tool, gitlab_client_mock
):
    await _fetch(tool, "a.rb")
    gitlab_client_mock.aget.return_value = GitLabHttpResponse(
        status_code=200, body=json.dumps([_diff("other.rb")])
    )

    response = await tool._execute(
        project_id=1, merge_request_iid=456, paths=["other.rb"]
    )

    assert "diff --git a/other.rb b/other.rb" in response
    assert "diff --git a/a.rb b/a.rb" in await _fetch(tool, "a.rb")
    assert gitlab_client_mock.aget.await_count == 2


@pytest.mark.asyncio
async def test_rejects_a_call_without_a_merge_request(tool):
    with pytest.raises(ToolException):
        await tool._execute(project_id=1, paths=["a.rb"])


def test_is_offered_to_the_standard_flow_only():
    assert GetReviewFileDiff.allowed_flows == frozenset({"standard_code_review"})


# The reviewer's prompt inputs: the flow passes the merge request's ids as strings.
_REVIEW = {"project_id": "1", "merge_request_iid": "123"}


def test_objects_before_any_diff_was_fetched(tool):
    objection = tool.completion_objection(_REVIEW)

    assert objection.startswith(
        "Coverage check: you have not read the diff of any changed file."
    )
    assert "project_id=1 and merge_request_iid=123" in objection


@pytest.mark.asyncio
async def test_objects_until_every_changed_file_was_answered(tool):
    # large.rb is deferred here, so it is still unread.
    await _fetch(tool, "a.rb", "large.rb", "c.rb", "moved.rb")
    objection = tool.completion_objection(_REVIEW)
    assert objection.startswith(
        "Coverage check: you have not read the diff of 1 of the 4 changed files."
    )
    assert objection.endswith("read again:\n- large.rb")

    await _fetch(tool, "large.rb")
    assert tool.completion_objection(_REVIEW) is None


@pytest.mark.asyncio
async def test_a_path_read_from_another_merge_request_does_not_count(tool):
    await tool._execute(project_id=1, merge_request_iid=456, paths=["a.rb", "c.rb"])
    await _fetch(tool, "large.rb", "moved.rb")

    assert tool.completion_objection(_REVIEW).endswith("read again:\n- a.rb\n- c.rb")


def test_lets_the_review_through_after_repeated_objections(tool):
    assert tool.completion_objection(_REVIEW) is not None
    assert tool.completion_objection(_REVIEW) is not None
    assert tool.completion_objection(_REVIEW) is None


def test_stops_objecting_before_the_agent_node_would_declare_the_agent_stuck(tool):
    # Each objection also counts towards AgentNode's cap when the reviewer resubmits right away.
    objections = 0
    while tool.completion_objection(_REVIEW):
        objections += 1

    assert objections < AgentNode._MAX_ANSWER_REJECTIONS


@pytest.mark.asyncio
async def test_lets_the_review_through_once_the_diff_budget_is_spent(tool):
    await _fetch(tool, "a.rb")

    with patch.object(get_review_file_diff, "_DIFF_BUDGET_BYTES", 1):
        assert tool.completion_objection(_REVIEW) is None


@pytest.mark.parametrize(
    ("variables", "missing"),
    [
        ({}, ["project_id", "merge_request_iid"]),
        ({"project_id": "1"}, ["merge_request_iid"]),
    ],
)
def test_warns_when_the_inputs_do_not_name_the_merge_request(tool, variables, missing):
    with patch.object(get_review_file_diff.logger, "warning") as warning:
        assert tool.completion_objection(variables) is None

    assert warning.call_args.kwargs == {"missing_inputs": missing}


@pytest.mark.parametrize(
    "mr_data",
    [
        "<input>\n<changed_files>\n\n</changed_files>\n</input>",
        ["<input>\\n<changed_files>\\n\\n</changed_files>\\n</input>"],
    ],
    ids=["plain", "escaped_newlines"],
)
def test_does_not_object_when_the_merge_request_has_no_file_to_review(tool, mr_data):
    # Every changed file is generated or excluded, so the reviewer has no diff to fetch.
    assert tool.completion_objection({**_REVIEW, "mr_data": mr_data}) is None
    assert tool._tallies[("1", "123")].objections == 0


def test_objects_when_the_context_lists_files_and_none_was_fetched(tool):
    context = {**_REVIEW, "mr_data": "<changed_files>\n- a.rb\n</changed_files>"}

    assert tool.completion_objection(context) is not None


async def _history_of(tool, *calls):
    """The reviewer's conversation after these diff calls, as the flow state keeps it."""
    history = []
    for index, paths in enumerate(calls):
        call_id = f"call_{index}"
        history.append(
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": tool.name,
                        "args": {
                            "project_id": 1,
                            "merge_request_iid": 123,
                            "paths": list(paths),
                        },
                        "id": call_id,
                    }
                ],
            )
        )
        history.append(
            ToolMessage(content=await _fetch(tool, *paths), tool_call_id=call_id)
        )
    return history


def _objections(tool, count):
    """The coverage check's objections as the reviewer's conversation keeps them."""
    return [
        ToolMessage(content=tool.completion_objection(_REVIEW), tool_call_id="answer")
        for _ in range(count)
    ]


async def _report(tool, history=None):
    # As the flow's step calls it: every input arrives as a string.
    return await tool.ainvoke(
        {
            "project_id": "1",
            "merge_request_iid": "123",
            "coverage_report": "true",
            "review_history": history,
        }
    )


@pytest.mark.asyncio
async def test_coverage_report_is_complete_once_every_file_was_read(tool):
    history = await _history_of(tool, ["a.rb", "c.rb", "moved.rb"], ["large.rb"])

    assert await _report(tool, history) == {
        "partial": False,
        "total_files": 4,
        "unread_count": 0,
        "unread_files": [],
        "stop_reason": "complete",
    }


@pytest.mark.asyncio
async def test_coverage_report_names_the_files_left_unread(tool):
    history = await _history_of(tool, ["a.rb"]) + _objections(tool, 2)

    with patch.object(get_review_file_diff.logger, "info") as info:
        report = await _report(tool, history)

    assert report == {
        "partial": True,
        "total_files": 4,
        "unread_count": 3,
        "unread_files": ["large.rb", "c.rb", "moved.rb"],
        "stop_reason": "objection_limit",
    }
    info.assert_called_once_with(
        "Review coverage",
        project_id="1",
        merge_request_iid="123",
        files_total=4,
        files_read=1,
        objections=2,
        returned_bytes=len("diff --git a/a.rb b/a.rb\n" + _SMALL),
        stop_reason="objection_limit",
    )


@pytest.mark.asyncio
async def test_coverage_report_says_when_the_diff_budget_stopped_the_check(tool):
    history = await _history_of(tool, ["a.rb"])

    with patch.object(get_review_file_diff, "_DIFF_BUDGET_BYTES", 1):
        assert (await _report(tool, history))["stop_reason"] == "size_budget"


@pytest.mark.asyncio
async def test_coverage_report_says_when_the_check_never_held_the_review_back(tool):
    history = await _history_of(tool, ["a.rb"])

    assert (await _report(tool, history))["stop_reason"] == "not_enforced"


@pytest.mark.asyncio
async def test_coverage_report_fetches_the_diffs_the_reviewer_never_did(
    tool, gitlab_client_mock
):
    report = await _report(tool)

    assert report["unread_count"] == report["total_files"] == 4
    assert gitlab_client_mock.aget.await_count == 1


@pytest.mark.asyncio
async def test_coverage_report_caps_the_listed_files(gitlab_client_mock, metadata):
    diffs = [_diff(f"file_{index}.rb") for index in range(30)]
    gitlab_client_mock.aget = AsyncMock(
        return_value=GitLabHttpResponse(status_code=200, body=json.dumps(diffs))
    )

    report = await _report(GetReviewFileDiff(metadata=metadata))

    assert report["unread_count"] == 30
    assert len(report["unread_files"]) == 20


def test_the_coverage_report_is_for_the_flow_step_and_hidden_from_the_reviewer(tool):
    parameters = convert_to_openai_tool(tool)["function"]["parameters"]

    assert "coverage_report" not in parameters["properties"]
    assert "review_history" not in parameters["properties"]
    assert "paths" in parameters["properties"]
    assert (
        select_validated_tool(
            tool,
            tool.name,
            {"project_id", "merge_request_iid", "coverage_report", "review_history"},
        )
        is tool
    )


@pytest.mark.asyncio
async def test_the_flow_overrides_a_coverage_report_and_project_the_reviewer_asks_for(
    tool, project_mock
):
    # Hiding an argument from the schema doesn't stop a model from passing it: the flow's tool options do.
    with patch.dict(flow_config._FEATURE_FLOW_ROOTS):
        flow_config.discover_feature_flow_configs()
        flow = FlowConfig.from_yaml_config("standard_code_review", "3.0.0-dev")
    review = next(
        component for component in flow.components if component["name"] == "review"
    )
    options = next(
        item[tool.name]
        for item in review["toolset"]
        if isinstance(item, dict) and tool.name in item
    )
    toolset = Toolset(
        pre_approved={tool.name},
        all_tools={tool.name: tool},
        tool_options={tool.name: options},
        project=project_mock,
    )

    args = toolset.resolve_tool_args(
        tool.name,
        {
            "project_id": "group/project",
            "merge_request_iid": 123,
            "paths": ["a.rb"],
            "coverage_report": True,
        },
    )
    with patch.object(get_review_file_diff.logger, "info") as info:
        response = await tool.ainvoke(
            {"name": tool.name, "args": args, "id": "call_1", "type": "tool_call"}
        )

    assert "diff --git a/a.rb b/a.rb" in response.content
    info.assert_not_called()
    # Counted under the project the coverage check and the report are keyed on.
    assert "you have not read the diff of 3 of the 4" in tool.completion_objection(
        _REVIEW
    )


@pytest.fixture(name="reconnected")
def reconnected_fixture(metadata):
    # A reconnect builds every tool again, so the review goes on with an instance that has counted nothing.
    return GetReviewFileDiff(metadata=metadata)


@pytest.mark.asyncio
async def test_coverage_report_after_a_reconnect_counts_the_reads_in_the_conversation(
    tool, reconnected
):
    history = await _history_of(tool, ["a.rb", "c.rb", "moved.rb"], ["large.rb"])

    assert await _report(reconnected, history) == {
        "partial": False,
        "total_files": 4,
        "unread_count": 0,
        "unread_files": [],
        "stop_reason": "complete",
    }


@pytest.mark.asyncio
async def test_a_path_deferred_before_a_reconnect_is_still_unread(tool, reconnected):
    history = await _history_of(tool, ["a.rb", "large.rb", "c.rb", "moved.rb"])

    report = await _report(reconnected, history)

    assert report["unread_files"] == ["large.rb"]


@pytest.mark.asyncio
async def test_a_failed_call_in_the_conversation_read_nothing(tool, reconnected):
    history = await _history_of(tool, ["a.rb"])
    history[-1] = ToolMessage(
        content="Tool call failed: 500", tool_call_id=history[-1].tool_call_id
    )

    report = await _report(reconnected, history)

    assert report["unread_count"] == 4


@pytest.mark.asyncio
async def test_a_call_for_another_merge_request_in_the_conversation_does_not_count(
    tool, reconnected
):
    history = await _history_of(tool, ["a.rb"])
    history[0].tool_calls[0]["args"]["merge_request_iid"] = 999

    report = await _report(reconnected, history)

    assert report["unread_count"] == 4


@pytest.mark.asyncio
async def test_coverage_report_counts_the_objections_and_bytes_in_the_conversation(
    tool, reconnected
):
    history = await _history_of(tool, ["a.rb"]) + _objections(tool, 2)

    with patch.object(get_review_file_diff.logger, "info") as info:
        report = await _report(reconnected, history)

    assert report["stop_reason"] == "objection_limit"
    assert info.call_args.kwargs["objections"] == 2
    assert info.call_args.kwargs["returned_bytes"] > 0


@pytest.mark.asyncio
async def test_coverage_report_matches_when_the_reviewer_used_its_own_copy_of_the_tool(
    tool,
):
    # A toolset with tool options holds a copy of the tool, so the step's instance never saw the reviewer's calls.
    reviewers = copy.copy(tool)
    history = await _history_of(reviewers, ["a.rb", "c.rb", "moved.rb"], ["large.rb"])

    with patch.object(get_review_file_diff.logger, "info") as info:
        report = await _report(tool, history)

    assert report["stop_reason"] == "complete"
    assert info.call_args.kwargs["files_read"] == 4
    assert info.call_args.kwargs["returned_bytes"] > 0


@pytest.mark.asyncio
async def test_coverage_report_counts_reads_that_compaction_dropped_from_the_conversation(
    tool,
):
    reviewers = copy.copy(tool)
    history = await _history_of(reviewers, ["a.rb", "c.rb", "moved.rb"], ["large.rb"])

    # Compaction replaced the first call and its response with a summary.
    with patch.object(get_review_file_diff.logger, "info") as info:
        report = await _report(tool, history[2:])

    assert report["stop_reason"] == "complete"
    # The bytes of the dropped call still count: the reviewer's copy shares its tally with the step's instance.
    assert (
        info.call_args.kwargs["returned_bytes"]
        == reviewers._tallies[("1", "123")].returned_bytes
        > len(_LARGE)
    )


@pytest.mark.asyncio
async def test_coverage_report_counts_objections_that_compaction_dropped_from_the_conversation(
    tool,
):
    reviewers = copy.copy(tool)
    history = await _history_of(reviewers, ["a.rb"]) + _objections(reviewers, 2)

    report = await _report(tool, history[:2])

    assert report["stop_reason"] == "objection_limit"


@pytest.mark.asyncio
async def test_bytes_counted_from_the_conversation_match_the_reviewers_count(
    gitlab_client_mock, metadata
):
    # A diff that quotes the tool's own notes: the count never reads a response back, so they change nothing.
    quoting = (
        "@@ -1,2 +1,2 @@\n"
        "+Fetch these in another call:\n"
        "- c.rb\n"
        "+All 5 changed files read."
    )
    diffs = [
        _diff("a.rb"),
        _diff("quoting.rb", quoting),
        _diff("c.rb"),
        _diff("large.rb", _LARGE),
        _diff("generated.js", generated_file=True),
    ]
    gitlab_client_mock.aget = AsyncMock(
        return_value=GitLabHttpResponse(status_code=200, body=json.dumps(diffs))
    )
    tool = GetReviewFileDiff(metadata=metadata)
    # A toolset with tool options holds a copy of the tool, so the step's instance never saw the reviewer's calls.
    reviewers = copy.copy(tool)
    history = await _history_of(
        reviewers,
        # Several diffs and an unreviewable path in one response, then one with a real deferred list.
        # A path listed twice is returned, and counted, once.
        ["a.rb", "quoting.rb", "generated.js", "a.rb"],
        ["c.rb", "large.rb"],
        ["large.rb"],
    )

    # A reconnected instance holds no tally, so the count comes from the conversation alone.
    with patch.object(get_review_file_diff.logger, "info") as info:
        report = await _report(GetReviewFileDiff(metadata=metadata), history)

    assert report["stop_reason"] == "complete"
    assert (
        info.call_args.kwargs["returned_bytes"]
        == reviewers._tallies[("1", "123")].returned_bytes
    )


def test_display_message_counts_the_requested_files(tool):
    args = GetReviewFileDiffInput(
        project_id=1, merge_request_iid=123, paths=["a.rb", "c.rb"]
    )

    assert tool.format_display_message(args) == "Read the diffs of 2 files"


def test_display_message_for_the_coverage_report(tool):
    args = GetReviewFileDiffInput(
        project_id=1, merge_request_iid=123, coverage_report=True
    )

    assert tool.format_display_message(args) == "Check that every changed file was read"
