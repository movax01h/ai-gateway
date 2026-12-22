import asyncio
import json
from unittest.mock import AsyncMock

import pytest
from langchain_core.tools import ToolException

from ai.features.review.code_review.components.get_review_file_diff import (
    GetReviewFileDiff,
    GetReviewFileDiffInput,
)
from duo_workflow_service.agent_platform.v1.components.agent.nodes.agent_node import (
    AgentNode,
)
from duo_workflow_service.gitlab.http_client import GitLabHttpResponse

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


_CONTEXT = {
    "mr_data": "<input>\n<changed_files>\n- a.rb\n- large.rb\n- c.rb\n- moved.rb\n</changed_files>\n</input>"
}


def test_objects_before_any_diff_was_fetched(tool):
    objection = tool.completion_objection(_CONTEXT)

    assert objection.startswith(
        "Coverage check: you have not read the diff of 4 of the 4 changed files."
    )
    assert objection.endswith("- a.rb\n- large.rb\n- c.rb\n- moved.rb")


@pytest.mark.asyncio
async def test_objects_until_every_listed_file_was_answered(tool):
    # large.rb is deferred here, so it is still unread.
    await _fetch(tool, "a.rb", "large.rb", "c.rb", "moved.rb")
    assert tool.completion_objection(_CONTEXT).endswith("read again:\n- large.rb")

    await _fetch(tool, "large.rb")
    assert tool.completion_objection(_CONTEXT) is None


def test_reads_escaped_paths_from_the_changed_files_list(tool):
    context = {"mr_data": ["<changed_files>\n- dir/b &amp; c.rb\n</changed_files>"]}

    assert tool.completion_objection(context).endswith("- dir/b & c.rb")


def test_lets_the_review_through_after_repeated_objections(tool):
    assert tool.completion_objection(_CONTEXT) is not None
    assert tool.completion_objection(_CONTEXT) is not None
    assert tool.completion_objection(_CONTEXT) is None


def test_stops_objecting_before_the_agent_node_would_declare_the_agent_stuck(tool):
    # Each objection also counts towards AgentNode's cap when the reviewer resubmits right away.
    objections = 0
    while tool.completion_objection(_CONTEXT):
        objections += 1

    assert objections < AgentNode._MAX_ANSWER_REJECTIONS


def test_lets_the_review_through_once_the_diff_budget_is_spent(tool):
    tool._returned_bytes = 1200 * 1024

    assert tool.completion_objection(_CONTEXT) is None


def test_does_not_object_when_the_context_lists_no_changed_files(tool):
    assert tool.completion_objection({"mr_data": "<input></input>"}) is None
    assert tool.completion_objection({}) is None


def test_reads_a_changed_files_list_whose_newlines_arrive_escaped(tool):
    # A step's tool response can reach the prompt variables serialized, with its newlines as backslash-n.
    context = {
        "mr_data": "<input>\\n<changed_files>\\n- a.rb\\n- c.rb\\n</changed_files>\\n</input>"
    }

    assert tool.completion_objection(context).endswith("- a.rb\n- c.rb")


def test_display_message_counts_the_requested_files(tool):
    args = GetReviewFileDiffInput(
        project_id=1, merge_request_iid=123, paths=["a.rb", "c.rb"]
    )

    assert tool.format_display_message(args) == "Read the diffs of 2 files"
