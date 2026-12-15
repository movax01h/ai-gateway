# pylint: disable=file-naming-for-tests
"""Run a clean submit_mr_review call through Toolset and ainvoke.

This cross-cutting probe keeps flow option resolution and tool execution integrated. The tools test conftest replaces
DuoBaseTool._arun, so this test lives outside that directory.
"""

import json
from unittest.mock import AsyncMock, Mock, patch

import pytest

from duo_workflow_service.gitlab.http_client import GitLabHttpResponse
from duo_workflow_service.tools.mr_review import SubmitMrReview
from duo_workflow_service.tools.toolset import Toolset

MOD = "duo_workflow_service.tools.mr_review"


@pytest.mark.asyncio
async def test_pinned_note_when_clean_reaches_the_clean_path():
    client = Mock()
    client.apost = AsyncMock(
        side_effect=[
            GitLabHttpResponse(status_code=204, body=""),
            GitLabHttpResponse(status_code=201, body=json.dumps({"id": 1})),
        ]
    )
    client.aget = AsyncMock(
        side_effect=[
            GitLabHttpResponse(
                status_code=200,
                body=json.dumps({"reviewers": [{"id": 7, "username": "sr-bot"}]}),
            ),
            GitLabHttpResponse(
                status_code=200,
                body=json.dumps({"id": 7, "username": "sr-bot", "bot": True}),
            ),
        ]
    )
    client.graphql = AsyncMock(
        return_value={"mergeRequestSetReviewers": {"errors": []}}
    )
    tool = SubmitMrReview(
        metadata={
            "gitlab_client": client,
            "gitlab_host": "gitlab.com",
            "project": None,
            "flow_inputs": {
                "agent_platform_standard_context": {"service_account_name": "sr-bot"}
            },
        }
    )
    toolset = Toolset(
        pre_approved=set(),
        all_tools={tool.name: tool},
        tool_options={tool.name: {"summary_internal": True, "note_when_clean": True}},
    )

    model_args = {
        "project_id": 123,
        "merge_request_iid": 45,
        "comments": [],
        "summary": "No findings",
    }
    args = toolset.resolve_tool_args(tool.name, model_args)

    with (
        patch(f"{MOD}.supports_set_reviewers_mutation", return_value=True),
        patch(
            f"{MOD}.resolve_identifier_to_path",
            new=AsyncMock(return_value="group/project"),
        ),
    ):
        # Same call shape as the v1 agent tool node.
        await tool.ainvoke(
            {"name": tool.name, "args": args, "id": "call-1", "type": "tool_call"}
        )

    publish_call, note_call = client.apost.call_args_list
    assert publish_call.kwargs["path"].endswith("/draft_notes/bulk_publish")
    assert json.loads(publish_call.kwargs["body"]) == {
        "ids": [],
        "reviewer_state": "reviewed",
    }
    assert note_call.kwargs["path"].endswith("/merge_requests/45/notes")
    assert json.loads(note_call.kwargs["body"]) == {
        "body": "No findings",
        "internal": True,
    }
    client.graphql.assert_called_once()
