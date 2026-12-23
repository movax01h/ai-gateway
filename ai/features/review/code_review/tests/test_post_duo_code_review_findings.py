import json
from unittest.mock import AsyncMock

import pytest
from langchain_core.tools import ToolException
from langchain_core.utils.function_calling import convert_to_openai_tool

from ai.features.review.code_review.components.post_duo_code_review_findings import (
    PostDuoCodeReviewFindings,
    PostDuoCodeReviewFindingsInput,
    coverage_notice,
    truncation_notice,
)
from duo_workflow_service.agent_platform.v1.components.deterministic_step.validation import (
    select_validated_tool,
)
from duo_workflow_service.gitlab.http_client import GitLabHttpResponse
from duo_workflow_service.tools.tool_output_manager import TruncationConfig

FINDING = {
    "file": "app/models/user.rb",
    "new_line": 42,
    "target_code": "  return true",
    "severity": "critical",
    "category": "fail-open",
    "message": "Fails open when the check errors.",
    "confidence": 9,
}


def finding(**overrides):
    return {**FINDING, **overrides}


def previous(status, file="app/models/user.rb", note="Nil check on `user`."):
    return {"file": file, "status": status, "note": note}


def success_response():
    return GitLabHttpResponse(
        status_code=200, body=json.dumps({"message": "Comments added successfully"})
    )


def posted_review(gitlab_client_mock):
    body = json.loads(gitlab_client_mock.apost.call_args.kwargs["body"])
    return body, json.loads(body["review_output"])


class TestInputCoercion:
    @pytest.mark.parametrize(("raw", "expected"), [("0", 0), ("7", 7), (5, 5)])
    def test_min_confidence_accepts_flow_config_strings(self, raw, expected):
        args = PostDuoCodeReviewFindingsInput(
            project_id=1, merge_request_iid=2, min_confidence=raw
        )

        assert args.min_confidence == expected

    def test_summary_may_be_absent(self):
        args = PostDuoCodeReviewFindingsInput(project_id=1, merge_request_iid=2)

        assert args.summary is None


@pytest.mark.asyncio
async def test_post_duo_code_review_findings_success(gitlab_client_mock, metadata):
    gitlab_client_mock.apost = AsyncMock(return_value=success_response())
    tool = PostDuoCodeReviewFindings(metadata=metadata)

    # ainvoke, not _arun: the flow passes min_confidence as a string literal and the
    # args schema is what coerces it.
    response = await tool.ainvoke(
        {
            "project_id": 123,
            "merge_request_iid": 45,
            "findings": [finding(new_line=1, severity="minor"), finding(new_line=2)],
            "summary": "I focused on the auth changes.",
            "min_confidence": "0",
        }
    )

    assert json.loads(response) == {
        "status": "success",
        "message": "Review posted to MR !45",
        "published": 2,
        "suppressed_below_threshold": 0,
    }
    body, review = posted_review(gitlab_client_mock)
    assert body["project_id"] == 123
    assert body["merge_request_iid"] == 45
    assert body["workflow_id"] == "test-workflow-123"
    # Critical publishes before minor, and the summary is the reviewer's narrative.
    assert [f["new_line"] for f in review["findings"]] == [2, 1]
    assert review["summary"] == "I focused on the auth changes."


@pytest.mark.asyncio
async def test_post_duo_code_review_findings_renders_the_comment_body(
    gitlab_client_mock, metadata
):
    gitlab_client_mock.apost = AsyncMock(return_value=success_response())
    tool = PostDuoCodeReviewFindings(metadata=metadata)

    await tool._arun(
        project_id=123,
        merge_request_iid=45,
        findings=[finding(custom_instruction_ref="No fail-open guards")],
        summary="s",
    )

    _, review = posted_review(gitlab_client_mock)
    assert review["findings"] == [
        {
            "file": "app/models/user.rb",
            "new_line": 42,
            "target_code": "  return true",
            "message": (
                "According to custom instructions in 'No fail-open guards': "
                "Fails open when the check errors."
            ),
            "severity": "critical",
            "category": "fail-open",
            "confidence": 9,
        }
    ]


@pytest.mark.asyncio
async def test_post_duo_code_review_findings_applies_the_confidence_gate(
    gitlab_client_mock, metadata
):
    gitlab_client_mock.apost = AsyncMock(return_value=success_response())
    tool = PostDuoCodeReviewFindings(metadata=metadata)

    response = await tool.ainvoke(
        {
            "project_id": 123,
            "merge_request_iid": 45,
            "findings": [
                finding(new_line=1, confidence=2),
                finding(new_line=2, confidence=9),
            ],
            "summary": "",
            "min_confidence": "5",
        }
    )

    assert json.loads(response)["published"] == 1
    assert json.loads(response)["suppressed_below_threshold"] == 1
    _, review = posted_review(gitlab_client_mock)
    assert [f["new_line"] for f in review["findings"]] == [2]
    assert review["summary"] == "1 finding (1 critical) across 1 file."


@pytest.mark.asyncio
async def test_post_duo_code_review_findings_clean_review_posts_summary_only(
    gitlab_client_mock, metadata
):
    gitlab_client_mock.apost = AsyncMock(return_value=success_response())
    tool = PostDuoCodeReviewFindings(metadata=metadata)

    await tool._arun(
        project_id=123, merge_request_iid=45, findings=[], summary="- Well tested"
    )

    _, review = posted_review(gitlab_client_mock)
    assert review == {"findings": [], "summary": "- Well tested"}


@pytest.mark.asyncio
async def test_post_duo_code_review_findings_accepts_a_null_previous_findings(
    gitlab_client_mock, metadata
):
    """A first review has no previous findings, and the optional flow input arrives as None."""
    gitlab_client_mock.apost = AsyncMock(return_value=success_response())
    tool = PostDuoCodeReviewFindings(metadata=metadata)

    await tool.ainvoke(
        {
            "project_id": 123,
            "merge_request_iid": 45,
            "findings": [],
            "summary": "- Well tested",
            "previous_findings": None,
        }
    )

    _, review = posted_review(gitlab_client_mock)
    assert review == {"findings": [], "summary": "- Well tested"}


@pytest.mark.asyncio
async def test_post_duo_code_review_findings_re_review_with_outstanding_threads(
    gitlab_client_mock, metadata
):
    gitlab_client_mock.apost = AsyncMock(return_value=success_response())
    tool = PostDuoCodeReviewFindings(metadata=metadata)

    await tool._arun(
        project_id=123,
        merge_request_iid=45,
        findings=[],
        summary="- Nothing new",
        previous_findings=[
            previous("fixed"),
            previous("still_outstanding", file="b.rb"),
        ],
    )

    _, review = posted_review(gitlab_client_mock)
    assert review["findings"] == []
    assert review["previous_findings"].splitlines() == [
        "- **Fixed:** `app/models/user.rb`: Nil check on `user`.",
        "- **Still outstanding:** `b.rb`: Nil check on `user`.",
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("percent_shown", "findings"),
    [(52.4, []), (None, []), (52.4, [finding(confidence=2)])],
)
async def test_truncated_re_review_keeps_notice_with_outstanding_findings(
    gitlab_client_mock, metadata, percent_shown, findings
):
    gitlab_client_mock.apost = AsyncMock(return_value=success_response())
    tool = PostDuoCodeReviewFindings(metadata=metadata)
    state = {"truncated": True, "percent_shown": percent_shown}

    await tool._arun(
        project_id=123,
        merge_request_iid=45,
        findings=findings,
        min_confidence=5,
        summary="Nothing new.",
        previous_findings=[previous("still_outstanding", file="b.rb")],
        review_truncation=state,
    )

    _, review = posted_review(gitlab_client_mock)
    assert review["findings"] == []
    assert review["previous_findings"] == (
        "- **Still outstanding:** `b.rb`: Nil check on `user`.\n\n"
        f"{truncation_notice(state)}"
    )


@pytest.mark.asyncio
async def test_complete_re_review_with_outstanding_findings_has_no_notice(
    gitlab_client_mock, metadata
):
    gitlab_client_mock.apost = AsyncMock(return_value=success_response())
    tool = PostDuoCodeReviewFindings(metadata=metadata)

    await tool._arun(
        project_id=123,
        merge_request_iid=45,
        findings=[],
        summary="Nothing new.",
        previous_findings=[previous("still_outstanding", file="b.rb")],
        review_truncation={"truncated": False, "percent_shown": None},
    )

    _, review = posted_review(gitlab_client_mock)
    assert review["summary"] == "Nothing new."
    assert review["previous_findings"] == (
        "- **Still outstanding:** `b.rb`: Nil check on `user`."
    )


@pytest.mark.asyncio
async def test_truncated_re_review_with_new_comments_shows_the_notice_once(
    gitlab_client_mock, metadata
):
    gitlab_client_mock.apost = AsyncMock(return_value=success_response())
    tool = PostDuoCodeReviewFindings(metadata=metadata)
    state = {"truncated": True, "percent_shown": 52.4}
    notice = truncation_notice(state)

    await tool._arun(
        project_id=123,
        merge_request_iid=45,
        findings=[finding()],
        min_confidence=5,
        summary="One new issue.",
        previous_findings=[previous("still_outstanding", file="b.rb")],
        review_truncation=state,
    )

    _, review = posted_review(gitlab_client_mock)
    assert "previous_findings" not in review
    assert review["summary"] == (
        f"{notice}\n\nOne new issue.\n\n**Previous findings**\n"
        "- **Still outstanding:** `b.rb`: Nil check on `user`."
    )
    assert review["summary"].count(notice) == 1


@pytest.mark.asyncio
async def test_post_duo_code_review_findings_re_review_keeps_open_points_on_resolved_threads(
    gitlab_client_mock, metadata
):
    """Resolving a thread is not a fix, so its open point is still published and the review is not clean."""
    gitlab_client_mock.apost = AsyncMock(return_value=success_response())
    tool = PostDuoCodeReviewFindings(metadata=metadata)

    await tool._arun(
        project_id=123,
        merge_request_iid=45,
        findings=[],
        summary="- Nothing new",
        previous_findings=[
            {**previous("fixed"), "discussion_id": "d1"},
            {**previous("still_outstanding", file="b.rb"), "discussion_id": "d2"},
        ],
        existing_discussions=json.dumps(
            [
                {"discussion_id": "d1", "resolved": True},
                {"discussion_id": "d2", "resolved": True},
            ]
        ),
    )

    _, review = posted_review(gitlab_client_mock)
    assert review["findings"] == []
    assert review["previous_findings"].splitlines() == [
        "- **Still outstanding:** `b.rb`: Nil check on `user`.",
        "",
        "1 resolved thread is not listed.",
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("findings", [[], [FINDING]], ids=["clean", "with_findings"])
async def test_post_duo_code_review_findings_opens_a_truncated_summary_with_a_notice(
    gitlab_client_mock, metadata, findings
):
    gitlab_client_mock.apost = AsyncMock(return_value=success_response())
    tool = PostDuoCodeReviewFindings(metadata=metadata)

    await tool.ainvoke(
        {
            "project_id": 123,
            "merge_request_iid": 45,
            "findings": findings,
            "summary": "- Well tested",
            "review_truncation": {"truncated": True, "percent_shown": 20.5},
        }
    )

    _, review = posted_review(gitlab_client_mock)
    notice = truncation_notice({"truncated": True, "percent_shown": 20.5})
    assert review["summary"].startswith(f"{notice}\n\n- Well tested")
    assert "Ask another reviewer to review this merge request." in review["summary"]
    assert "%" not in review["summary"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "review_truncation",
    [None, {"truncated": False, "percent_shown": None}, '{"truncated": true}'],
    ids=["unknown", "complete", "not_a_dict"],
)
async def test_post_duo_code_review_findings_leaves_a_complete_summary_alone(
    gitlab_client_mock, metadata, review_truncation
):
    gitlab_client_mock.apost = AsyncMock(return_value=success_response())
    tool = PostDuoCodeReviewFindings(metadata=metadata)

    await tool.ainvoke(
        {
            "project_id": 123,
            "merge_request_iid": 45,
            "findings": [],
            "summary": "- Well tested",
            "review_truncation": review_truncation,
        }
    )

    _, review = posted_review(gitlab_client_mock)
    assert review["summary"] == "- Well tested"


@pytest.mark.parametrize(
    ("review_truncation", "subject", "expected"),
    [
        (None, "merge request", None),
        ({"truncated": False, "percent_shown": None}, "merge request", None),
        (
            {"truncated": True, "percent_shown": 20.5},
            "merge request",
            "**This merge request is too large for a full review. Ask another "
            "reviewer to review this merge request.**",
        ),
        (
            {"truncated": True, "percent_shown": None},
            "merge request",
            "**This merge request is too large for a full review. Ask another "
            "reviewer to review this merge request.**",
        ),
        (
            {"truncated": True, "percent_shown": 40},
            "change",
            "**This change is too large for a full review. Ask another reviewer to "
            "review this change.**",
        ),
    ],
    ids=[
        "unknown",
        "complete",
        "truncated",
        "share_unknown",
        "other_subject",
    ],
)
def test_truncation_notice(review_truncation, subject, expected):
    assert truncation_notice(review_truncation, subject) == expected


def test_truncation_notice_is_about_a_merge_request_unless_told_otherwise():
    assert truncation_notice({"truncated": True, "percent_shown": 40}) == (
        truncation_notice({"truncated": True, "percent_shown": 40}, "merge request")
    )


@pytest.mark.asyncio
async def test_post_duo_code_review_findings_failure_raises(
    gitlab_client_mock, metadata
):
    gitlab_client_mock.apost = AsyncMock(
        return_value=GitLabHttpResponse(
            status_code=422, body=json.dumps({"message": "Validation failed"})
        )
    )
    tool = PostDuoCodeReviewFindings(metadata=metadata)

    with pytest.raises(ToolException, match="Failed to post review"):
        await tool._arun(
            project_id=123, merge_request_iid=45, findings=[FINDING], summary="s"
        )


@pytest.mark.asyncio
async def test_post_duo_code_review_findings_non_json_response_raises(
    gitlab_client_mock, metadata
):
    gitlab_client_mock.apost = AsyncMock(
        return_value=GitLabHttpResponse(
            status_code=502, body="<html>Bad Gateway</html>"
        )
    )
    tool = PostDuoCodeReviewFindings(metadata=metadata)

    with pytest.raises(ToolException, match="unreadable response"):
        await tool._arun(
            project_id=123, merge_request_iid=45, findings=[FINDING], summary="s"
        )


class TestDisplayMessage:
    def test_format_display_message(self, metadata):
        tool = PostDuoCodeReviewFindings(metadata=metadata)
        args = PostDuoCodeReviewFindingsInput(project_id=123, merge_request_iid=45)

        message = tool.format_display_message(args)

        assert "!45" in message
        assert "123" in message

    @pytest.mark.asyncio
    async def test_checkout_reports_what_the_review_holds(self, metadata):
        tool = PostDuoCodeReviewFindings(metadata=metadata)
        call = {
            "project_id": 1,
            "surface": "checkout",
            "findings": [finding(new_line=1), finding(new_line=2, confidence=1)],
            "min_confidence": 7,
        }
        result = await tool.ainvoke(call)

        message = tool.format_display_message(
            PostDuoCodeReviewFindingsInput(**call), result
        )

        assert message == (
            "Review finished: 1 finding (1 critical), 1 suppressed below confidence 7"
        )

    def test_checkout_before_the_step_runs(self, metadata):
        tool = PostDuoCodeReviewFindings(metadata=metadata)
        args = PostDuoCodeReviewFindingsInput(project_id=1, surface="checkout")

        assert tool.format_display_message(args) == "Finalize the review findings"


class TestCheckoutSurface:
    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "session",
        [
            {},
            {"project_id": None},
            {
                "previous_findings": [
                    {**previous("still_outstanding"), "discussion_id": "abc"}
                ],
                "existing_discussions": [{"discussion_id": "abc", "resolved": False}],
            },
        ],
        ids=["first_review", "no_linked_project", "earlier_review_is_ignored"],
    )
    async def test_returns_the_finalized_review_without_posting(
        self, gitlab_client_mock, metadata, session
    ):
        tool = PostDuoCodeReviewFindings(metadata=metadata)

        result = await tool.ainvoke(
            {
                "project_id": 123,
                "merge_request_iid": None,
                "surface": "checkout",
                "findings": [
                    finding(new_line=1, severity="minor"),
                    finding(new_line=2, confidence=2),
                    finding(new_line=3),
                ],
                "summary": "I focused on the auth changes.",
                "previous_findings": None,
                "existing_discussions": None,
                "min_confidence": "5",
                **session,
            }
        )

        assert gitlab_client_mock.mock_calls == []
        assert set(result) == {
            "findings",
            "summary",
            "counts",
            "published",
            "suppressed_below_threshold",
            "min_confidence",
        }
        assert [f["new_line"] for f in result["findings"]] == [3, 1]
        assert result["summary"] == "I focused on the auth changes."
        assert result["counts"] == {"critical": 1, "major": 0, "minor": 1}
        assert result["published"] == 2
        assert result["suppressed_below_threshold"] == 1
        assert result["min_confidence"] == 5

    @pytest.mark.asyncio
    async def test_a_truncated_review_opens_with_a_notice_about_the_change(
        self, metadata
    ):
        tool = PostDuoCodeReviewFindings(metadata=metadata)
        review_truncation = {"truncated": True, "percent_shown": 20.5}

        result = await tool.ainvoke(
            {
                "project_id": 123,
                "surface": "checkout",
                "summary": "- Well tested",
                "review_truncation": review_truncation,
            }
        )

        notice = truncation_notice(review_truncation, "change")
        assert result["summary"] == f"{notice}\n\n- Well tested"
        assert "Ask another reviewer to review this change." in result["summary"]
        assert "%" not in result["summary"]
        assert "merge request" not in result["summary"]

    @pytest.mark.asyncio
    async def test_result_stays_a_mapping_past_the_default_tool_budget(self, metadata):
        tool = PostDuoCodeReviewFindings(metadata=metadata)
        default_budget = TruncationConfig().max_bytes
        findings = [
            finding(new_line=i, message="x" * 1000)
            for i in range(default_budget // 800)
        ]
        assert len(json.dumps(findings)) > default_budget

        result = await tool.ainvoke(
            {"project_id": 123, "surface": "checkout", "findings": findings}
        )

        assert isinstance(result, dict)
        assert result["published"] == len(findings)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("surface", [None, "merge_request"])
    @pytest.mark.parametrize("missing", ["merge_request_iid", "project_id"])
    async def test_other_surfaces_refuse_to_post_without_a_merge_request(
        self, gitlab_client_mock, metadata, surface, missing
    ):
        gitlab_client_mock.apost = AsyncMock(return_value=success_response())
        tool = PostDuoCodeReviewFindings(metadata=metadata)

        with pytest.raises(ToolException, match=f"{missing} is required"):
            await tool.ainvoke(
                {
                    "project_id": 123,
                    "merge_request_iid": 45,
                    "surface": surface,
                    "findings": [FINDING],
                    missing: None,
                }
            )

        gitlab_client_mock.apost.assert_not_called()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("surface", [None, "merge_request"])
    async def test_other_surfaces_post_to_the_merge_request(
        self, gitlab_client_mock, metadata, surface
    ):
        gitlab_client_mock.apost = AsyncMock(return_value=success_response())
        tool = PostDuoCodeReviewFindings(metadata=metadata)

        response = await tool.ainvoke(
            {
                "project_id": 123,
                "merge_request_iid": 45,
                "surface": surface,
                "findings": [FINDING],
            }
        )

        assert json.loads(response)["message"] == "Review posted to MR !45"
        body, _ = posted_review(gitlab_client_mock)
        assert body["merge_request_iid"] == 45

    def test_surface_is_hidden_from_the_model_but_open_to_the_flow(self, metadata):
        tool = PostDuoCodeReviewFindings(metadata=metadata)

        model_facing = convert_to_openai_tool(tool)["function"]["parameters"]
        assert "surface" not in model_facing["properties"]
        assert "merge_request_iid" not in model_facing.get("required", [])
        assert (
            select_validated_tool(
                tool,
                tool.name,
                {
                    "project_id",
                    "merge_request_iid",
                    "surface",
                    "findings",
                    "summary",
                    "previous_findings",
                    "existing_discussions",
                    "min_confidence",
                    "review_truncation",
                },
            )
            is tool
        )


_PARTIAL = {
    "partial": True,
    "total_files": 40,
    "unread_count": 3,
    "unread_files": ["app/a.rb", "lib/odd`name.rb"],
    "stop_reason": "objection_limit",
}


@pytest.mark.asyncio
async def test_post_duo_code_review_findings_opens_a_partial_review_with_the_unread_files(
    gitlab_client_mock, metadata
):
    gitlab_client_mock.apost = AsyncMock(return_value=success_response())
    tool = PostDuoCodeReviewFindings(metadata=metadata)

    await tool.ainvoke(
        {
            "project_id": 123,
            "merge_request_iid": 45,
            "findings": [FINDING],
            "summary": "- Well tested",
            "review_coverage": _PARTIAL,
        }
    )

    _, review = posted_review(gitlab_client_mock)
    assert review["summary"] == (
        "**This review did not cover 3 of the 40 changed files. Ask another reviewer to review them:**\n\n"
        "- `app/a.rb`\n"
        "- `` lib/odd`name.rb ``\n"
        "- and 1 more\n\n"
        "- Well tested"
    )


@pytest.mark.parametrize(
    "review_coverage",
    [None, {"partial": False, "total_files": 4, "unread_files": []}, "partial"],
    ids=["unknown", "complete", "not_a_dict"],
)
def test_coverage_notice_is_absent_unless_files_were_left_unread(review_coverage):
    assert coverage_notice(review_coverage) is None
