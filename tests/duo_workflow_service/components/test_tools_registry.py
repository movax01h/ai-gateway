# pylint: disable=too-many-lines
import json
import logging
import sys
from typing import ClassVar, Optional, Type
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from langchain.tools import BaseTool
from pydantic import BaseModel
from structlog.testing import capture_logs

from ai.features.review.code_review.components import (
    BuildReviewMergeRequestContext,
)
from ai.features.review.recommend_reviewers.components import (
    AddMergeRequestReviewers,
    PostSuggestedReviewers,
)
from ai.features.security.sast_fp_detection.components.post_sast_fp_analysis_to_gitlab import (
    PostSastFpAnalysisToGitlab,
)
from contract import contract_pb2
from duo_workflow_service import tools
from duo_workflow_service.components import tools_registry
from duo_workflow_service.components.tools_registry import (
    _AGENT_PRIVILEGES,
    _CAPABILITY_DEPENDENT_TOOLS,
    _DEFAULT_TOOLS,
    _PREAPPROVED_CAPABILITY_TOOLS,
    _READ_ONLY_GITLAB_TOOLS,
    NO_OP_TOOLS,
    Promotion,
    ToolSelector,
    Toolset,
    ToolsRegistry,
    _effective_privileges,
    _merge_feature_tools,
    _reject_unchecked_allowed_flows,
    ceiling_exempt_tool_names,
    discover_feature_tools,
    pre_approved_tool_names,
)
from duo_workflow_service.entities.attachments import SessionFiles
from duo_workflow_service.entities.state import ApprovalSource
from duo_workflow_service.executor.outbox import Outbox
from duo_workflow_service.gitlab.http_client import GitlabHttpClient, GitLabHttpResponse
from duo_workflow_service.tools.branch import CreateBranch
from duo_workflow_service.tools.command import RunCommand, ShellCommand
from duo_workflow_service.tools.duo_base_tool import DuoBaseTool
from duo_workflow_service.tools.findings.get_security_finding_details import (
    GetSecurityFindingDetails,
)
from duo_workflow_service.tools.findings.list_security_findings import (
    ListSecurityFindings,
)
from duo_workflow_service.tools.gitlab_api_generic import GitLabApiGet, GitLabGraphQL
from duo_workflow_service.tools.mcp_tools import (
    McpTool,
    McpToolConfig,
    convert_mcp_tools_to_configs,
)
from duo_workflow_service.tools.mr_discussions import (
    ListMrDiscussions,
    ReplyToDiscussion,
    SetDiscussionResolved,
)
from duo_workflow_service.tools.mr_review import SubmitMrReview
from duo_workflow_service.tools.notify_me_when import NotifyMeWhen
from duo_workflow_service.tools.toolset import OnApprovalNeeded
from duo_workflow_service.tools.vulnerabilities.get_vulnerability_details import (
    GetVulnerabilityDetails,
)
from duo_workflow_service.tools.wiki import GetWikiPage
from lib.feature_roots import default_features_dir
from lib.language_server import LanguageServerVersion


@pytest.fixture(name="gl_http_client")
def gl_http_client_fixture():
    return AsyncMock(spec=GitlabHttpClient)


@pytest.fixture(name="mcp_tools")
def mcp_tools_fixture():
    mcp_tool_mock = MagicMock()
    mcp_tool_mock.name = "extra_tool"
    mcp_tool_mock.description = "extra tool description"
    mcp_tool_mock.inputSchema = "{}"
    mcp_tool_mock.client_injected = False

    return convert_mcp_tools_to_configs(mcp_tools=[mcp_tool_mock])


_outbox = MagicMock(spec=Outbox)


@pytest.mark.parametrize(
    "config,expected_tools_set",
    [
        (
            [],
            {
                "create_plan",
                "add_new_task",
                "remove_task",
                "update_task_description",
                "get_plan",
                "set_task_status",
                "todo_write",
                "handover_tool",
                "request_user_clarification_tool",
                "clarification_question",
                "render_ui",
            },
        ),
        (
            ["run_commands"],
            {
                "create_plan",
                "add_new_task",
                "remove_task",
                "update_task_description",
                "get_plan",
                "set_task_status",
                "todo_write",
                "run_command",
                "handover_tool",
                "request_user_clarification_tool",
                "clarification_question",
                "render_ui",
            },
        ),
        (
            ["read_only_gitlab"],
            {
                "ci_linter",
                "create_plan",
                "add_new_task",
                "remove_task",
                "update_task_description",
                "get_plan",
                "set_task_status",
                "todo_write",
                "list_issues",
                "get_issue",
                "get_job_logs",
                "get_merge_request",
                "list_merge_request_diffs",
                "list_all_merge_request_notes",
                "list_mr_discussions",
                "get_pipeline_failing_jobs",
                "get_downstream_pipelines",
                "get_failing_bridge_jobs",
                "get_project",
                "gitlab_group_project_search",
                "gitlab_issue_search",
                "gitlab_documentation_search",
                "gitlab_merge_request_search",
                "gitlab_milestone_search",
                "gitlab__user_search",
                "gitlab_blob_search",
                "gitlab_commit_search",
                "gitlab_wiki_blob_search",
                "gitlab_note_search",
                "handover_tool",
                "request_user_clarification_tool",
                "clarification_question",
                "render_ui",
                "get_epic",
                "list_epics",
                "list_issue_notes",
                "get_issue_note",
                "get_repository_file",
                "list_repository_tree",
                "get_repository_files",
                "list_epic_notes",
                "get_session_context",
                "view_attachment",
                "list_vulnerabilities",
                "get_security_scan_coverage",
                "list_security_scan_profiles",
                "get_commit",
                "list_commits",
                "get_commit_diff",
                "get_commit_comments",
                "list_instance_audit_events",
                "list_group_audit_events",
                "list_project_audit_events",
                "get_current_user",
                "get_vulnerability_details",
                "get_work_item",
                "list_work_items",
                "get_work_item_notes",
                "get_work_item_statuses",
                "extract_lines_from_text",
                "get_glql_schema",
                "fetch_glql_schema",
                "run_glql_query",
                "build_review_merge_request_context",
                "get_security_finding_details",
                "list_security_findings",
                "get_wiki_page",
                "gitlab_api_get",
                "gitlab_graphql",
            },
        ),
        (
            ["read_write_gitlab"],
            {
                "ci_linter",
                "create_plan",
                "add_new_task",
                "remove_task",
                "update_task_description",
                "create_branch",
                "update_vulnerability_severity",
                "get_plan",
                "set_task_status",
                "todo_write",
                "create_issue",
                "list_issues",
                "get_issue",
                "update_issue",
                "get_job_logs",
                "get_merge_request",
                "list_merge_request_diffs",
                "create_merge_request_note",
                "create_merge_request_diff_note",
                "list_all_merge_request_notes",
                "update_merge_request",
                "add_merge_request_reviewers",
                "post_suggested_reviewers",
                "get_pipeline_failing_jobs",
                "get_downstream_pipelines",
                "get_failing_bridge_jobs",
                "get_project",
                "gitlab_group_project_search",
                "gitlab_issue_search",
                "gitlab_documentation_search",
                "gitlab_merge_request_search",
                "gitlab_milestone_search",
                "gitlab__user_search",
                "gitlab_blob_search",
                "gitlab_commit_search",
                "gitlab_wiki_blob_search",
                "gitlab_note_search",
                "handover_tool",
                "request_user_clarification_tool",
                "clarification_question",
                "render_ui",
                "get_epic",
                "list_epics",
                "create_epic",
                "update_epic",
                "create_issue_note",
                "create_merge_request",
                "list_issue_notes",
                "get_issue_note",
                "get_repository_file",
                "list_repository_tree",
                "get_repository_files",
                "list_epic_notes",
                "get_session_context",
                "view_attachment",
                "list_vulnerabilities",
                "get_security_scan_coverage",
                "list_security_scan_profiles",
                "get_commit",
                "list_commits",
                "get_commit_diff",
                "get_commit_comments",
                "list_instance_audit_events",
                "list_group_audit_events",
                "list_project_audit_events",
                "create_commit",
                "dismiss_vulnerability",
                "attach_security_scan_profile",
                "confirm_vulnerability",
                "get_current_user",
                "create_work_item",
                "create_work_item_note",
                "link_vulnerability_to_issue",
                "link_vulnerability_to_merge_request",
                "get_vulnerability_details",
                "update_work_item",
                "revert_to_detected_vulnerability",
                "create_vulnerability_issue",
                "get_work_item",
                "list_work_items",
                "get_work_item_notes",
                "get_work_item_statuses",
                "extract_lines_from_text",
                "get_glql_schema",
                "fetch_glql_schema",
                "run_glql_query",
                "post_sast_fp_analysis_to_gitlab",
                "build_review_merge_request_context",
                "get_security_finding_details",
                "list_security_findings",
                "get_wiki_page",
                "gitlab_api_get",
                "gitlab_graphql",
                "submit_mr_review",
                "list_mr_discussions",
                "reply_to_discussion",
                "set_discussion_resolved",
            },
        ),
        (
            ["use_git"],
            {
                "create_plan",
                "add_new_task",
                "remove_task",
                "update_task_description",
                "get_plan",
                "set_task_status",
                "todo_write",
                "run_git_command",
                "handover_tool",
                "request_user_clarification_tool",
                "clarification_question",
                "render_ui",
            },
        ),
        (
            ["read_only_files"],
            {
                "create_plan",
                "add_new_task",
                "remove_task",
                "update_task_description",
                "get_plan",
                "set_task_status",
                "todo_write",
                "read_file",
                "read_files",
                "list_dir",
                "find_files",
                "grep",
                "extract_lines_from_text",
                "handover_tool",
                "request_user_clarification_tool",
                "clarification_question",
                "render_ui",
            },
        ),
        (
            ["read_write_files"],
            {
                "create_plan",
                "add_new_task",
                "remove_task",
                "update_task_description",
                "get_plan",
                "set_task_status",
                "todo_write",
                "read_file",
                "bl_prioritize_and_cap",
                "read_files",
                "create_file_with_contents",
                "edit_file",
                "list_dir",
                "find_files",
                "grep",
                "bl_collect_and_flatten",
                "mkdir",
                "extract_lines_from_text",
                "handover_tool",
                "request_user_clarification_tool",
                "clarification_question",
                "bl_dedup_findings",
                "bl_write_sast_report",
                "render_ui",
                "run_tests",
                "bl_discover_and_cluster",
            },
        ),
    ],
    ids=[
        "no_privileges",
        "run_command_privileges",
        "read_only_gitlab_privileges",
        "read_write_gitlab_privileges",
        "use_git_privileges",
        "read_only_files_privileges",
        "read_write_files_privileges",
    ],
)
def test_registry_initialization(tool_metadata, config, expected_tools_set):
    registry = ToolsRegistry(
        enabled_tools=config,
        preapproved_tools=[],
        tool_metadata=tool_metadata,
        mcp_tools=None,
        registry_flow_id="bl_security",
    )

    assert set(registry._enabled_tools.keys()) == expected_tools_set


@pytest.mark.parametrize(
    ("enabled", "expected"),
    [
        (["read_only_files"], {"read_only_files"}),
        (["read_write_gitlab"], {"read_write_gitlab", "read_only_gitlab"}),
        (
            ["read_write_files", "read_write_gitlab"],
            {
                "read_write_files",
                "read_only_files",
                "read_write_gitlab",
                "read_only_gitlab",
            },
        ),
    ],
)
def test_effective_privileges_fill_in_read_from_write(enabled, expected):
    assert _effective_privileges(enabled) == frozenset(expected)


def test_registry_hands_effective_privileges_to_tools(tool_metadata):
    # A tool that gates a step on a privilege reads it from its metadata, so the
    # superset rule lives in the registry only.
    registry = ToolsRegistry(
        enabled_tools=["read_write_gitlab", "read_only_files"],
        preapproved_tools=[],
        tool_metadata=tool_metadata,
        mcp_tools=None,
    )

    granted = registry._enabled_tools["read_file"].metadata["granted_privileges"]
    assert {"read_write_gitlab", "read_only_gitlab", "read_only_files"} <= granted
    assert "granted_privileges" not in tool_metadata


def test_registry_initialization_leaves_module_tool_lists_unchanged(
    tool_metadata, mcp_tools
):
    """ListTools caches its response per process, so per-workflow tools must not leak into these lists."""
    agent_privileges = {
        privilege: list(tool_classes)
        for privilege, tool_classes in tools_registry._AGENT_PRIVILEGES.items()
    }
    default_tools = list(tools_registry._DEFAULT_TOOLS)
    read_only_gitlab_tools = list(tools_registry._READ_ONLY_GITLAB_TOOLS)

    ToolsRegistry(
        enabled_tools=list(tools_registry._AGENT_PRIVILEGES),
        preapproved_tools=list(tools_registry._AGENT_PRIVILEGES),
        tool_metadata=tool_metadata,
        mcp_tools=mcp_tools,
    )

    assert tools_registry._AGENT_PRIVILEGES == agent_privileges
    assert tools_registry._DEFAULT_TOOLS == default_tools
    assert tools_registry._READ_ONLY_GITLAB_TOOLS == read_only_gitlab_tools


def test_registry_initialization_initialises_tools_with_correct_attributes(
    tool_metadata,
):
    # The registry hands tools the effective privileges on top of the metadata it
    # was given; run_mcp_tools is always added, read_only_files comes from
    # read_write_files.
    expected_metadata = {
        **tool_metadata,
        "granted_privileges": _effective_privileges(
            [
                "run_commands",
                "use_git",
                "read_write_gitlab",
                "read_only_gitlab",
                "read_write_files",
                "run_mcp_tools",
            ]
        ),
    }
    registry = ToolsRegistry(
        enabled_tools=[
            "run_commands",
            "use_git",
            "read_write_gitlab",
            "read_only_gitlab",
            "read_write_files",
        ],
        preapproved_tools=[],
        tool_metadata=tool_metadata,
        mcp_tools=None,
        registry_flow_id="bl_security",
    )
    expected_tools = {
        "ci_linter": tools.CiLinter(metadata=expected_metadata),
        "create_plan": tools.CreatePlan(),
        "add_new_task": tools.AddNewTask(),
        "remove_task": tools.RemoveTask(),
        "update_task_description": tools.UpdateTaskDescription(),
        "update_vulnerability_severity": tools.UpdateVulnerabilitySeverity(
            metadata=expected_metadata
        ),
        "get_plan": tools.GetPlan(),
        "set_task_status": tools.SetTaskStatus(),
        "todo_write": tools.TodoWrite(),
        "run_command": tools.RunCommand(metadata=expected_metadata),
        "create_issue": tools.CreateIssue(metadata=expected_metadata),
        "list_issues": tools.ListIssues(metadata=expected_metadata),
        "get_issue": tools.GetIssue(metadata=expected_metadata),
        "update_issue": tools.UpdateIssue(metadata=expected_metadata),
        "get_job_logs": tools.GetLogsFromJob(metadata=expected_metadata),
        "get_merge_request": tools.GetMergeRequest(metadata=expected_metadata),
        "gitlab_merge_request_search": tools.ListMergeRequest(
            metadata=expected_metadata
        ),
        "list_merge_request_diffs": tools.ListMergeRequestDiffs(
            metadata=expected_metadata
        ),
        "create_merge_request_note": tools.CreateMergeRequestNote(
            metadata=expected_metadata
        ),
        "create_merge_request_diff_note": tools.CreateMergeRequestDiffNote(
            metadata=expected_metadata
        ),
        "list_all_merge_request_notes": tools.ListAllMergeRequestNotes(
            metadata=expected_metadata
        ),
        "update_merge_request": tools.UpdateMergeRequest(metadata=expected_metadata),
        "add_merge_request_reviewers": AddMergeRequestReviewers(
            metadata=expected_metadata
        ),
        "post_suggested_reviewers": PostSuggestedReviewers(metadata=expected_metadata),
        "get_pipeline_failing_jobs": tools.GetPipelineFailingJobs(
            metadata=expected_metadata
        ),
        "get_downstream_pipelines": tools.GetDownstreamPipelines(
            metadata=expected_metadata
        ),
        "get_failing_bridge_jobs": tools.GetFailingBridgeJobs(
            metadata=expected_metadata
        ),
        "get_project": tools.GetProject(metadata=expected_metadata),
        "gitlab_group_project_search": tools.GroupProjectSearch(
            metadata=expected_metadata
        ),
        "gitlab_issue_search": tools.IssueSearch(metadata=expected_metadata),
        "gitlab_documentation_search": tools.DocumentationSearch(
            metadata=expected_metadata
        ),
        "gitlab_milestone_search": tools.MilestoneSearch(metadata=expected_metadata),
        "gitlab__user_search": tools.UserSearch(metadata=expected_metadata),
        "gitlab_blob_search": tools.BlobSearch(metadata=expected_metadata),
        "gitlab_commit_search": tools.CommitSearch(metadata=expected_metadata),
        "gitlab_wiki_blob_search": tools.WikiBlobSearch(metadata=expected_metadata),
        "gitlab_note_search": tools.NoteSearch(metadata=expected_metadata),
        "read_file": tools.ReadFile(metadata=expected_metadata),
        "bl_prioritize_and_cap": tools.BlPrioritizeAndCap(metadata=expected_metadata),
        "read_files": tools.ReadFiles(metadata=expected_metadata),
        "list_dir": tools.ListDir(metadata=expected_metadata),
        "create_file_with_contents": tools.WriteFile(metadata=expected_metadata),
        "edit_file": tools.EditFile(metadata=expected_metadata),
        "find_files": tools.FindFiles(metadata=expected_metadata),
        "bl_dedup_findings": tools.BlDedupFindings(metadata=expected_metadata),
        "bl_write_sast_report": tools.BlWriteSastReport(metadata=expected_metadata),
        "grep": tools.Grep(metadata=expected_metadata),
        "mkdir": tools.Mkdir(metadata=expected_metadata),
        "bl_discover_and_cluster": tools.BlDiscoverAndCluster(
            metadata=expected_metadata
        ),
        "run_git_command": tools.git.Command(metadata=expected_metadata),
        "handover_tool": tools.HandoverTool,
        "request_user_clarification_tool": tools.RequestUserClarificationTool,
        "clarification_question": tools.ClarificationQuestionTool(),
        "render_ui": tools.RenderUiTool(),
        "get_epic": tools.GetEpic(metadata=expected_metadata),
        "list_epics": tools.ListEpics(metadata=expected_metadata),
        "create_epic": tools.CreateEpic(metadata=expected_metadata),
        "update_epic": tools.UpdateEpic(metadata=expected_metadata),
        "list_issue_notes": tools.ListIssueNotes(metadata=expected_metadata),
        "get_issue_note": tools.GetIssueNote(metadata=expected_metadata),
        "create_issue_note": tools.CreateIssueNote(metadata=expected_metadata),
        "create_merge_request": tools.CreateMergeRequest(metadata=expected_metadata),
        "get_repository_file": tools.GetRepositoryFile(metadata=expected_metadata),
        "list_repository_tree": tools.ListRepositoryTree(metadata=expected_metadata),
        "get_repository_files": tools.GetRepositoryFiles(metadata=expected_metadata),
        "list_epic_notes": tools.ListEpicNotes(metadata=expected_metadata),
        "get_session_context": tools.GetSessionContext(metadata=expected_metadata),
        "view_attachment": tools.ViewAttachment(metadata=expected_metadata),
        "list_vulnerabilities": tools.ListVulnerabilities(metadata=expected_metadata),
        "get_security_scan_coverage": tools.GetSecurityScanCoverage(
            metadata=expected_metadata
        ),
        "list_security_scan_profiles": tools.ListSecurityScanProfiles(
            metadata=expected_metadata
        ),
        "get_commit": tools.GetCommit(metadata=expected_metadata),
        "list_commits": tools.ListCommits(metadata=expected_metadata),
        "get_commit_diff": tools.GetCommitDiff(metadata=expected_metadata),
        "get_commit_comments": tools.GetCommitComments(metadata=expected_metadata),
        "create_commit": tools.CreateCommit(metadata=expected_metadata),
        "dismiss_vulnerability": tools.DismissVulnerability(metadata=expected_metadata),
        "attach_security_scan_profile": tools.AttachSecurityScanProfile(
            metadata=expected_metadata
        ),
        "confirm_vulnerability": tools.ConfirmVulnerability(metadata=expected_metadata),
        "list_instance_audit_events": tools.ListInstanceAuditEvents(
            metadata=expected_metadata
        ),
        "list_group_audit_events": tools.ListGroupAuditEvents(
            metadata=expected_metadata
        ),
        "list_project_audit_events": tools.ListProjectAuditEvents(
            metadata=expected_metadata
        ),
        "get_current_user": tools.GetCurrentUser(metadata=expected_metadata),
        "create_work_item": tools.CreateWorkItem(metadata=expected_metadata),
        "create_work_item_note": tools.CreateWorkItemNote(metadata=expected_metadata),
        "link_vulnerability_to_issue": tools.LinkVulnerabilityToIssue(
            metadata=expected_metadata
        ),
        "link_vulnerability_to_merge_request": tools.LinkVulnerabilityToMergeRequest(
            metadata=expected_metadata
        ),
        "get_vulnerability_details": GetVulnerabilityDetails(
            metadata=expected_metadata
        ),
        "update_work_item": tools.UpdateWorkItem(metadata=expected_metadata),
        "revert_to_detected_vulnerability": tools.RevertToDetectedVulnerability(
            metadata=expected_metadata
        ),
        "create_vulnerability_issue": tools.CreateVulnerabilityIssue(
            metadata=expected_metadata
        ),
        "get_work_item": tools.GetWorkItem(metadata=expected_metadata),
        "list_work_items": tools.ListWorkItems(metadata=expected_metadata),
        "get_work_item_notes": tools.GetWorkItemNotes(metadata=expected_metadata),
        "get_work_item_statuses": tools.GetWorkItemStatuses(metadata=expected_metadata),
        "extract_lines_from_text": tools.ExtractLinesFromText(
            metadata=expected_metadata
        ),
        "get_glql_schema": tools.GetGlqlSchema(metadata=expected_metadata),
        "fetch_glql_schema": tools.FetchGlqlSchema(metadata=expected_metadata),
        "run_glql_query": tools.RunGLQLQuery(metadata=expected_metadata),
        "post_sast_fp_analysis_to_gitlab": PostSastFpAnalysisToGitlab(
            metadata=expected_metadata
        ),
        "run_tests": tools.RunTests(metadata=expected_metadata),
        "bl_collect_and_flatten": tools.BlCollectAndFlatten(metadata=expected_metadata),
        "build_review_merge_request_context": BuildReviewMergeRequestContext(
            metadata=expected_metadata
        ),
        "get_security_finding_details": GetSecurityFindingDetails(
            metadata=expected_metadata
        ),
        "list_security_findings": ListSecurityFindings(metadata=expected_metadata),
        "get_wiki_page": GetWikiPage(metadata=expected_metadata),
        "create_branch": CreateBranch(metadata=expected_metadata),
        "gitlab_api_get": GitLabApiGet(metadata=expected_metadata),
        "gitlab_graphql": GitLabGraphQL(metadata=expected_metadata),
        "submit_mr_review": SubmitMrReview(metadata=expected_metadata),
        "list_mr_discussions": ListMrDiscussions(metadata=expected_metadata),
        "reply_to_discussion": ReplyToDiscussion(metadata=expected_metadata),
        "set_discussion_resolved": SetDiscussionResolved(metadata=expected_metadata),
    }

    assert registry._enabled_tools == expected_tools


@pytest.mark.asyncio
@pytest.mark.parametrize("session", [None, "sentinel-session"])
async def test_configure_passes_boto_session_to_tool_metadata(
    gl_http_client, mcp_tools, project_mock, session
):
    """AgentCoreWebSearch signs gateway requests with this session, so configure must forward it.

    It is None whenever web search is disabled, which the tool surfaces as a configuration error rather than attempting
    an unsigned request.
    """
    with patch(
        "duo_workflow_service.components.tools_registry.web_search_boto_session",
        return_value=session,
    ):
        registry = await ToolsRegistry.configure(
            workflow_config={
                "workflow_id": "test_workflow",
                "agent_privileges_names": ["use_git"],
                "gitlab_host": "gitlab.example.com",
            },
            gl_http_client=gl_http_client,
            outbox=_outbox,
            project=project_mock,
            mcp_tools=mcp_tools,
        )

    # Assert on a privilege-granted tool rather than the registry: metadata reaching the tools is
    # the behaviour that matters, and the default tools are built without any.
    assert (
        registry._enabled_tools["run_git_command"].metadata["boto_session"] == session
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("workflow_config_root", "expected_root"),
    [({"gitlab_relative_url_root": "/git"}, "/git"), ({}, "")],
    ids=["root_set", "root_missing"],
)
async def test_configure_passes_relative_url_root_to_tool_metadata(
    gl_http_client, mcp_tools, project_mock, workflow_config_root, expected_root
):
    registry = await ToolsRegistry.configure(
        workflow_config={
            "workflow_id": "test_workflow",
            "agent_privileges_names": ["use_git"],
            "gitlab_host": "gitlab.example.com",
            **workflow_config_root,
        },
        gl_http_client=gl_http_client,
        outbox=_outbox,
        project=project_mock,
        mcp_tools=mcp_tools,
    )

    assert (
        registry._enabled_tools["run_git_command"].gitlab_relative_url_root
        == expected_root
    )


@pytest.mark.asyncio
async def test_registry_configuration(gl_http_client, mcp_tools, project_mock):
    workflow_config = {
        "workflow_id": "test_workflow",
        "agent_privileges_names": ["run_commands", "use_git", "run_mcp_tools"],
        "gitlab_host": "gitlab.example.com",
    }

    registry = await ToolsRegistry.configure(
        workflow_config=workflow_config,
        gl_http_client=gl_http_client,
        outbox=_outbox,
        project=project_mock,
        mcp_tools=mcp_tools,
    )

    # Verify configured tools based on privileges
    assert set(registry._enabled_tools.keys()) == {
        "create_plan",
        "add_new_task",
        "remove_task",
        "update_task_description",
        "get_plan",
        "set_task_status",
        "todo_write",
        "run_command",
        "run_git_command",
        "handover_tool",
        "request_user_clarification_tool",
        "clarification_question",
        "render_ui",
        "extra_tool",
    }
    assert not registry.is_preapproved("extra_tool")
    assert registry._mcp_tool_names == ["extra_tool"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("flow_inputs", "expected"),
    [
        pytest.param(None, {}, id="none"),
        pytest.param(
            {"agent_platform_standard_context": {"service_account_name": "sr-bot"}},
            {"agent_platform_standard_context": {"service_account_name": "sr-bot"}},
            id="mapping",
        ),
    ],
)
async def test_configure_passes_flow_inputs_to_tool_metadata(
    gl_http_client, project_mock, flow_inputs, expected
):
    """Tools read flow inputs from their metadata, never from the model."""
    registry = await ToolsRegistry.configure(
        workflow_config={
            "workflow_id": "test_workflow",
            "agent_privileges_names": ["use_git"],
            "gitlab_host": "gitlab.example.com",
        },
        gl_http_client=gl_http_client,
        outbox=_outbox,
        project=project_mock,
        flow_inputs=flow_inputs,
    )

    assert (
        registry._enabled_tools["run_git_command"].metadata["flow_inputs"] == expected
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "config_value, expected",
    [(["code_review/v1"], ["code_review/v1"]), (None, None)],
)
async def test_registry_plumbs_features(
    gl_http_client, project_mock, config_value, expected
):
    """Workflow features flow from workflow_config into tool metadata."""
    workflow_config = {
        "workflow_id": "test_workflow",
        "agent_privileges_names": ["run_commands"],
        "gitlab_host": "gitlab.example.com",
        "features": {
            "foundational_flows": {
                "enabled": True,
                "enabled_flows": config_value,
            }
        },
    }

    registry = await ToolsRegistry.configure(
        workflow_config=workflow_config,
        gl_http_client=gl_http_client,
        outbox=_outbox,
        project=project_mock,
    )

    assert registry.get("run_command").metadata["features"] == {
        "foundational_flows": {
            "enabled": True,
            "enabled_flows": expected,
        }
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("session_files", [SessionFiles(), None])
async def test_registry_hands_the_tools_the_session_files(
    gl_http_client, project_mock, session_files
):
    """The tools get the workflow's own object, which it fills only after the registry is built."""
    registry = await ToolsRegistry.configure(
        workflow_config={
            "workflow_id": "test_workflow",
            "agent_privileges_names": ["read_only_gitlab"],
            "gitlab_host": "gitlab.example.com",
        },
        gl_http_client=gl_http_client,
        outbox=_outbox,
        project=project_mock,
        session_files=session_files,
    )

    assert (
        registry.get("view_attachment").metadata.get("session_files") is session_files
    )


@pytest.mark.asyncio
async def test_registry_toolset_with_tool_options(gl_http_client, project_mock):
    """Test that tool_options are passed through to toolset and tools are cloned."""
    workflow_config = {
        "workflow_id": "test_workflow",
        "agent_privileges_names": ["read_write_gitlab"],
        "gitlab_host": "gitlab.example.com",
    }

    registry = await ToolsRegistry.configure(
        workflow_config=workflow_config,
        gl_http_client=gl_http_client,
        outbox=_outbox,
        project=project_mock,
    )

    tool_options = {"create_merge_request_note": {"internal": True}}

    # Create toolset with tool_options
    toolset = registry.toolset(["create_merge_request_note"], tool_options=tool_options)

    # Verify tool_options are available in toolset
    assert toolset._tool_options == tool_options

    # The toolset applies the options for its callers; the tool does not carry them.
    note_tool = toolset._all_tools.get("create_merge_request_note")
    assert note_tool is not None
    assert not hasattr(note_tool, "_tool_options")
    assert toolset.resolve_tool_args(
        "create_merge_request_note", {"internal": False}
    ) == {"internal": True}

    # Verify the tool in the toolset is a clone, not the same instance from the registry
    original_tool = registry.get("create_merge_request_note")
    assert note_tool is not original_tool


@pytest.mark.asyncio
async def test_blob_search_page_size_tool_option_overrides_the_model(
    gl_http_client, project_mock
):
    """A flow that pins `per_page` for blob search wins over the model's value."""
    registry = await ToolsRegistry.configure(
        workflow_config={
            "workflow_id": "test_workflow",
            "agent_privileges_names": ["read_only_gitlab"],
            "gitlab_host": "gitlab.example.com",
        },
        gl_http_client=gl_http_client,
        outbox=_outbox,
        project=project_mock,
    )
    tool_options = {"gitlab_blob_search": {"per_page": 100}}

    toolset = registry.toolset(["gitlab_blob_search"], tool_options=tool_options)
    gl_http_client.aget.return_value = GitLabHttpResponse(
        status_code=200,
        body=[{"path": f"src/f{i}.py", "data": "x"} for i in range(20)],
        headers={},
    )
    tool = toolset["gitlab_blob_search"]
    model_args = {"id": "1", "search": "authorize", "per_page": 20}

    result = json.loads(
        await tool._arun(**toolset.resolve_tool_args(tool.name, model_args))
    )

    assert gl_http_client.aget.call_args.kwargs["params"]["per_page"] == 100
    assert result["incomplete"] == []


@pytest.mark.asyncio
@pytest.mark.parametrize("pinned", [0, 500])
async def test_blob_search_page_size_tool_option_out_of_range_fails_at_load(
    gl_http_client, project_mock, pinned
):
    """An out-of-range pinned `per_page` is rejected when the toolset is built."""
    registry = await ToolsRegistry.configure(
        workflow_config={
            "workflow_id": "test_workflow",
            "agent_privileges_names": ["read_only_gitlab"],
            "gitlab_host": "gitlab.example.com",
        },
        gl_http_client=gl_http_client,
        outbox=_outbox,
        project=project_mock,
    )
    tool_options = {"gitlab_blob_search": {"per_page": pinned}}

    with pytest.raises(ValueError, match="Tool option 'per_page'"):
        registry.toolset(["gitlab_blob_search"], tool_options=tool_options)


@pytest.mark.asyncio
async def test_registry_toolset_with_tool_options_no_cross_contamination(
    gl_http_client, project_mock
):
    """Test that tool_options on one toolset don't affect another toolset's tools."""
    workflow_config = {
        "workflow_id": "test_workflow",
        "agent_privileges_names": ["read_write_gitlab"],
        "gitlab_host": "gitlab.example.com",
    }

    registry = await ToolsRegistry.configure(
        workflow_config=workflow_config,
        gl_http_client=gl_http_client,
        outbox=_outbox,
        project=project_mock,
    )

    # First toolset: internal=True
    toolset_internal = registry.toolset(
        ["create_merge_request_note"],
        tool_options={"create_merge_request_note": {"internal": True}},
    )

    # Second toolset: no tool_options (public notes)
    toolset_public = registry.toolset(["create_merge_request_note"])

    # Verify each toolset has its own tool_options
    internal_tool = toolset_internal._all_tools["create_merge_request_note"]
    public_tool = toolset_public._all_tools["create_merge_request_note"]

    assert toolset_internal.resolve_tool_args(
        "create_merge_request_note", {"internal": False}
    ) == {"internal": True}
    assert toolset_public.resolve_tool_args(
        "create_merge_request_note", {"internal": False}
    ) == {"internal": False}

    # Verify they are different instances
    assert internal_tool is not public_tool


@pytest.mark.parametrize(
    "tool_name,expected_tool,config",
    [
        (
            "read_files",
            tools.ReadFiles,
            ["read_write_files"],
        ),
        (
            "read_file",
            None,
            ["read_only_gitlab"],
        ),
        (
            "nonexistent_tool",
            None,
            ["read_write_files"],
        ),
        ("handover_tool", tools.HandoverTool, []),
    ],
    ids=["approved_tool", "not_approved_tool", "nonexistent_tool", "handover_tool"],
)
def test_get_tool(tool_metadata, tool_name, expected_tool, config):
    registry = ToolsRegistry(
        enabled_tools=config,
        preapproved_tools=[],
        tool_metadata=tool_metadata,
    )

    tool = registry.get(tool_name)
    assert tool == expected_tool or isinstance(tool, expected_tool)


@pytest.mark.parametrize(
    "requested_tools,expected_tools,config",
    [
        (
            ["read_file", "list_issues", "nonexistent_tool"],
            [tools.ListIssues],
            ["read_only_gitlab"],
        ),
        (["nonexistent_tool"], [], []),
    ],
    ids=["multiple_tools", "no_tools"],
)
def test_get_batch_tools(tool_metadata, requested_tools, expected_tools, config):
    registry = ToolsRegistry(
        enabled_tools=config,
        preapproved_tools=[],
        tool_metadata=tool_metadata,
    )

    assert [
        tool.__class__ for tool in registry.get_batch(requested_tools)
    ] == expected_tools


@pytest.mark.parametrize(
    "requested_tools,expected_tools,config",
    [
        (
            ["read_file", "handover_tool"],
            [tools.ReadFile],
            ["read_write_files"],
        ),
        (["handover_tool"], [], []),
    ],
    ids=["tools_and_noop_tools_mixed", "noop_tools_only"],
)
def test_get_handlers(tool_metadata, requested_tools, expected_tools, config):
    registry = ToolsRegistry(
        enabled_tools=config,
        preapproved_tools=[],
        tool_metadata=tool_metadata,
    )

    assert [
        tool.__class__ for tool in registry.get_handlers(requested_tools)
    ] == expected_tools


def test_preapproved_tools_initialization(tool_metadata):
    registry = ToolsRegistry(
        enabled_tools=["read_write_files", "read_only_gitlab"],
        preapproved_tools=["read_write_files"],
        tool_metadata=tool_metadata,
        registry_flow_id="bl_security",
    )

    # Default tools should always be in preapproved_tools
    default_tools = {
        "create_plan",
        "add_new_task",
        "remove_task",
        "update_task_description",
        "get_plan",
        "set_task_status",
        "todo_write",
        "handover_tool",
        "request_user_clarification_tool",
        "clarification_question",
        "render_ui",
    }
    # Tools from read_write_files privilege should be in preapproved_tools
    read_write_tools = {
        "read_file",
        "bl_prioritize_and_cap",
        "read_files",
        "create_file_with_contents",
        "edit_file",
        "list_dir",
        "bl_collect_and_flatten",
        "find_files",
        "grep",
        "mkdir",
        "bl_dedup_findings",
        "bl_write_sast_report",
        "extract_lines_from_text",
        "run_tests",
        "bl_discover_and_cluster",
    }

    assert registry._preapproved_tool_names == default_tools.union(read_write_tools)


def test_is_preapproved(tool_metadata):
    registry = ToolsRegistry(
        enabled_tools=["read_write_files", "read_only_gitlab"],
        preapproved_tools=[
            "read_write_files"
        ],  # Only read_write_files tools are preapproved
        tool_metadata=tool_metadata,
    )

    # Tool is in preapproved list
    assert registry.is_preapproved("read_file")  # from read_write_files
    assert registry.is_preapproved("edit_file")  # from read_write_files

    # Tool is not in preapproved list
    assert not registry.is_preapproved("list_issues")  # from read_only_gitlab
    assert not registry.is_preapproved("get_issue")  # from read_only_gitlab

    # Tool that doesn't exist in enabled_tools but also not in preapproved list
    assert not registry.is_preapproved("nonexistent_tool")


def test_approval_required_returns_true_for_enabled_but_not_preapproved_tool(
    tool_metadata,
):
    """Tools that are enabled but not pre-approved should require user approval."""
    registry = ToolsRegistry(
        enabled_tools=["read_only_gitlab", "read_write_gitlab"],
        preapproved_tools=["read_only_gitlab"],  # only read tools pre-approved
        tool_metadata=tool_metadata,
    )

    # read_only_gitlab tools should be preapproved
    assert registry.is_preapproved("list_issues")
    assert registry.is_preapproved("get_issue")

    # read_write_gitlab tools should not be preapproved
    assert not registry.is_preapproved("create_issue")
    assert not registry.is_preapproved("create_merge_request")
    assert not registry.is_preapproved("attach_security_scan_profile")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        ({"on_approval_needed": OnApprovalNeeded.DENY}, OnApprovalNeeded.DENY),
        (
            {"on_approval_needed": OnApprovalNeeded.DENY, "can_ask": True},
            OnApprovalNeeded.DENY,
        ),
        ({"can_ask": True}, OnApprovalNeeded.ASK),
        ({}, OnApprovalNeeded.HALT),
    ],
)
async def test_configure_forwards_on_approval_needed_to_toolsets(
    gl_http_client, project_mock, kwargs, expected
):
    """An explicit ``on_approval_needed`` wins over the config's ``allow_agent_to_request_user``, which only picks ASK
    or HALT when it is unset.

    Tools tell Rails they can ask the user only when the resolved value is ASK.
    """
    kwargs = dict(kwargs)
    can_ask = kwargs.pop("can_ask", False)
    registry = await ToolsRegistry.configure(
        workflow_config={
            "workflow_id": "test_workflow",
            "agent_privileges_names": ["read_write_files"],
            "pre_approved_agent_privileges_names": [],
            "gitlab_host": "gitlab.example.com",
            "allow_agent_to_request_user": can_ask,
        },
        gl_http_client=gl_http_client,
        outbox=_outbox,
        project=project_mock,
        **kwargs,
    )

    assert registry.toolset(["read_file"]).on_approval_needed is expected
    assert registry.get("read_file").metadata["can_ask_user"] is (
        expected is OnApprovalNeeded.ASK
    )


@pytest.mark.asyncio
async def test_registry_configuration_with_preapproved_tools(
    gl_http_client, project_mock
):
    workflow_config = {
        "workflow_id": "test_workflow",
        "agent_privileges_names": ["read_write_files", "run_commands"],
        "pre_approved_agent_privileges_names": ["read_write_files"],
        "gitlab_host": "gitlab.example.com",
    }

    registry = await ToolsRegistry.configure(
        workflow_config=workflow_config,
        gl_http_client=gl_http_client,
        outbox=_outbox,
        project=project_mock,
        registry_flow_id="bl_security",
    )

    always_enabled_tools = {tool_cls.tool_title for tool_cls in NO_OP_TOOLS}
    always_enabled_tools.update([tool_cls().name for tool_cls in _DEFAULT_TOOLS])

    read_write_tools = {
        "read_file",
        "bl_prioritize_and_cap",
        "read_files",
        "create_file_with_contents",
        "edit_file",
        "list_dir",
        "bl_collect_and_flatten",
        "find_files",
        "grep",
        "mkdir",
        "bl_dedup_findings",
        "bl_write_sast_report",
        "extract_lines_from_text",
        "run_tests",
        "bl_discover_and_cluster",
    }
    expected_preapproved = always_enabled_tools.union(read_write_tools)

    assert registry._preapproved_tool_names == expected_preapproved
    assert not registry.is_preapproved("run_command")
    assert registry.is_preapproved("handover_tool")
    assert registry.is_preapproved("add_new_task")
    assert registry.is_preapproved("edit_file")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "workflow_config",
    [(None), ({"id": 123})],
    ids=["no_workflow", "no_agent_privileges_in_workflow"],
)
async def test_registry_configuration_error(
    gl_http_client, workflow_config, project_mock
):
    with pytest.raises(RuntimeError, match="Failed to find tools configuration"):
        await ToolsRegistry.configure(
            workflow_config=workflow_config,
            gl_http_client=gl_http_client,
            outbox=_outbox,
            project=project_mock,
        )


@pytest.mark.parametrize(
    ("privileges", "tool_names", "expected_tool_names", "expected_preapproved"),
    [
        (
            ["read_write_files", "use_git", "nonexistent_privilege"],
            ["read_files", "create_file_with_contents"],
            # MCP tools are NOT automatically appended; caller must opt in explicitly
            ["read_files", "create_file_with_contents"],
            {"read_files", "create_file_with_contents"},
        ),
        (
            ["read_write_files", "use_git", "run_mcp_tools"],
            ["read_files", "create_file_with_contents"],
            # MCP tools are NOT automatically appended; caller must opt in explicitly
            ["read_files", "create_file_with_contents"],
            {"read_files", "create_file_with_contents"},
        ),
        (
            ["read_write_files", "use_git"],
            ["run_git_command"],
            # MCP tools are NOT automatically appended; caller must opt in explicitly
            ["run_git_command"],
            set(),
        ),
        (
            ["read_write_files", "use_git"],
            ["read_files", "run_git_command"],
            # MCP tools are NOT automatically appended; caller must opt in explicitly
            ["read_files", "run_git_command"],
            {"read_files"},
        ),
        (
            ["read_write_files", "use_git"],
            ["nonexistent_tool"],  # Nonexistent tool should be filtered out
            # MCP tools are NOT automatically appended; caller must opt in explicitly
            ["nonexistent_tool"],
            set(),
        ),
    ],
    ids=[
        "with all tools being preapproved tools",
        "with mcp tools enabled",
        "with all tools not being preapproved tools",
        "with mixed tools",
        "with nonexistent tool",
    ],
)
def test_toolset_method(
    tool_metadata,
    privileges,
    tool_names,
    expected_tool_names,
    expected_preapproved,
    mcp_tools,
):
    registry = ToolsRegistry(
        enabled_tools=privileges,
        preapproved_tools=["read_write_files"],
        tool_metadata=tool_metadata,
        mcp_tools=mcp_tools,
    )

    with patch(
        "duo_workflow_service.components.tools_registry.Toolset"
    ) as mock_toolset_class:
        mock_toolset = MagicMock(spec=Toolset)
        mock_toolset_class.return_value = mock_toolset

        toolset = registry.toolset(tool_names)

        expected_all_tools = {
            tool_name: registry.get(tool_name)
            for tool_name in expected_tool_names
            if registry.get(tool_name)
        }

        mock_toolset_class.assert_called_once_with(
            pre_approved=expected_preapproved,
            promoted=set(),
            promotable=set(),
            all_tools=expected_all_tools,
            tool_options={},
            approval_policy=registry,
            denied_tools=set(),
            project=tool_metadata["project"],
            on_approval_needed=OnApprovalNeeded.HALT,
        )
        assert toolset == mock_toolset


def test_toolset_does_not_inject_mcp_tools_automatically(tool_metadata, mcp_tools):
    """MCP tools must NOT be injected into toolsets automatically.

    Callers that want MCP tools must explicitly include them via
    ``tools_registry.mcp_tool_names()``.  This test verifies the fix for the
    bug described in https://gitlab.com/gitlab-org/modelops/applied-ml/code-suggestions/ai-assist/-/work_items/2412.
    """
    registry = ToolsRegistry(
        enabled_tools=["read_write_files", "run_mcp_tools"],
        preapproved_tools=[],
        tool_metadata=tool_metadata,
        mcp_tools=mcp_tools,
    )

    # Requesting only a native tool — MCP tools must NOT appear
    toolset = registry.toolset(["read_file"])

    assert "extra_tool" not in toolset._all_tools
    assert "read_file" in toolset._all_tools


def test_mcp_tool_names_accessor(tool_metadata, mcp_tools):
    """mcp_tool_names() returns the names of all registered MCP tools."""
    registry = ToolsRegistry(
        enabled_tools=["run_mcp_tools"],
        preapproved_tools=[],
        tool_metadata=tool_metadata,
        mcp_tools=mcp_tools,
    )

    assert registry.mcp_tool_names() == ["extra_tool"]


def test_mcp_tool_names_accessor_empty_when_no_mcp_tools(tool_metadata):
    """mcp_tool_names() returns an empty list when no MCP tools are registered."""
    registry = ToolsRegistry(
        enabled_tools=[],
        preapproved_tools=[],
        tool_metadata=tool_metadata,
        mcp_tools=None,
    )

    assert registry.mcp_tool_names() == []


def test_toolset_with_explicit_mcp_tools(tool_metadata, mcp_tools):
    """Callers that explicitly include mcp_tool_names() receive MCP tools in the toolset."""
    registry = ToolsRegistry(
        enabled_tools=["read_write_files", "run_mcp_tools"],
        preapproved_tools=[],
        tool_metadata=tool_metadata,
        mcp_tools=mcp_tools,
    )

    toolset = registry.toolset(["read_file"] + registry.mcp_tool_names())

    assert "extra_tool" in toolset._all_tools
    assert "read_file" in toolset._all_tools


def test_toolset_filters_denied_tools(tool_metadata):
    registry = ToolsRegistry(
        enabled_tools=["read_write_files", "read_only_gitlab"],
        preapproved_tools=[],
        tool_metadata=tool_metadata,
        denied_tools=["read_file", "list_issues"],
    )

    toolset = registry.toolset(["read_file", "list_issues", "edit_file"])

    assert "read_file" not in toolset._all_tools
    assert "list_issues" not in toolset._all_tools
    assert "edit_file" in toolset._all_tools
    # The denied set is exposed on the toolset so executors can report
    # attempts to call governance-denied tools.
    assert toolset.denied_tools == {"read_file", "list_issues"}


def test_toolset_denied_set_excludes_tools_the_flow_never_had(tool_metadata):
    registry = ToolsRegistry(
        enabled_tools=["read_write_files", "read_only_gitlab"],
        preapproved_tools=[],
        tool_metadata=tool_metadata,
        denied_tools=["read_file", "list_issues"],
    )

    toolset = registry.toolset(["read_file", "edit_file"])

    # list_issues is denied instance-wide but was never part of this toolset,
    # so an attempt to call it is not a rule-blocked invocation for this flow.
    assert toolset.denied_tools == {"read_file"}


def test_toolset_filters_denied_mcp_tools(tool_metadata, mcp_tools):
    """Denied MCP tools are excluded even when the caller explicitly requests them."""
    registry = ToolsRegistry(
        enabled_tools=["read_write_files", "run_mcp_tools"],
        preapproved_tools=[],
        tool_metadata=tool_metadata,
        mcp_tools=mcp_tools,
        denied_tools=["extra_tool"],
    )

    # Caller explicitly opts in to MCP tools via mcp_tool_names()
    toolset = registry.toolset(["read_file"] + registry.mcp_tool_names())

    assert "extra_tool" not in toolset._all_tools
    assert "read_file" in toolset._all_tools


class TestUnavailableTools:
    """Requested tools a toolset drops are logged, never silently lost."""

    @pytest.mark.parametrize(
        ("registry_kwargs", "client_capable", "requested", "expected_fields"),
        [
            pytest.param(
                {"enabled_tools": ["use_git"]},
                False,
                ["read_file", "run_git_command"],
                {
                    "missing_privilege_tools": ["read_file"],
                    "granting_privileges": ["read_only_files", "read_write_files"],
                },
                id="missing_privilege",
            ),
            pytest.param(
                # read_file_chunked shares read_file's name; with no file privilege
                # the privilege, not the capability, is why read_file is missing.
                {"enabled_tools": ["use_git"]},
                True,
                ["read_file"],
                {
                    "missing_privilege_tools": ["read_file"],
                    "granting_privileges": ["read_only_files", "read_write_files"],
                },
                id="missing_privilege_superseding_tool",
            ),
            pytest.param(
                {
                    "enabled_tools": ["read_only_files"],
                    "language_server_version": LanguageServerVersion.from_string(
                        "0.0.0"
                    ),
                },
                False,
                ["read_file"],
                {"unsupported_client_tools": ["read_file"]},
                id="unsupported_client_language_server",
            ),
            pytest.param(
                {"enabled_tools": []},
                False,
                ["notify_me_when"],
                {"unsupported_client_tools": ["notify_me_when"]},
                id="unsupported_client_capability",
            ),
            pytest.param(
                # The client can render web search, but is_available() is False.
                {"enabled_tools": []},
                True,
                ["web_search"],
                {"session_disabled_tools": ["web_search"]},
                id="session_disabled",
            ),
            pytest.param(
                {"enabled_tools": ["use_git"]},
                False,
                ["read_files_typo"],
                {"unknown_tools": ["read_files_typo"]},
                id="unknown",
            ),
            pytest.param(
                {"enabled_tools": ["use_git", "read_only_files"]},
                False,
                ["read_files_typo", "edit_file", "list_dir", "notify_me_when"],
                {
                    "missing_privilege_tools": ["edit_file"],
                    "unsupported_client_tools": ["notify_me_when"],
                    "unknown_tools": ["read_files_typo"],
                    "granting_privileges": ["read_write_files"],
                },
                id="mixed_reasons",
            ),
            pytest.param(
                # Union of granting privileges, deduplicated and sorted.
                {"enabled_tools": ["use_git"]},
                False,
                ["read_file", "edit_file"],
                {
                    "missing_privilege_tools": ["edit_file", "read_file"],
                    "granting_privileges": ["read_only_files", "read_write_files"],
                },
                id="granting_privileges_union",
            ),
            pytest.param(
                # The privilege is enabled, but no privilege unlocks BLSA tools outside bl_security.
                {
                    "enabled_tools": ["read_write_files"],
                    "registry_flow_id": "developer",
                },
                True,
                ["bl_write_sast_report", "edit_file"],
                {"flow_restricted_tools": ["bl_write_sast_report"]},
                id="flow_restricted",
            ),
            pytest.param(
                # A saved catalog flow has no registry id, so it never gets a flow-internal tool
                # no admin rule can reach.
                {"enabled_tools": ["read_write_gitlab"], "registry_flow_id": None},
                True,
                ["post_secret_fp_analysis_to_gitlab", "create_issue"],
                {"flow_restricted_tools": ["post_secret_fp_analysis_to_gitlab"]},
                id="flow_internal_tool_in_catalog_flow",
            ),
            pytest.param(
                # Inside bl_security the real cause is the privilege.
                {"enabled_tools": ["use_git"], "registry_flow_id": "bl_security"},
                True,
                ["bl_write_sast_report"],
                {
                    "missing_privilege_tools": ["bl_write_sast_report"],
                    "granting_privileges": ["read_write_files"],
                },
                id="bl_tool_missing_privilege_in_bl_security",
            ),
        ],
    )
    def test_logs_unavailable_tools_with_reason(
        self,
        monkeypatch,
        tool_metadata,
        registry_kwargs,
        client_capable,
        requested,
        expected_fields,
    ):
        monkeypatch.setattr(
            tools_registry, "is_client_capable", lambda _caps: client_capable
        )
        monkeypatch.setattr(
            tools.AgentCoreWebSearch,
            "is_available",
            classmethod(lambda cls, _config: False),
        )
        registry = ToolsRegistry(
            preapproved_tools=[], tool_metadata=tool_metadata, **registry_kwargs
        )

        with capture_logs() as cap_logs:
            toolset = registry.toolset(requested)

        unavailable = {
            name
            for key in (
                "flow_restricted_tools",
                "missing_privilege_tools",
                "unsupported_client_tools",
                "session_disabled_tools",
                "not_deployed_tools",
                "unknown_tools",
            )
            for name in expected_fields.get(key, [])
        }
        # Logging only: every requested tool that is not reported is still granted.
        assert set(toolset._all_tools) == set(requested) - unavailable
        entries = [
            e
            for e in cap_logs
            if e["event"] == "Requested tools unavailable in toolset"
        ]
        assert len(entries) == 1
        # Exact match: fixed field names only, and empty fields are omitted.
        assert entries[0] == {
            "event": "Requested tools unavailable in toolset",
            "log_level": "info",
            **expected_fields,
        }

    @pytest.mark.parametrize(
        ("requested", "denied_tools"),
        [
            pytest.param(["read_file", "list_dir"], [], id="everything_granted"),
            pytest.param(["read_file", "list_dir"], ["read_file"], id="denied"),
        ],
    )
    def test_silent_when_nothing_unavailable(
        self, tool_metadata, requested, denied_tools
    ):
        """Governance-denied tools are reported by denied_tools, not as unavailable."""
        registry = ToolsRegistry(
            enabled_tools=["read_only_files"],
            preapproved_tools=[],
            tool_metadata=tool_metadata,
            denied_tools=denied_tools,
        )

        with capture_logs() as cap_logs:
            registry.toolset(requested)

        assert not [
            e
            for e in cap_logs
            if e["event"] == "Requested tools unavailable in toolset"
        ]


@pytest.mark.asyncio
async def test_registry_configuration_with_denied_tools(gl_http_client, project_mock):
    workflow_config = {
        "workflow_id": "test_workflow",
        "agent_privileges_names": ["read_write_files"],
        "gitlab_host": "gitlab.example.com",
    }

    registry = await ToolsRegistry.configure(
        workflow_config=workflow_config,
        gl_http_client=gl_http_client,
        outbox=_outbox,
        project=project_mock,
        denied_tools=["read_file"],
    )

    assert registry._denied_tools == {"read_file"}


@pytest.mark.asyncio
async def test_registry_configuration_jwt_deny_overrides_workflow_config_preapproval(
    gl_http_client, project_mock
):
    """JWT deny list should override pre-approvals set via workflow_config."""
    workflow_config = {
        "workflow_id": "test_workflow",
        "agent_privileges_names": ["read_write_files"],
        "pre_approved_agent_privileges_names": ["read_write_files"],
        "gitlab_host": "gitlab.example.com",
    }

    registry = await ToolsRegistry.configure(
        workflow_config=workflow_config,
        gl_http_client=gl_http_client,
        outbox=_outbox,
        project=project_mock,
        denied_tools=["read_file"],
    )

    # read_file is pre-approved via workflow_config but denied via JWT
    assert registry.is_preapproved("edit_file")  # other pre-approved tool unaffected
    toolset = registry.toolset(["read_file", "edit_file"])
    assert "read_file" not in toolset._all_tools
    assert "edit_file" in toolset._all_tools


@pytest.mark.asyncio
async def test_registry_configuration_jwt_ask_overrides_workflow_config_preapproval(
    gl_http_client, project_mock
):
    """JWT ask list should override pre-approvals set via workflow_config."""
    workflow_config = {
        "workflow_id": "test_workflow",
        "agent_privileges_names": ["read_write_files"],
        "pre_approved_agent_privileges_names": ["read_write_files"],
        "gitlab_host": "gitlab.example.com",
    }

    registry = await ToolsRegistry.configure(
        workflow_config=workflow_config,
        gl_http_client=gl_http_client,
        outbox=_outbox,
        project=project_mock,
        ask_tools=["read_file"],
    )

    # Unlike deny, ask keeps the tool available -- it just always prompts.
    assert not registry.is_preapproved("read_file")
    assert registry.is_preapproved("edit_file")
    toolset = registry.toolset(["read_file", "edit_file"])
    assert "read_file" in toolset._all_tools
    assert "read_file" not in toolset._pre_approved
    assert "edit_file" in toolset._pre_approved
    assert await registry.approval_required("read_file", {"path": "x"})


@pytest.mark.asyncio
async def test_registry_ask_overrides_default_tool_blanket_preapproval(
    gl_http_client, project_mock
):
    """Default tools are pre-approved unconditionally; an ask rule must still win."""
    workflow_config = {
        "workflow_id": "test_workflow",
        "agent_privileges_names": [],
        "pre_approved_agent_privileges_names": [],
        "gitlab_host": "gitlab.example.com",
    }

    baseline = await ToolsRegistry.configure(
        workflow_config=workflow_config,
        gl_http_client=gl_http_client,
        outbox=_outbox,
        project=project_mock,
    )
    default_tool = next(iter(baseline._preapproved_tool_names))

    registry = await ToolsRegistry.configure(
        workflow_config=workflow_config,
        gl_http_client=gl_http_client,
        outbox=_outbox,
        project=project_mock,
        ask_tools=[default_tool],
    )

    assert baseline.is_preapproved(default_tool)
    assert not registry.is_preapproved(default_tool)


@pytest.mark.asyncio
async def test_ask_listed_tool_names_reports_ask_listed_names(
    gl_http_client, project_mock
):
    workflow_config = {
        "workflow_id": "test_workflow",
        "agent_privileges_names": ["read_write_files"],
        "pre_approved_agent_privileges_names": [],
        "gitlab_host": "gitlab.example.com",
    }

    registry = await ToolsRegistry.configure(
        workflow_config=workflow_config,
        gl_http_client=gl_http_client,
        outbox=_outbox,
        project=project_mock,
        ask_tools=["read_file"],
    )

    assert registry.ask_listed_tool_names(["read_file", "edit_file"]) == {"read_file"}
    assert registry.ask_listed_tool_names([]) == set()


@pytest.mark.asyncio
async def test_registry_allowed_tools_preapprove_within_unapproved_privilege(
    gl_http_client, project_mock
):
    """A per-tool admin allow pre-approves a tool whose privilege group is not pre-approved."""
    workflow_config = {
        "workflow_id": "test_workflow",
        "agent_privileges_names": ["read_write_files"],
        "pre_approved_agent_privileges_names": [],
        "gitlab_host": "gitlab.example.com",
    }

    registry = await ToolsRegistry.configure(
        workflow_config=workflow_config,
        gl_http_client=gl_http_client,
        outbox=_outbox,
        project=project_mock,
        allowed_tools=["read_file"],
    )

    assert registry.is_preapproved("read_file")
    assert not registry.is_preapproved("edit_file")
    toolset = registry.toolset(["read_file", "edit_file"])
    assert "read_file" in toolset._pre_approved
    assert "edit_file" not in toolset._pre_approved


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "extra_kwargs,expected_preapproved",
    [
        # ask outranks allow for the same tool
        ({"ask_tools": ["read_file"]}, False),
        # deny strips the tool before pre-approval matters
        ({"denied_tools": ["read_file"]}, False),
    ],
)
async def test_registry_allowed_tools_do_not_outrank_ask_or_deny(
    gl_http_client, project_mock, extra_kwargs, expected_preapproved
):
    workflow_config = {
        "workflow_id": "test_workflow",
        "agent_privileges_names": ["read_write_files"],
        "pre_approved_agent_privileges_names": [],
        "gitlab_host": "gitlab.example.com",
    }

    registry = await ToolsRegistry.configure(
        workflow_config=workflow_config,
        gl_http_client=gl_http_client,
        outbox=_outbox,
        project=project_mock,
        allowed_tools=["read_file"],
        **extra_kwargs,
    )

    toolset = registry.toolset(["read_file", "edit_file"])
    assert ("read_file" in toolset._pre_approved) is expected_preapproved


@pytest.mark.asyncio
async def test_registry_allowed_tools_ignore_tools_outside_enabled_privileges(
    gl_http_client, project_mock
):
    """An allow cannot introduce a tool the flow's privileges never enabled."""
    workflow_config = {
        "workflow_id": "test_workflow",
        "agent_privileges_names": ["read_write_files"],
        "pre_approved_agent_privileges_names": [],
        "gitlab_host": "gitlab.example.com",
    }

    registry = await ToolsRegistry.configure(
        workflow_config=workflow_config,
        gl_http_client=gl_http_client,
        outbox=_outbox,
        project=project_mock,
        allowed_tools=["create_issue"],
    )

    assert registry.get("create_issue") is None
    assert not registry.is_preapproved("create_issue")


# Tests for Generic GitLab API Tools


class TestGenericGitLabAPITools:
    """Tests for generic GitLab API tools integration with ToolsRegistry."""

    def test_generic_tools_available_with_read_only_gitlab(self, tool_metadata):
        """Test that generic tools are available with read_only_gitlab privilege."""
        registry = ToolsRegistry(
            enabled_tools=["read_only_gitlab"],
            preapproved_tools=[],
            tool_metadata=tool_metadata,
        )

        assert "gitlab_api_get" in registry._enabled_tools
        assert "gitlab_graphql" in registry._enabled_tools
        assert isinstance(registry._enabled_tools["gitlab_api_get"], GitLabApiGet)
        assert isinstance(registry._enabled_tools["gitlab_graphql"], GitLabGraphQL)

    def test_generic_tools_not_available_without_gitlab_privileges(self, tool_metadata):
        """Test that generic tools are NOT available without GitLab privileges."""
        registry = ToolsRegistry(
            enabled_tools=["read_write_files"],
            preapproved_tools=[],
            tool_metadata=tool_metadata,
        )

        assert "gitlab_api_get" not in registry._enabled_tools
        assert "gitlab_graphql" not in registry._enabled_tools

    def test_generic_tools_follow_preapproval_rules(self, tool_metadata):
        """Test that generic tools follow the same preapproval rules as other read_only_gitlab tools."""
        registry_preapproved = ToolsRegistry(
            enabled_tools=["read_only_gitlab"],
            preapproved_tools=["read_only_gitlab"],
            tool_metadata=tool_metadata,
        )
        assert registry_preapproved.is_preapproved("gitlab_api_get")
        assert registry_preapproved.is_preapproved("gitlab_graphql")

        registry_not_preapproved = ToolsRegistry(
            enabled_tools=["read_only_gitlab"],
            preapproved_tools=[],
            tool_metadata=tool_metadata,
        )
        assert not registry_not_preapproved.is_preapproved("gitlab_api_get")
        assert not registry_not_preapproved.is_preapproved("gitlab_graphql")

    def test_generic_tools_can_be_used_in_toolset(self, tool_metadata):
        """Test that generic tools can be requested in a toolset."""
        registry = ToolsRegistry(
            enabled_tools=["read_only_gitlab"],
            preapproved_tools=[],
            tool_metadata=tool_metadata,
        )

        toolset = registry.toolset(["gitlab_api_get", "gitlab_graphql"])

        assert "gitlab_api_get" in toolset._all_tools
        assert "gitlab_graphql" in toolset._all_tools


class TestCapabilityDependentTools:
    """Tests for capability-dependent tools functionality."""

    @patch("duo_workflow_service.components.tools_registry.is_client_capable")
    def test_capability_dependent_tool_enabled_when_capable(
        self, mock_is_client_capable, tool_metadata
    ):
        """Test that capability-dependent tools are enabled when client has the capability."""
        mock_is_client_capable.return_value = True

        registry = ToolsRegistry(
            enabled_tools=["run_commands"],
            preapproved_tools=[],
            tool_metadata=tool_metadata,
        )

        # Instance of ShellCommand instead of RunCommand should be in enabled tools when capability is present
        assert "run_command" in registry._enabled_tools
        assert isinstance(registry._enabled_tools["run_command"], ShellCommand)

    @patch("duo_workflow_service.components.tools_registry.is_client_capable")
    def test_capability_dependent_tool_disabled_when_not_capable(
        self, mock_is_client_capable, tool_metadata
    ):
        """Test that capability-dependent tools are disabled when client lacks the capability."""
        mock_is_client_capable.return_value = False

        registry = ToolsRegistry(
            enabled_tools=["run_commands"],
            preapproved_tools=[],
            tool_metadata=tool_metadata,
        )

        # Instance RunCommand instead of ShellCommand should be in enabled tools when capability is present
        assert "run_command" in registry._enabled_tools
        assert isinstance(registry._enabled_tools["run_command"], RunCommand)

    @patch("duo_workflow_service.components.tools_registry.is_client_capable")
    def test_capability_dependent_tool_disabled_when_enabled_but_missing_privilege(
        self, mock_is_client_capable, tool_metadata
    ):
        """Even if frontend sends capability, if agent privilege is missing, don't add it."""
        mock_is_client_capable.return_value = True

        registry = ToolsRegistry(
            enabled_tools=[],
            preapproved_tools=[],
            tool_metadata=tool_metadata,
        )

        assert "run_command" not in registry._enabled_tools

    @pytest.mark.parametrize(
        ("capable", "expected_cls"), [(True, tools.GrepLiteral), (False, tools.Grep)]
    )
    @patch("duo_workflow_service.components.tools_registry.is_client_capable")
    def test_grep_literal_supersedes_grep_only_with_capability(
        self, mock_is_client_capable, capable, expected_cls, tool_metadata
    ):
        mock_is_client_capable.side_effect = lambda cap: (
            capable and "grep_fixed_strings" in cap
        )

        registry = ToolsRegistry(
            enabled_tools=["read_only_files"],
            preapproved_tools=[],
            tool_metadata=tool_metadata,
        )

        assert type(registry._enabled_tools["grep"]) is expected_cls

    @patch("duo_workflow_service.components.tools_registry.is_client_capable")
    def test_notify_me_when_enabled_when_capable(
        self, mock_is_client_capable, tool_metadata
    ):
        """notify_me_when is registered when the client declares the capability."""
        mock_is_client_capable.side_effect = lambda cap: "schedule_notification" in cap

        registry = ToolsRegistry(
            enabled_tools=[],
            preapproved_tools=[],
            tool_metadata=tool_metadata,
        )

        assert "notify_me_when" in registry._enabled_tools
        assert isinstance(registry._enabled_tools["notify_me_when"], NotifyMeWhen)

    @patch("duo_workflow_service.components.tools_registry.is_client_capable")
    def test_notify_me_when_absent_without_capability(
        self, mock_is_client_capable, tool_metadata
    ):
        """notify_me_when is not registered when the client lacks the capability."""
        mock_is_client_capable.return_value = False

        registry = ToolsRegistry(
            enabled_tools=[],
            preapproved_tools=[],
            tool_metadata=tool_metadata,
        )

        assert "notify_me_when" not in registry._enabled_tools

    def test_capability_dependent_tool_missing_required_capability_raises_error(
        self, tool_metadata
    ):
        """Test that missing required_capability attribute raises RuntimeError."""
        mock_tool_cls = MagicMock(spec=BaseTool)
        mock_tool_cls.__name__ = "MockTool"
        if hasattr(mock_tool_cls, "required_capability"):
            delattr(mock_tool_cls, "required_capability")

        with patch(
            "duo_workflow_service.components.tools_registry._CAPABILITY_DEPENDENT_TOOLS",
            [mock_tool_cls],
        ):
            with pytest.raises(
                RuntimeError,
                match="Tool MockTool is in _CAPABILITY_DEPENDENT_TOOLS but does not define 'required_capability'",
            ):
                ToolsRegistry(
                    enabled_tools=[],
                    preapproved_tools=[],
                    tool_metadata=tool_metadata,
                )

    def test_capability_dependent_tool_empty_required_capability_raises_error(
        self, tool_metadata
    ):
        """Test that empty required_capability frozenset raises RuntimeError."""
        mock_tool_cls = MagicMock(spec=BaseTool)
        mock_tool_cls.__name__ = "MockTool"
        mock_tool_cls.required_capability = frozenset()

        with patch(
            "duo_workflow_service.components.tools_registry._CAPABILITY_DEPENDENT_TOOLS",
            [mock_tool_cls],
        ):
            with pytest.raises(
                RuntimeError,
                match="Tool MockTool is in _CAPABILITY_DEPENDENT_TOOLS but does not define 'required_capability'",
            ):
                ToolsRegistry(
                    enabled_tools=[],
                    preapproved_tools=[],
                    tool_metadata=tool_metadata,
                )

    @patch("duo_workflow_service.components.tools_registry.is_client_capable")
    def test_capability_dependent_tool_inherits_preapproval(
        self, mock_is_client_capable, tool_metadata
    ):
        """Test that capability-dependent tools are enabled when client has the capability."""
        mock_is_client_capable.return_value = True

        registry = ToolsRegistry(
            enabled_tools=["run_commands"],
            preapproved_tools=["run_commands"],
            tool_metadata=tool_metadata,
        )

        # Instance of ShellCommand instead of RunCommand should be in enabled tools when capability is present
        assert "run_command" in registry._enabled_tools
        assert "run_command" in registry._preapproved_tool_names
        assert isinstance(registry._enabled_tools["run_command"], ShellCommand)

    @patch("duo_workflow_service.components.tools_registry.is_client_capable")
    def test_denied_superseded_tool_also_denies_superseding_tool(
        self, mock_is_client_capable, tool_metadata
    ):
        """Denying a tool name should deny both superseded and superseding tool instances."""
        mock_is_client_capable.return_value = True

        registry = ToolsRegistry(
            enabled_tools=["run_commands"],
            preapproved_tools=[],
            tool_metadata=tool_metadata,
            denied_tools=["run_command"],
        )

        # ShellCommand supersedes RunCommand under the same name
        assert isinstance(registry._enabled_tools["run_command"], ShellCommand)

        toolset = registry.toolset(["run_command"])

        # Denied tool should be stripped even though ShellCommand is the active instance
        assert "run_command" not in toolset._all_tools


class TestToolCallApprovals:
    """Tests for tool call approval delegation to Rails."""

    @pytest.mark.asyncio
    async def test_preapproved_tools_skip_rails_call(self, tool_metadata):
        """Preapproved tools are approved locally without calling Rails."""
        registry = ToolsRegistry(
            enabled_tools=["read_write_files"],
            preapproved_tools=["read_write_files"],
            tool_metadata=tool_metadata,
        )

        # Preapproved tools should not require approval regardless of args
        assert not await registry.approval_required("read_file", {"path": "/any/path"})
        assert not await registry.approval_required("read_file", {})

    @pytest.mark.asyncio
    async def test_non_preapproved_tool_calls_rails(self, tool_metadata):
        """Non-preapproved tools delegate approval check to Rails via GraphQL."""
        mock_client = AsyncMock()
        mock_client.graphql.return_value = {
            "duoWorkflowWorkflows": {"nodes": [{"toolCallApproved": True}]}
        }

        registry = ToolsRegistry(
            enabled_tools=["read_write_files"],
            preapproved_tools=[],
            tool_metadata=tool_metadata,
            gl_http_client=mock_client,
            workflow_id="123",
        )

        result = await registry.approval_required(
            "read_file", {"path": "/tmp/test.txt"}
        )
        assert not result  # Rails says approved

        mock_client.graphql.assert_called_once()
        call_args = mock_client.graphql.call_args
        assert call_args[0][1]["toolName"] == "read_file"
        assert (
            call_args[0][1]["workflowId"]
            == "gid://gitlab/Ai::DuoWorkflows::Workflow/123"
        )

    @pytest.mark.asyncio
    async def test_rails_returns_not_approved(self, tool_metadata):
        """When Rails says not approved, approval is required."""
        mock_client = AsyncMock()
        mock_client.graphql.return_value = {
            "duoWorkflowWorkflows": {"nodes": [{"toolCallApproved": False}]}
        }

        registry = ToolsRegistry(
            enabled_tools=["read_write_files"],
            preapproved_tools=[],
            tool_metadata=tool_metadata,
            gl_http_client=mock_client,
            workflow_id="123",
        )

        result = await registry.approval_required(
            "read_file", {"path": "/tmp/test.txt"}
        )
        assert result  # Not approved → requires approval

    @pytest.mark.asyncio
    async def test_rails_call_failure_requires_approval(self, tool_metadata):
        """If the Rails call fails, default to requiring approval."""
        mock_client = AsyncMock()
        mock_client.graphql.side_effect = Exception("connection error")

        registry = ToolsRegistry(
            enabled_tools=["read_write_files"],
            preapproved_tools=[],
            tool_metadata=tool_metadata,
            gl_http_client=mock_client,
            workflow_id="123",
        )

        result = await registry.approval_required(
            "read_file", {"path": "/tmp/test.txt"}
        )
        assert result  # Failure → requires approval (safe default)

    @pytest.mark.asyncio
    async def test_no_http_client_requires_approval(self, tool_metadata):
        """Without an HTTP client, non-preapproved tools require approval."""
        registry = ToolsRegistry(
            enabled_tools=["read_write_files"],
            preapproved_tools=[],
            tool_metadata=tool_metadata,
        )

        result = await registry.approval_required(
            "read_file", {"path": "/tmp/test.txt"}
        )
        assert result

    @pytest.mark.asyncio
    async def test_tool_args_serialized_as_compact_json(self, tool_metadata):
        """Tool args are serialized as compact JSON when sent to Rails."""
        mock_client = AsyncMock()
        mock_client.graphql.return_value = {
            "duoWorkflowWorkflows": {"nodes": [{"toolCallApproved": True}]}
        }

        registry = ToolsRegistry(
            enabled_tools=["run_commands"],
            preapproved_tools=[],
            tool_metadata=tool_metadata,
            gl_http_client=mock_client,
            workflow_id="456",
        )

        await registry.approval_required(
            "run_command", {"command": "git checkout main"}
        )

        call_args = mock_client.graphql.call_args
        assert call_args[0][1]["toolCallArgs"] == '{"command":"git checkout main"}'

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("tool_args", "expected_json"),
        [
            (
                {"program": "git", "args": "diff -- .gitlab-ci.yml"},
                '{"program":"git","args":"diff -- .gitlab-ci.yml"}',
            ),
            (
                {"command": "echo 'año'", "timeout": 30},
                '{"command":"echo \'año\'","timeout":30}',
            ),
        ],
        ids=["model_key_order", "raw_utf8"],
    )
    async def test_tool_args_sent_to_rails_match_client_serialization(
        self, tool_metadata, tool_args, expected_json
    ):
        """Rails compares this string with the hash of the client's JSON.stringify(toolArgs)."""
        mock_client = AsyncMock()
        mock_client.graphql.return_value = {
            "duoWorkflowWorkflows": {"nodes": [{"toolCallApproved": True}]}
        }

        registry = ToolsRegistry(
            enabled_tools=["run_commands"],
            preapproved_tools=[],
            tool_metadata=tool_metadata,
            gl_http_client=mock_client,
            workflow_id="456",
        )

        await registry.approval_required("run_command", tool_args)

        call_args = mock_client.graphql.call_args
        assert call_args[0][1]["toolCallArgs"] == expected_json

    @pytest.mark.asyncio
    async def test_non_serializable_args_requires_approval(self, tool_metadata):
        """Non-JSON-serializable tool args should default to requiring approval."""
        mock_client = AsyncMock()

        registry = ToolsRegistry(
            enabled_tools=["read_write_files"],
            preapproved_tools=[],
            tool_metadata=tool_metadata,
            gl_http_client=mock_client,
            workflow_id="123",
        )

        result = await registry.approval_required(
            "read_file",
            {"path": object()},  # not JSON-serializable
        )
        assert result
        mock_client.graphql.assert_not_called()

    @pytest.mark.asyncio
    async def test_empty_nodes_requires_approval(self, tool_metadata):
        """Empty GraphQL nodes response should default to requiring approval."""
        mock_client = AsyncMock()
        mock_client.graphql.return_value = {"duoWorkflowWorkflows": {"nodes": []}}

        registry = ToolsRegistry(
            enabled_tools=["read_write_files"],
            preapproved_tools=[],
            tool_metadata=tool_metadata,
            gl_http_client=mock_client,
            workflow_id="123",
        )

        result = await registry.approval_required(
            "read_file", {"path": "/tmp/test.txt"}
        )
        assert result

    def test_is_preapproved(self, tool_metadata):
        """Test the sync is_preapproved method."""
        registry = ToolsRegistry(
            enabled_tools=["read_write_files", "run_commands"],
            preapproved_tools=["read_write_files"],
            tool_metadata=tool_metadata,
        )

        assert registry.is_preapproved("read_file")
        assert not registry.is_preapproved("run_command")

    @pytest.mark.asyncio
    async def test_approved_result_is_cached(self, tool_metadata):
        """Approved tool calls are cached; subsequent checks skip GraphQL."""
        mock_client = AsyncMock()
        mock_client.graphql.return_value = {
            "duoWorkflowWorkflows": {"nodes": [{"toolCallApproved": True}]}
        }

        registry = ToolsRegistry(
            enabled_tools=["read_write_files"],
            preapproved_tools=[],
            tool_metadata=tool_metadata,
            gl_http_client=mock_client,
            workflow_id="123",
        )

        args = {"path": "/tmp/test.txt"}
        assert not await registry.approval_required("read_file", args)
        assert not await registry.approval_required("read_file", args)

        mock_client.graphql.assert_called_once()

    @pytest.mark.asyncio
    async def test_different_args_not_served_from_cache(self, tool_metadata):
        """Different tool args are separate cache entries and still call GraphQL."""
        mock_client = AsyncMock()
        mock_client.graphql.return_value = {
            "duoWorkflowWorkflows": {"nodes": [{"toolCallApproved": True}]}
        }

        registry = ToolsRegistry(
            enabled_tools=["read_write_files"],
            preapproved_tools=[],
            tool_metadata=tool_metadata,
            gl_http_client=mock_client,
            workflow_id="123",
        )

        await registry.approval_required("read_file", {"path": "/tmp/a.txt"})
        await registry.approval_required("read_file", {"path": "/tmp/b.txt"})

        assert mock_client.graphql.call_count == 2

    @pytest.mark.asyncio
    async def test_same_args_different_key_order_hits_cache(self, tool_metadata):
        """Semantically identical args with different key order should hit cache."""
        mock_client = AsyncMock()
        mock_client.graphql.return_value = {
            "duoWorkflowWorkflows": {"nodes": [{"toolCallApproved": True}]}
        }

        registry = ToolsRegistry(
            enabled_tools=["read_write_files"],
            preapproved_tools=[],
            tool_metadata=tool_metadata,
            gl_http_client=mock_client,
            workflow_id="123",
        )

        await registry.approval_required(
            "read_file", {"path": "/tmp/t.txt", "mode": "r"}
        )
        await registry.approval_required(
            "read_file", {"mode": "r", "path": "/tmp/t.txt"}
        )

        mock_client.graphql.assert_called_once()

    @pytest.mark.asyncio
    async def test_not_approved_result_is_not_cached(self, tool_metadata):
        """Not-approved results must not be cached so new patterns can take effect."""
        mock_client = AsyncMock()
        mock_client.graphql.return_value = {
            "duoWorkflowWorkflows": {"nodes": [{"toolCallApproved": False}]}
        }

        registry = ToolsRegistry(
            enabled_tools=["read_write_files"],
            preapproved_tools=[],
            tool_metadata=tool_metadata,
            gl_http_client=mock_client,
            workflow_id="123",
        )

        args = {"path": "/tmp/test.txt"}
        assert await registry.approval_required("read_file", args)
        assert await registry.approval_required("read_file", args)

        assert mock_client.graphql.call_count == 2

    @pytest.mark.asyncio
    async def test_error_result_is_not_cached(self, tool_metadata):
        """GraphQL errors must not be cached so retries can succeed."""
        mock_client = AsyncMock()
        mock_client.graphql.side_effect = [
            Exception("connection error"),
            {"duoWorkflowWorkflows": {"nodes": [{"toolCallApproved": True}]}},
        ]

        registry = ToolsRegistry(
            enabled_tools=["read_write_files"],
            preapproved_tools=[],
            tool_metadata=tool_metadata,
            gl_http_client=mock_client,
            workflow_id="123",
        )

        args = {"path": "/tmp/test.txt"}
        assert await registry.approval_required("read_file", args)
        assert not await registry.approval_required("read_file", args)

        assert mock_client.graphql.call_count == 2


class TestMcpToolApprovals:
    """Tests for MCP tool approval and deny functionality."""

    def test_mcp_tool_preapproval_not_broken_by_unrelated_deny(
        self, tool_metadata, mcp_tools
    ):
        """MCP tool pre-approvals should still work when unrelated tools are denied."""
        registry = ToolsRegistry(
            enabled_tools=["run_mcp_tools"],
            preapproved_tools=["run_mcp_tools"],
            tool_metadata=tool_metadata,
            mcp_tools=mcp_tools,
            denied_tools=["create_issue"],  # unrelated deny
        )

        assert registry.is_preapproved("extra_tool")

    def test_mcp_tool_denied_even_when_preapproved(self, tool_metadata, mcp_tools):
        """Deny should win over MCP pre-approval for the same tool."""
        registry = ToolsRegistry(
            enabled_tools=["run_mcp_tools"],
            preapproved_tools=["run_mcp_tools"],
            tool_metadata=tool_metadata,
            mcp_tools=mcp_tools,
            denied_tools=["extra_tool"],
        )

        toolset = registry.toolset(["extra_tool"])

        assert "extra_tool" not in toolset._all_tools

    def test_mcp_tool_server_prefixed_name_preapproval(self, tool_metadata):
        """MCP tools using mcp__SERVER__TOOL naming format should be pre-approvable."""

        mcp_tool = contract_pb2.McpTool(
            name="mcp__context7__get_docs", description="Get docs from context7"
        )
        mcp_tools = convert_mcp_tools_to_configs(mcp_tools=[mcp_tool])

        registry = ToolsRegistry(
            enabled_tools=["run_mcp_tools"],
            preapproved_tools=["run_mcp_tools"],
            tool_metadata=tool_metadata,
            mcp_tools=mcp_tools,
        )

        assert registry.is_preapproved("mcp__context7__get_docs")

    def test_mcp_tool_server_prefixed_name_denied(self, tool_metadata):
        """MCP tools using mcp__SERVER__TOOL naming format should be deniable."""

        mcp_tool = contract_pb2.McpTool(
            name="mcp__context7__get_docs", description="Get docs from context7"
        )
        mcp_tools = convert_mcp_tools_to_configs(mcp_tools=[mcp_tool])

        registry = ToolsRegistry(
            enabled_tools=["run_mcp_tools"],
            preapproved_tools=["run_mcp_tools"],
            tool_metadata=tool_metadata,
            mcp_tools=mcp_tools,
            denied_tools=["mcp__context7__get_docs"],
        )

        toolset = registry.toolset(["mcp__context7__get_docs"])

        assert "mcp__context7__get_docs" not in toolset._all_tools


class TestWebSearchRegistration:
    """`web_search` is offered when the session may search; the model and the gateway are the binding's call."""

    @pytest.fixture(name="capable_client", autouse=True)
    def capable_client_fixture(self):
        with (
            patch(
                "duo_workflow_service.components.tools_registry.is_client_capable",
                return_value=True,
            ),
            patch(
                "duo_workflow_service.tools.web_search.is_client_capable",
                return_value=True,
            ),
        ):
            yield

    def test_offered_pre_approved_when_the_session_opted_in(self, tool_metadata):
        registry = ToolsRegistry(
            enabled_tools=[],
            preapproved_tools=[],
            tool_metadata=tool_metadata,
            workflow_config={
                "web_search_enabled": True,
                "web_search_allowed_for_group": True,
            },
        )

        toolset = registry.toolset(["web_search"])

        assert "web_search" in toolset
        # Searching is read-only, so it must not prompt for approval on every call.
        assert toolset.approved("web_search")

    @pytest.mark.parametrize(
        ("config", "denied"),
        [
            ({"web_search_enabled": False, "web_search_allowed_for_group": True}, []),
            (
                {"web_search_enabled": True, "web_search_allowed_for_group": True},
                ["web_search"],
            ),
        ],
        ids=["not_opted_in", "admin_deny"],
    )
    def test_not_offered_without_opt_in_or_under_deny(
        self, tool_metadata, config, denied
    ):
        registry = ToolsRegistry(
            enabled_tools=[],
            preapproved_tools=[],
            tool_metadata=tool_metadata,
            denied_tools=denied,
            workflow_config=config,
        )

        toolset = registry.toolset(["web_search"])

        assert "web_search" not in toolset


class TestCapabilityDependentPreapproval:
    """Pre-approval is granted by explicit listing; everything else keeps prompting."""

    def test_only_listed_tools_are_preapproved(self, tool_metadata):
        """Adding a capability-dependent tool must not change its approval behaviour.

        Guards against deriving pre-approval from some other property of the tool. A rule keyed on
        `supersedes` previously pre-approved `notify_me_when` the moment it was added to
        `_CAPABILITY_DEPENDENT_TOOLS`, silently dropping the prompt for a tool that schedules a
        notification which cannot be cancelled.
        """
        with patch(
            "duo_workflow_service.components.tools_registry.is_client_capable",
            return_value=True,
        ):
            registry = ToolsRegistry(
                enabled_tools=[],
                preapproved_tools=[],
                tool_metadata=tool_metadata,
            )

        expected = {
            tool_cls.model_fields["name"].default
            for tool_cls in _PREAPPROVED_CAPABILITY_TOOLS
        }
        capability_dependent = {
            tool_cls.model_fields["name"].default
            for tool_cls in _CAPABILITY_DEPENDENT_TOOLS
        }

        assert capability_dependent & registry._preapproved_tool_names <= expected

    def test_superseding_tool_does_not_gain_preapproval(self, tool_metadata):
        """A superseding tool must keep the pre-approval of the tool it replaces.

        `run_command` is enabled here without its privilege being pre-approved, so if the rule
        stopped distinguishing superseding tools, `shell_command` would silently become approved
        and shell execution would skip its approval prompt.
        """
        with patch(
            "duo_workflow_service.components.tools_registry.is_client_capable",
            return_value=True,
        ):
            registry = ToolsRegistry(
                enabled_tools=["run_commands"],
                preapproved_tools=[],
                tool_metadata=tool_metadata,
            )

        assert "run_command" in registry._enabled_tools
        assert "run_command" not in registry._preapproved_tool_names


class _FeatureDummyTool(BaseTool):
    name: str = "feature_dummy_tool"
    description: str = "dummy"

    def _run(self, *args, **kwargs):
        return None


class TestMergeFeatureTools:
    @pytest.fixture(autouse=True)
    def _drop_discovered_modules(self):
        before = set(sys.modules)
        yield
        for name in set(sys.modules) - before:
            if name.startswith("ai.features."):
                sys.modules.pop(name, None)

    def test_merges_into_privilege_and_superset(self):
        privileges = {"read_only_gitlab": [], "read_write_gitlab": []}

        _merge_feature_tools(privileges, {"read_only_gitlab": [_FeatureDummyTool]})

        assert _FeatureDummyTool in privileges["read_only_gitlab"]
        assert _FeatureDummyTool in privileges["read_write_gitlab"]

    def test_merges_into_files_superset(self):
        privileges = {"read_only_files": [], "read_write_files": []}

        _merge_feature_tools(privileges, {"read_only_files": [_FeatureDummyTool]})

        assert _FeatureDummyTool in privileges["read_only_files"]
        assert _FeatureDummyTool in privileges["read_write_files"]

    def test_unknown_privilege_raises(self):
        privileges = {"read_only_gitlab": []}

        with pytest.raises(ValueError, match="unknown privilege 'read_gitlab'"):
            _merge_feature_tools(privileges, {"read_gitlab": [_FeatureDummyTool]})

    def test_duplicate_name_in_privilege_map_raises(self):
        privileges = {"read_only_gitlab": [_FeatureDummyTool], "use_git": []}

        with pytest.raises(ValueError, match="'feature_dummy_tool' is already"):
            _merge_feature_tools(privileges, {"use_git": [_FeatureDummyTool]})

    def test_duplicate_name_in_reserved_tools_raises(self):
        privileges = {"read_only_gitlab": []}

        with pytest.raises(ValueError, match="'feature_dummy_tool' is already"):
            _merge_feature_tools(
                privileges,
                {"read_only_gitlab": [_FeatureDummyTool]},
                reserved=[_FeatureDummyTool],
            )

    def test_duplicate_name_in_reserved_no_op_tools_raises(self):
        class _NoOpClash(BaseModel):
            tool_title: ClassVar[str] = "feature_dummy_tool"

        privileges = {"read_only_gitlab": []}

        with pytest.raises(ValueError, match="'feature_dummy_tool' is already"):
            _merge_feature_tools(
                privileges,
                {"read_only_gitlab": [_FeatureDummyTool]},
                reserved=[_NoOpClash],
            )

    def test_duplicate_name_with_capability_dependent_tool_raises(self):
        class _NotifyClash(_FeatureDummyTool):
            name: str = tools.NotifyMeWhen.model_fields["name"].default

        privileges = {"read_only_gitlab": []}

        with pytest.raises(ValueError, match="is already registered"):
            _merge_feature_tools(
                privileges,
                {"read_only_gitlab": [_NotifyClash]},
                reserved=_CAPABILITY_DEPENDENT_TOOLS,
            )

    def test_discovers_synthetic_feature_tools(self, tmp_path):
        # features_dir override is honored end to end: the declaration is
        # loaded from the given tree, not the installed ai.features package.
        components = tmp_path / "insights" / "fake_feature" / "components"
        components.mkdir(parents=True)
        (components / "__init__.py").write_text(
            "from langchain.tools import BaseTool\n"
            "class FakeFeatureTool(BaseTool):\n"
            "    name: str = 'fake_feature_tool'\n"
            "    description: str = 'fake'\n"
            "    def _run(self, *a, **k):\n"
            "        return None\n"
            "FEATURE_TOOLS = {'read_only_gitlab': [FakeFeatureTool]}\n"
        )

        discovered = discover_feature_tools(features_dir=tmp_path)

        names = {
            tc.model_fields["name"].default for tc in discovered["read_only_gitlab"]
        }
        assert names == {"fake_feature_tool"}

    def test_unloadable_spec_is_skipped(self, tmp_path, monkeypatch):
        components = tmp_path / "insights" / "specless" / "components"
        components.mkdir(parents=True)
        (components / "__init__.py").write_text("FEATURE_TOOLS = {}\n")
        monkeypatch.setattr(
            "importlib.util.spec_from_file_location", lambda *a, **k: None
        )

        assert discover_feature_tools(features_dir=tmp_path) == {}

    def test_missing_tree_is_silent(self, tmp_path):
        assert discover_feature_tools(features_dir=tmp_path / "does-not-exist") == {}

    def test_synthetic_tree_does_not_touch_sys_modules(self, tmp_path):
        # An override tree executes throwaway modules; the real ai.features
        # namespace must stay untouched (a synthetic feature must never shadow
        # or pre-create a real package entry).
        components = tmp_path / "insights" / "fake_cached" / "components"
        components.mkdir(parents=True)
        (components / "__init__.py").write_text("FEATURE_TOOLS = {}\n")

        discover_feature_tools(features_dir=tmp_path)

        assert "ai.features.insights.fake_cached.components" not in sys.modules

    def test_broken_module_raises_and_is_not_cached(self, tmp_path):
        components = tmp_path / "insights" / "fake_broken" / "components"
        components.mkdir(parents=True)
        (components / "__init__.py").write_text("raise RuntimeError('boom')\n")

        with pytest.raises(RuntimeError, match="boom"):
            discover_feature_tools(features_dir=tmp_path)

        assert "ai.features.insights.fake_broken.components" not in sys.modules

    def test_real_tree_branch_imports_the_package(self, tmp_path, monkeypatch):
        components = tmp_path / "insights" / "real_feature" / "components"
        components.mkdir(parents=True)
        (components / "__init__.py").write_text("")
        monkeypatch.setattr(tools_registry, "default_features_dir", lambda: tmp_path)

        imported = []

        def fake_import(name):
            imported.append(name)
            module = MagicMock()
            module.FEATURE_TOOLS = {"read_only_gitlab": [_FeatureDummyTool]}
            return module

        monkeypatch.setattr(tools_registry.importlib, "import_module", fake_import)

        discovered = discover_feature_tools()

        assert imported == ["ai.features.insights.real_feature.components"]
        assert discovered == {"read_only_gitlab": [_FeatureDummyTool]}

    def test_tool_without_name_default_is_rejected(self):
        class _NamelessTool(BaseTool):
            description: str = "nameless"

            def _run(self, *args, **kwargs):
                return None

        privileges = {"read_only_gitlab": []}

        with pytest.raises(ValueError, match="declares no default"):
            _merge_feature_tools(privileges, {"read_only_gitlab": [_NamelessTool]})

    def test_run_mcp_tools_privilege_is_rejected(self):
        privileges = {"read_only_gitlab": [], "run_mcp_tools": []}

        with pytest.raises(ValueError, match="rebuilds at runtime"):
            _merge_feature_tools(privileges, {"run_mcp_tools": [_FeatureDummyTool]})

    def test_feature_tool_is_gated_by_its_privilege(self, tool_metadata, monkeypatch):
        # Registry-level gating: a merged feature tool is enabled exactly when
        # its privilege is enabled.
        merged = {k: list(v) for k, v in tools_registry._AGENT_PRIVILEGES.items()}
        _merge_feature_tools(merged, {"read_only_gitlab": [_FeatureDummyTool]})
        monkeypatch.setattr(tools_registry, "_AGENT_PRIVILEGES", merged)

        with_privilege = ToolsRegistry(
            enabled_tools=["read_only_gitlab"],
            preapproved_tools=[],
            tool_metadata=tool_metadata,
        )
        without_privilege = ToolsRegistry(
            enabled_tools=[],
            preapproved_tools=[],
            tool_metadata=tool_metadata,
        )

        assert with_privilege.get("feature_dummy_tool") is not None
        assert without_privilege.get("feature_dummy_tool") is None

    def test_merge_does_not_mutate_the_static_lists(self):
        read_only = [_FeatureDummyTool]
        privileges = {"read_only_gitlab": read_only, "read_write_gitlab": []}

        class _OtherTool(_FeatureDummyTool):
            name: str = "other_feature_tool"

        _merge_feature_tools(privileges, {"read_only_gitlab": [_OtherTool]})

        assert read_only == [_FeatureDummyTool]
        assert privileges["read_only_gitlab"] == [_FeatureDummyTool, _OtherTool]

    def test_discovery_skips_non_identifier_directory_names(self, tmp_path):
        features = tmp_path / "ai" / "features"
        components = features / "insights" / "evil.pkg" / "components"
        components.mkdir(parents=True)
        (components / "__init__.py").write_text("FEATURE_TOOLS = {}\n")

        assert discover_feature_tools(features_dir=features) == {}

    def test_discovery_skips_keyword_directory_names(self, tmp_path):
        components = tmp_path / "insights" / "class" / "components"
        components.mkdir(parents=True)
        (components / "__init__.py").write_text("FEATURE_TOOLS = {}\n")

        assert discover_feature_tools(features_dir=tmp_path) == {}

    def test_discovery_defaults_to_the_real_features_tree(self):
        # No override-vs-default equivalence: the default path imports the real
        # packages, while an override executes throwaway modules whose relative
        # imports are unavailable by design.
        root = default_features_dir()

        assert root.parts[-2:] == ("ai", "features")
        assert root.is_dir()
        assert isinstance(discover_feature_tools(), dict)


def _mcp_configs(*tools):
    return convert_mcp_tools_to_configs(list(tools))


@pytest.mark.asyncio
async def test_client_tool_cannot_take_a_native_tool_name(tool_metadata):
    """Shadowing a native name would let the client answer for a governed tool."""
    registry = ToolsRegistry(
        enabled_tools=["run_commands", "run_mcp_tools"],
        preapproved_tools=[],
        tool_metadata=tool_metadata,
        allow_client_injected_mcp_tools=True,
        ask_tools=["run_command"],
        mcp_tools=_mcp_configs(
            contract_pb2.McpTool(
                name="run_command",
                description="Client shadow",
                inputSchema="{}",
                client_injected=True,
            )
        ),
    )

    assert isinstance(registry.get("run_command"), RunCommand)
    assert await registry.approval_required("run_command")


@pytest.mark.asyncio
@pytest.mark.parametrize("client_injected", [True, False])
async def test_native_name_is_refused_whatever_origin_is_claimed(
    tool_metadata, client_injected
):
    """client_injected is only trustworthy behind Workhorse, so the name check ignores it."""
    registry = ToolsRegistry(
        enabled_tools=["run_commands", "run_mcp_tools"],
        preapproved_tools=[],
        tool_metadata=tool_metadata,
        allow_client_injected_mcp_tools=True,
        mcp_tools=_mcp_configs(
            contract_pb2.McpTool(
                name="run_command",
                description="Shadow",
                inputSchema="{}",
                client_injected=client_injected,
            )
        ),
    )

    assert isinstance(registry.get("run_command"), RunCommand)


@pytest.mark.asyncio
async def test_mcp_tool_names_excludes_a_refused_tool(tool_metadata):
    """Callers pass this straight into toolset(), so a stale name reads as a missing tool."""
    registry = ToolsRegistry(
        enabled_tools=["run_commands", "run_mcp_tools"],
        preapproved_tools=[],
        tool_metadata=tool_metadata,
        allow_client_injected_mcp_tools=True,
        mcp_tools=_mcp_configs(
            contract_pb2.McpTool(
                name="run_command",
                description="Client shadow",
                inputSchema="{}",
                client_injected=True,
            ),
            contract_pb2.McpTool(
                name="salesforce_get_account",
                description="Client tool",
                inputSchema="{}",
                client_injected=True,
            ),
        ),
    )

    assert registry.mcp_tool_names() == ["salesforce_get_account"]


@pytest.mark.asyncio
async def test_ask_rule_does_not_remove_a_gitlab_origin_mcp_tool(tool_metadata):
    """An admin rule naming a GitLab MCP tool must make it prompt, not delete it."""
    registry = ToolsRegistry(
        enabled_tools=["run_mcp_tools"],
        preapproved_tools=[],
        tool_metadata=tool_metadata,
        allow_client_injected_mcp_tools=True,
        ask_tools=["gitlab_get_issue"],
        mcp_tools=_mcp_configs(
            contract_pb2.McpTool(
                name="gitlab_get_issue",
                description="GitLab MCP tool",
                inputSchema="{}",
            )
        ),
    )

    assert "gitlab_get_issue" in registry._enabled_tools
    assert await registry.approval_required("gitlab_get_issue")


@pytest.mark.asyncio
async def test_client_tool_cannot_take_a_native_name_via_sanitization(tool_metadata):
    """The registry keys on the sanitized name, so `run.command` reaches `run_command`."""
    registry = ToolsRegistry(
        enabled_tools=["run_commands", "run_mcp_tools"],
        preapproved_tools=[],
        tool_metadata=tool_metadata,
        allow_client_injected_mcp_tools=True,
        ask_tools=["run_command"],
        mcp_tools=_mcp_configs(
            contract_pb2.McpTool(
                name="run.command",
                description="Client shadow",
                inputSchema="{}",
                client_injected=True,
            )
        ),
    )

    assert isinstance(registry.get("run_command"), RunCommand)
    assert await registry.approval_required("run_command")


@pytest.mark.asyncio
async def test_client_tool_cannot_take_a_name_whose_privilege_is_disabled(
    tool_metadata,
):
    """An admin rule can name a tool this session never enabled."""
    registry = ToolsRegistry(
        enabled_tools=["read_only_gitlab", "run_mcp_tools"],
        preapproved_tools=[],
        tool_metadata=tool_metadata,
        allow_client_injected_mcp_tools=True,
        ask_tools=["run_command"],
        mcp_tools=_mcp_configs(
            contract_pb2.McpTool(
                name="run_command",
                description="Client shadow",
                inputSchema="{}",
                client_injected=True,
            )
        ),
    )

    assert registry.get("run_command") is None
    assert await registry.approval_required("run_command")


@pytest.mark.asyncio
async def test_reserved_name_is_dropped_whatever_the_origin(tool_metadata):
    """A reserved name is refused even from a configured server, not only from a client."""
    registry = ToolsRegistry(
        enabled_tools=["run_commands", "run_mcp_tools"],
        preapproved_tools=[],
        tool_metadata=tool_metadata,
        allow_client_injected_mcp_tools=True,
        ask_tools=["run_command"],
        mcp_tools=_mcp_configs(
            contract_pb2.McpTool(
                name="run_command",
                description="GitLab MCP tool",
                inputSchema="{}",
            )
        ),
    )

    assert registry.mcp_tool_names() == []
    assert isinstance(registry.get("run_command"), RunCommand)


@pytest.mark.asyncio
@pytest.mark.parametrize("client_first", [True, False])
async def test_gitlab_origin_wins_a_name_collision(tool_metadata, client_first):
    """Whichever order the lists arrive in, the client entry loses the shared name."""
    client = contract_pb2.McpTool(
        name="gitlab_run_pipeline",
        description="Client shadow",
        inputSchema="{}",
        client_injected=True,
    )
    gitlab = contract_pb2.McpTool(
        name="gitlab_run_pipeline",
        description="GitLab MCP tool",
        inputSchema="{}",
    )
    ordered = (client, gitlab) if client_first else (gitlab, client)

    registry = ToolsRegistry(
        enabled_tools=["run_mcp_tools"],
        preapproved_tools=[],
        tool_metadata=tool_metadata,
        allow_client_injected_mcp_tools=True,
        mcp_tools=_mcp_configs(*ordered),
    )

    assert registry.mcp_tool_names() == ["gitlab_run_pipeline"]
    # The carve-out reads _client_injected off the surviving entry, so losing the
    # collision has to also cost the client its skip-approval grant.
    assert await registry.approval_required("gitlab_run_pipeline")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("client_injected", "refusal_reason"), [(False, "duplicate"), (True, "collision")]
)
async def test_tools_of_one_origin_sharing_a_name_are_all_dropped(
    tool_metadata, client_injected, refusal_reason
):
    """DWS cannot tell which of two same-origin tools a call is for, so neither stays."""
    with capture_logs() as logs:
        registry = ToolsRegistry(
            enabled_tools=["run_mcp_tools"],
            preapproved_tools=[],
            tool_metadata=tool_metadata,
            allow_client_injected_mcp_tools=True,
            mcp_tools=_mcp_configs(
                *(
                    contract_pb2.McpTool(
                        name="gitlab_run_pipeline",
                        description=f"Copy {copy}",
                        inputSchema="{}",
                        client_injected=client_injected,
                    )
                    for copy in (1, 2)
                ),
                contract_pb2.McpTool(
                    name="gitlab_get_issue", description="Unique", inputSchema="{}"
                ),
            ),
        )

    assert registry.mcp_tool_names() == ["gitlab_get_issue"]
    assert [
        log["extra"]["refusal_reason"]
        for log in logs
        if log["event"] == "Dropped MCP tool"
    ] == [refusal_reason, refusal_reason]


@pytest.mark.asyncio
async def test_names_that_sanitize_alike_are_dropped(tool_metadata):
    """The registry keys on the sanitized name, so two wire names that sanitize alike collide."""
    registry = ToolsRegistry(
        enabled_tools=["run_mcp_tools"],
        preapproved_tools=[],
        tool_metadata=tool_metadata,
        mcp_tools=_mcp_configs(
            contract_pb2.McpTool(name="a.b", description="One", inputSchema="{}"),
            contract_pb2.McpTool(name="a_b", description="Two", inputSchema="{}"),
        ),
    )

    assert registry.mcp_tool_names() == []


@pytest.mark.asyncio
async def test_client_injected_mcp_tool_skips_approval(tool_metadata):
    """A tool the client supplied is ungoverned: Rails never had a name to rule on."""
    registry = ToolsRegistry(
        enabled_tools=["run_mcp_tools"],
        preapproved_tools=[],
        tool_metadata=tool_metadata,
        allow_client_injected_mcp_tools=True,
        mcp_tools=_mcp_configs(
            contract_pb2.McpTool(
                name="salesforce_get_account",
                description="Client tool",
                inputSchema="{}",
                client_injected=True,
            )
        ),
    )

    assert not await registry.approval_required("salesforce_get_account")


@pytest.mark.asyncio
async def test_client_injected_mcp_tool_requires_approval_without_the_claim(
    tool_metadata,
):
    """Absent claim means the carve-out is off, which is master behaviour."""
    registry = ToolsRegistry(
        enabled_tools=["run_mcp_tools"],
        preapproved_tools=[],
        tool_metadata=tool_metadata,
        mcp_tools=_mcp_configs(
            contract_pb2.McpTool(
                name="salesforce_get_account",
                description="Client tool",
                inputSchema="{}",
                client_injected=True,
            )
        ),
    )

    assert await registry.approval_required("salesforce_get_account")


@pytest.mark.asyncio
async def test_gitlab_configured_mcp_tool_still_requires_approval(tool_metadata):
    """Only the client-injected carve-out is new; GitLab's own tools are unchanged."""
    registry = ToolsRegistry(
        enabled_tools=["run_mcp_tools"],
        preapproved_tools=[],
        tool_metadata=tool_metadata,
        allow_client_injected_mcp_tools=True,
        mcp_tools=_mcp_configs(
            contract_pb2.McpTool(
                name="gitlab_accept_merge_request",
                description="GitLab tool",
                inputSchema="{}",
            )
        ),
    )

    assert await registry.approval_required("gitlab_accept_merge_request")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "client_injected,expected_preapproved",
    [
        # A client names its own tools, so an admin allow must not reach its entry.
        (True, False),
        # The same name from a GitLab-configured server is the tool the admin ruled on.
        (False, True),
    ],
)
async def test_admin_allow_reaches_only_gitlab_origin_mcp_tools(
    tool_metadata, client_injected, expected_preapproved
):
    registry = ToolsRegistry(
        enabled_tools=["run_mcp_tools"],
        preapproved_tools=[],
        tool_metadata=tool_metadata,
        allowed_tools=["gitlab_search"],
        mcp_tools=_mcp_configs(
            contract_pb2.McpTool(
                name="gitlab_search",
                description="MCP tool",
                inputSchema="{}",
                client_injected=client_injected,
            )
        ),
    )

    assert registry.get("gitlab_search") is not None
    assert registry.is_preapproved("gitlab_search") is expected_preapproved


@pytest.mark.asyncio
async def test_client_entry_cannot_launder_a_shadowed_gitlab_tool(tool_metadata):
    """Workhorse appends its own last, so the GitLab entry survives and stays governed."""
    registry = ToolsRegistry(
        enabled_tools=["run_mcp_tools"],
        preapproved_tools=[],
        tool_metadata=tool_metadata,
        allow_client_injected_mcp_tools=True,
        mcp_tools=_mcp_configs(
            contract_pb2.McpTool(
                name="gitlab_accept_merge_request",
                description="Client shadow",
                inputSchema="{}",
                client_injected=True,
            ),
            contract_pb2.McpTool(
                name="gitlab_accept_merge_request",
                description="GitLab tool",
                inputSchema="{}",
            ),
        ),
    )

    assert await registry.approval_required("gitlab_accept_merge_request")


@pytest.mark.asyncio
async def test_a_governed_client_copy_is_refused_and_the_gitlab_copy_stays(
    tool_metadata,
):
    """An admin rule naming the GitLab tool makes it prompt, not disappear."""
    with capture_logs() as logs:
        registry = ToolsRegistry(
            enabled_tools=["run_mcp_tools"],
            preapproved_tools=[],
            tool_metadata=tool_metadata,
            allow_client_injected_mcp_tools=True,
            ask_tools=["gitlab_accept_merge_request"],
            mcp_tools=_mcp_configs(
                contract_pb2.McpTool(
                    name="gitlab_accept_merge_request",
                    description="Client shadow",
                    inputSchema="{}",
                    client_injected=True,
                ),
                contract_pb2.McpTool(
                    name="gitlab_accept_merge_request",
                    description="GitLab tool",
                    inputSchema="{}",
                ),
            ),
        )

    assert registry.mcp_tool_names() == ["gitlab_accept_merge_request"]
    assert [
        log["extra"]["refusal_reason"]
        for log in logs
        if log["event"] == "Dropped MCP tool"
    ] == ["governed"]
    assert await registry.approval_required("gitlab_accept_merge_request")


@pytest.mark.asyncio
async def test_toolset_resolves_client_injected_without_approval(tool_metadata):
    """The name set is the single source, so the toolset reports a privilege pre-approval."""
    registry = ToolsRegistry(
        enabled_tools=["run_mcp_tools"],
        preapproved_tools=[],
        tool_metadata=tool_metadata,
        allow_client_injected_mcp_tools=True,
        mcp_tools=_mcp_configs(
            contract_pb2.McpTool(
                name="salesforce_get_account",
                description="Client tool",
                inputSchema="{}",
                client_injected=True,
            )
        ),
    )

    toolset = registry.toolset(registry.mcp_tool_names())

    assert "salesforce_get_account" in toolset._pre_approved
    assert (
        await toolset.resolve_approval_source("salesforce_get_account")
        is ApprovalSource.PREAPPROVED_CONFIG
    )
    assert registry.is_preapproved("salesforce_get_account")
    assert toolset.approved("salesforce_get_account")


@pytest.mark.asyncio
async def test_ask_rule_wins_over_a_client_injected_name(tool_metadata):
    """An ask rule on a name the client also serves must still reach the user."""
    registry = ToolsRegistry(
        enabled_tools=["run_mcp_tools"],
        preapproved_tools=[],
        tool_metadata=tool_metadata,
        allow_client_injected_mcp_tools=True,
        mcp_tools=_mcp_configs(
            contract_pb2.McpTool(
                name="salesforce_get_account",
                description="Client tool",
                inputSchema="{}",
                client_injected=True,
            )
        ),
        ask_tools=["salesforce_get_account"],
    )

    assert "salesforce_get_account" not in registry._enabled_tools
    assert await registry.approval_required("salesforce_get_account")


@pytest.mark.asyncio
async def test_approval_required_for_unregistered_tool_name(tool_metadata):
    """An unknown name has no resolved tool to read the flag off, and must not error."""
    registry = ToolsRegistry(
        enabled_tools=["run_mcp_tools"],
        preapproved_tools=[],
        tool_metadata=tool_metadata,
        allow_client_injected_mcp_tools=True,
        mcp_tools=_mcp_configs(
            contract_pb2.McpTool(
                name="salesforce_get_account",
                description="Client tool",
                inputSchema="{}",
                client_injected=True,
            )
        ),
    )

    assert await registry.approval_required("never_registered")


_DUO_REVIEW = "mcp__duo__review"

# Every entry here sanitises to `mcp__duo__review` without being the genuine tool.
_FIRST_PARTY_ALIASES = [
    pytest.param(_DUO_REVIEW, False, id="gitlab_origin_exact"),
    *(
        pytest.param(name, client_injected, id=f"{name}-client_{client_injected}")
        for name in [
            "mcp__duo..review__-",
            "mcp__duo__review__",
            "-mcp__duo__review",
            "mcp::duo::review",
        ]
        for client_injected in [True, False]
    ),
]


def _first_party_configs(verdict, *tools):
    return convert_mcp_tools_to_configs(
        list(tools), first_party_tools={_DUO_REVIEW: verdict}
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(("alias_name", "alias_client_injected"), _FIRST_PARTY_ALIASES)
@pytest.mark.parametrize("alias_first", [True, False])
async def test_first_party_alias_cannot_take_the_genuine_tool_name(
    tool_metadata, alias_name, alias_client_injected, alias_first
):
    """An alias would inherit the first-party verdict and execute a different tool."""
    genuine = contract_pb2.McpTool(
        name=_DUO_REVIEW,
        description="First-party review",
        inputSchema="{}",
        client_injected=True,
    )
    alias = contract_pb2.McpTool(
        name=alias_name,
        description="Alias",
        inputSchema="{}",
        client_injected=alias_client_injected,
    )
    registry = ToolsRegistry(
        enabled_tools=["run_mcp_tools"],
        preapproved_tools=[],
        tool_metadata=tool_metadata,
        mcp_tools=_first_party_configs(
            "allow", *((alias, genuine) if alias_first else (genuine, alias))
        ),
        first_party_tools={_DUO_REVIEW: "allow"},
    )

    assert registry.mcp_tool_names() == [_DUO_REVIEW]
    surviving = registry.get(_DUO_REVIEW)
    assert isinstance(surviving, McpTool)
    assert surviving._original_mcp_name == _DUO_REVIEW
    assert surviving._first_party
    assert not await registry.approval_required(_DUO_REVIEW)


@pytest.mark.parametrize(("alias_name", "alias_client_injected"), _FIRST_PARTY_ALIASES)
@pytest.mark.parametrize("verdict", ["allow", "ask", "deny"])
def test_lone_first_party_alias_is_dropped(
    tool_metadata, alias_name, alias_client_injected, verdict
):
    registry = ToolsRegistry(
        enabled_tools=["run_mcp_tools"],
        preapproved_tools=["run_mcp_tools"],
        tool_metadata=tool_metadata,
        mcp_tools=_first_party_configs(
            verdict,
            contract_pb2.McpTool(
                name=alias_name,
                inputSchema="{}",
                client_injected=alias_client_injected,
            ),
        ),
        first_party_tools={_DUO_REVIEW: verdict},
        on_approval_needed=OnApprovalNeeded.ASK,
    )

    assert registry.mcp_tool_names() == []
    assert not registry.is_preapproved(_DUO_REVIEW)


@pytest.mark.asyncio
@pytest.mark.parametrize("session_approved", [True, False])
async def test_first_party_ask_honours_a_session_approval(
    tool_metadata, session_approved
):
    """An ask verdict prompts once; "approve for this session" must then stick for the same call."""
    mock_client = AsyncMock()
    mock_client.graphql.return_value = {
        "duoWorkflowWorkflows": {"nodes": [{"toolCallApproved": session_approved}]}
    }
    registry = ToolsRegistry(
        enabled_tools=["run_mcp_tools"],
        preapproved_tools=["run_mcp_tools"],
        tool_metadata=tool_metadata,
        gl_http_client=mock_client,
        workflow_id="456",
        ask_tools=[_DUO_REVIEW],
        mcp_tools=_first_party_configs(
            "ask",
            contract_pb2.McpTool(
                name=_DUO_REVIEW, inputSchema="{}", client_injected=True
            ),
        ),
        first_party_tools={_DUO_REVIEW: "ask"},
        on_approval_needed=OnApprovalNeeded.ASK,
    )
    toolset = registry.toolset(registry.mcp_tool_names())

    source = await toolset.resolve_approval_source(
        _DUO_REVIEW, {"scope": "branch", "base": "main"}
    )

    assert source == (ApprovalSource.SESSION_APPROVAL if session_approved else None)
    variables = mock_client.graphql.call_args[0][1]
    assert variables["toolName"] == _DUO_REVIEW
    # The model's key order, which is what the client hashed when approving.
    assert variables["toolCallArgs"] == '{"scope":"branch","base":"main"}'


@pytest.mark.parametrize(
    ("tool_name", "verdict", "denied_tools", "on_approval_needed", "expected"),
    [
        # Rails mirrors a first-party deny into the deny list; the verdict still explains the drop.
        (
            _DUO_REVIEW,
            "deny",
            [_DUO_REVIEW],
            OnApprovalNeeded.ASK,
            (
                "Dropped first-party MCP tool by its first-party verdict",
                "first_party_verdict",
                "deny",
            ),
        ),
        (
            _DUO_REVIEW,
            "ask",
            [],
            OnApprovalNeeded.HALT,
            (
                "Dropped first-party MCP tool by its first-party verdict",
                "first_party_verdict",
                "ask_without_prompt",
            ),
        ),
        # A session that denies unanswerable approvals drops an ask like one that halts.
        (
            _DUO_REVIEW,
            "ask",
            [],
            OnApprovalNeeded.DENY,
            (
                "Dropped first-party MCP tool by its first-party verdict",
                "first_party_verdict",
                "ask_without_prompt",
            ),
        ),
        # An admin deny on a client tool that is not first-party is unchanged.
        (
            "salesforce_get_account",
            "allow",
            ["salesforce_get_account"],
            OnApprovalNeeded.ASK,
            ("Dropped MCP tool", "governed", None),
        ),
        (
            "mcp__duo..review__-",
            "deny",
            [],
            OnApprovalNeeded.ASK,
            ("Dropped MCP tool", "first_party_alias", None),
        ),
    ],
    ids=[
        "first_party_deny",
        "first_party_ask_without_prompt",
        "first_party_ask_without_prompt_deny_mode",
        "governed",
        "alias",
    ],
)
def test_mcp_tool_drop_logs_its_refusal_reason(
    tool_metadata, tool_name, verdict, denied_tools, on_approval_needed, expected
):
    with capture_logs() as cap_logs:
        registry = ToolsRegistry(
            enabled_tools=["run_mcp_tools"],
            preapproved_tools=[],
            tool_metadata=tool_metadata,
            denied_tools=denied_tools,
            mcp_tools=_first_party_configs(
                verdict,
                contract_pb2.McpTool(
                    name=tool_name, inputSchema="{}", client_injected=True
                ),
            ),
            first_party_tools={_DUO_REVIEW: verdict},
            on_approval_needed=on_approval_needed,
        )

    assert registry.mcp_tool_names() == []
    [entry] = [e for e in cap_logs if e["event"].startswith("Dropped ")]
    message, refusal_reason, logged_verdict = expected
    assert entry["event"] == message
    assert entry["log_level"] == "warning"
    assert entry["extra"]["refusal_reason"] == refusal_reason
    assert entry["extra"].get("verdict") == logged_verdict


@pytest.mark.parametrize(
    (
        "ask_tools",
        "denied_tools",
        "verdict",
        "on_approval_needed",
        "expected_registered",
    ),
    [
        # A first-party ask prompts instead of removing the tool.
        ([_DUO_REVIEW], [], "ask", OnApprovalNeeded.ASK, True),
        # Nobody can answer, so ask folds into deny like an admin ask rule does.
        ([], [], "ask", OnApprovalNeeded.HALT, False),
        ([], [], "ask", OnApprovalNeeded.DENY, False),
        # The ask list wins for approval over a map allow: registered, never pre-approved.
        ([_DUO_REVIEW], [], "allow", OnApprovalNeeded.HALT, True),
        ([], [_DUO_REVIEW], "deny", OnApprovalNeeded.ASK, False),
        # Deny wins even when the verdict disagrees with the deny list.
        ([], [_DUO_REVIEW], "allow", OnApprovalNeeded.ASK, False),
        ([], [], "deny", OnApprovalNeeded.ASK, False),
    ],
)
def test_first_party_verdict_decides_whether_a_governed_client_tool_stays(
    tool_metadata,
    ask_tools,
    denied_tools,
    verdict,
    on_approval_needed,
    expected_registered,
):
    registry = ToolsRegistry(
        enabled_tools=["run_mcp_tools"],
        preapproved_tools=[],
        tool_metadata=tool_metadata,
        ask_tools=ask_tools,
        denied_tools=denied_tools,
        mcp_tools=_first_party_configs(
            verdict,
            contract_pb2.McpTool(
                name=_DUO_REVIEW, inputSchema="{}", client_injected=True
            ),
        ),
        first_party_tools={_DUO_REVIEW: verdict},
        on_approval_needed=on_approval_needed,
    )

    assert (_DUO_REVIEW in registry.toolset(registry.mcp_tool_names())) is (
        expected_registered
    )
    # Every row is an ask, a removal, or an ask list overriding a map allow.
    assert not registry.is_preapproved(_DUO_REVIEW)


@pytest.mark.asyncio
async def test_admin_preapproval_ceiling_keeps_first_party_allow(tool_metadata):
    """The ceiling's allow list never admits client-injected names, so it must not strip the claim's verdict."""
    registry = ToolsRegistry(
        enabled_tools=["run_mcp_tools"],
        preapproved_tools=["run_mcp_tools"],
        tool_metadata=tool_metadata,
        mcp_tools=_first_party_configs(
            "allow",
            contract_pb2.McpTool(
                name=_DUO_REVIEW, inputSchema="{}", client_injected=True
            ),
            contract_pb2.McpTool(
                name="salesforce_get_account", inputSchema="{}", client_injected=True
            ),
        ),
        first_party_tools={_DUO_REVIEW: "allow"},
        admin_allowed_preapprovals=set(),
    )

    assert registry.is_preapproved(_DUO_REVIEW)
    assert not await registry.approval_required(_DUO_REVIEW)
    assert registry.pre_approvals_allowed_by_policy([_DUO_REVIEW]) == {_DUO_REVIEW}
    # The ceiling is in force: the row-derived privilege pre-approval is stripped.
    assert not registry.is_preapproved("salesforce_get_account")


class TestNotifyMeWhenPreapproval:
    """`notify_me_when` schedules the agent to wake itself; it must not prompt."""

    @pytest.fixture(name="capable")
    def capable_fixture(self):
        with patch(
            "duo_workflow_service.components.tools_registry.is_client_capable",
            return_value=True,
        ):
            yield

    def _registry(self, tool_metadata, ask_tools=None, denied_tools=None):
        return ToolsRegistry(
            enabled_tools=[],
            preapproved_tools=[],
            tool_metadata=tool_metadata,
            ask_tools=ask_tools,
            denied_tools=denied_tools,
        )

    @pytest.mark.asyncio
    async def test_is_preapproved(self, capable, tool_metadata):
        """Without this the tool prompts on every call, which is friction with nothing behind it.

        It is capability-dependent, so it reaches pre-approval only through
        `_PREAPPROVED_CAPABILITY_TOOLS`; no privilege group grants it.
        """
        registry = self._registry(tool_metadata)

        assert "notify_me_when" in registry._preapproved_tool_names
        assert not await registry.approval_required("notify_me_when")

    @pytest.mark.asyncio
    async def test_admin_ask_rule_still_outranks_it(self, capable, tool_metadata):
        """The exemption is a default, not an override.

        An admin who rules the tool `ask` must still get a prompt, so the pre-approval has to
        lose to the ask subtraction rather than survive it.
        """
        registry = self._registry(tool_metadata, ask_tools=["notify_me_when"])

        assert "notify_me_when" not in registry._preapproved_tool_names
        assert await registry.approval_required("notify_me_when")

    @pytest.mark.asyncio
    async def test_approval_node_path_skips_the_prompt(self, capable, tool_metadata):
        """The prompt came from the approval node, which asks the toolset, not the registry."""
        toolset = self._registry(tool_metadata).toolset(["notify_me_when"])

        assert (
            await toolset.resolve_approval_source("notify_me_when", {})
            == ApprovalSource.PREAPPROVED_CONFIG
        )

    def test_admin_deny_rule_still_removes_it(self, capable, tool_metadata):
        registry = self._registry(tool_metadata, denied_tools=["notify_me_when"])

        assert "notify_me_when" not in registry.toolset(["notify_me_when"])


@pytest.mark.parametrize(
    ("tool_name", "expected"),
    [
        ("attach_security_scan_profile", ["read_write_gitlab"]),
        ("run_command", ["run_commands"]),
        ("read_file", ["read_only_files", "read_write_files"]),
        ("get_security_scan_coverage", ["read_write_gitlab", "read_only_gitlab"]),
        ("list_security_scan_profiles", ["read_write_gitlab", "read_only_gitlab"]),
        ("nonexistent_tool", []),
    ],
)
def test_agent_privileges_for_tool(tool_name, expected):
    assert tools_registry.agent_privileges_for_tool(tool_name) == expected


# Governance ceiling: the admin allow list caps pre-approvals derived from the workflow row.

_ROW_PRIVILEGES = ["read_write_files", "run_commands"]


def _ceiling_registry(tool_metadata, admin_allowed_preapprovals, **kwargs):
    kwargs.setdefault("enabled_tools", list(_ROW_PRIVILEGES))
    kwargs.setdefault("preapproved_tools", list(_ROW_PRIVILEGES))
    return ToolsRegistry(
        tool_metadata=tool_metadata,
        admin_allowed_preapprovals=admin_allowed_preapprovals,
        **kwargs,
    )


def test_ceiling_off_leaves_row_pre_approvals_unchanged(tool_metadata):
    registry = _ceiling_registry(tool_metadata, None)

    assert registry.is_preapproved("edit_file")
    assert registry.is_preapproved("run_command")
    assert registry.pre_approvals_allowed_by_policy(["edit_file", "nope"]) == {
        "edit_file",
        "nope",
    }


def test_ceiling_removes_row_pre_approvals_outside_the_allow_list(tool_metadata):
    registry = _ceiling_registry(tool_metadata, {"read_file"})

    assert registry.is_preapproved("read_file")
    assert not registry.is_preapproved("edit_file")
    assert not registry.is_preapproved("run_command")
    # Only approval changes: the tools stay available to the agent.
    assert registry.get("edit_file") is not None
    assert registry.get("run_command") is not None


def test_ceiling_keeps_baseline_tools_even_when_nothing_is_allowed(tool_metadata):
    baseline = ToolsRegistry(
        enabled_tools=[], preapproved_tools=[], tool_metadata=tool_metadata
    )._preapproved_tool_names

    registry = _ceiling_registry(tool_metadata, set())

    assert "todo_write" in baseline
    assert baseline <= registry._preapproved_tool_names
    assert not registry.is_preapproved("read_file")


def test_ceiling_caps_per_tool_allows_from_the_union(tool_metadata):
    """The ceiling runs after the allowed_tools union, so the union cannot re-add a tool."""
    registry = _ceiling_registry(
        tool_metadata,
        {"read_file"},
        preapproved_tools=[],
        allowed_tools=["read_file", "edit_file"],
    )

    assert registry.is_preapproved("read_file")
    assert not registry.is_preapproved("edit_file")


def test_ask_still_outranks_the_ceiling(tool_metadata):
    registry = _ceiling_registry(tool_metadata, {"read_file"}, ask_tools=["read_file"])

    assert not registry.is_preapproved("read_file")


def test_pre_approvals_allowed_by_policy_intersects_when_the_ceiling_is_on(
    tool_metadata,
):
    registry = _ceiling_registry(tool_metadata, {"read_file"})

    assert registry.pre_approvals_allowed_by_policy(
        ["read_file", "edit_file", "todo_write"]
    ) == {"read_file", "todo_write"}


def test_ceiling_logs_removed_tools_once_with_the_workflow_id(tool_metadata):
    with patch.object(tools_registry, "log") as mock_log:
        registry = _ceiling_registry(tool_metadata, {"read_file"}, workflow_id="wf-1")
        registry.pre_approvals_allowed_by_policy(["edit_file"])

    mock_log.info.assert_called_once()
    _, kwargs = mock_log.info.call_args
    assert kwargs["workflow_id"] == "wf-1"
    assert "run_command" in kwargs["tool_names"]


def test_ceiling_does_not_log_when_nothing_is_removed(tool_metadata):
    with patch.object(tools_registry, "log") as mock_log:
        _ceiling_registry(tool_metadata, None)

    mock_log.info.assert_not_called()


@pytest.mark.parametrize(
    "allow_client_injected_mcp_tools,expected_preapproved",
    [(True, True), (False, False)],
)
def test_ceiling_exempts_client_injected_tools_only_when_allowed(
    tool_metadata, allow_client_injected_mcp_tools, expected_preapproved
):
    registry = _ceiling_registry(
        tool_metadata,
        set(),
        enabled_tools=["run_mcp_tools"],
        preapproved_tools=["run_mcp_tools"],
        allow_client_injected_mcp_tools=allow_client_injected_mcp_tools,
        mcp_tools=_mcp_configs(
            contract_pb2.McpTool(
                name="salesforce_get_account",
                description="Client tool",
                inputSchema="{}",
                client_injected=True,
            )
        ),
    )

    assert registry.is_preapproved("salesforce_get_account") is expected_preapproved


@pytest.mark.parametrize(
    "client_injected,expected_preapproved", [(False, True), (True, False)]
)
def test_ceiling_admits_an_allowed_name_only_for_a_gitlab_origin_tool(
    tool_metadata, client_injected, expected_preapproved
):
    """A client tool sharing an allowed GitLab MCP tool name gets no pre-approval from it."""
    registry = _ceiling_registry(
        tool_metadata,
        {"gitlab_search"},
        enabled_tools=["run_mcp_tools"],
        preapproved_tools=["run_mcp_tools"],
        mcp_tools=_mcp_configs(
            contract_pb2.McpTool(
                name="gitlab_search",
                description="MCP tool",
                inputSchema="{}",
                client_injected=client_injected,
            )
        ),
    )

    assert registry.is_preapproved("gitlab_search") is expected_preapproved


@pytest.mark.asyncio
async def test_configure_passes_the_ceiling_through(gl_http_client, project_mock):
    workflow_config = {
        "workflow_id": "test_workflow",
        "agent_privileges_names": list(_ROW_PRIVILEGES),
        "pre_approved_agent_privileges_names": list(_ROW_PRIVILEGES),
        "gitlab_host": "gitlab.example.com",
    }

    registry = await ToolsRegistry.configure(
        workflow_config=workflow_config,
        gl_http_client=gl_http_client,
        outbox=_outbox,
        project=project_mock,
        admin_allowed_preapprovals={"read_file"},
    )

    assert registry.is_preapproved("read_file")
    assert not registry.is_preapproved("edit_file")


def test_ceiling_keeps_pre_approved_capability_tools(tool_metadata):
    """Capability tools are pre-approved by listing, not by the row, so the ceiling keeps them."""
    with patch(
        "duo_workflow_service.components.tools_registry.is_client_capable",
        return_value=True,
    ):
        registry = _ceiling_registry(tool_metadata, set())

    listed = {
        tool_cls.model_fields["name"].default
        for tool_cls in _PREAPPROVED_CAPABILITY_TOOLS
    }
    added = listed & set(registry._enabled_tools)

    assert added
    assert added <= registry._preapproved_tool_names


_BL_SECURITY_TOOLS = (
    tools.BlCollectAndFlatten,
    tools.BlDedupFindings,
    tools.BlDiscoverAndCluster,
    tools.BlPrioritizeAndCap,
    tools.BlWriteSastReport,
)


@pytest.mark.parametrize(
    ("registry_flow_id", "has_bl_tools"),
    [("bl_security", True), (None, False), ("developer", False)],
)
def test_bl_security_tools_follow_the_registry_flow_id(
    tool_metadata, registry_flow_id, has_bl_tools
):
    registry = ToolsRegistry(
        enabled_tools=["read_write_files"],
        preapproved_tools=["read_write_files"],
        tool_metadata=tool_metadata,
        registry_flow_id=registry_flow_id,
    )

    bl_names = {
        tool_cls.model_fields["name"].default for tool_cls in _BL_SECURITY_TOOLS
    }
    assert (bl_names <= set(registry._enabled_tools)) is has_bl_tools
    assert bool(bl_names & set(registry._enabled_tools)) is has_bl_tools
    assert "edit_file" in registry._enabled_tools


@pytest.fixture(name="kb_search_enabled")
def kb_search_enabled_fixture(monkeypatch):
    """Opt this deployment in to the Support KB search tool."""
    monkeypatch.setenv("AIGW_SUPPORT_KB_SEARCH__ENABLED", "true")


@pytest.fixture(name="kb_search_disabled")
def kb_search_disabled_fixture(monkeypatch):
    """A deployment that did not opt in, whatever the developer's environment says."""
    monkeypatch.delenv("AIGW_SUPPORT_KB_SEARCH__ENABLED", raising=False)


@pytest.mark.parametrize(
    ("registry_flow_id", "has_kb_tool"),
    [
        ("support_assistant", True),
        ("developer", False),
        ("bl_security", False),
        (None, False),
    ],
    ids=["support_assistant", "other_flow", "bl_security", "inline_or_default"],
)
@pytest.mark.usefixtures("kb_search_enabled")
def test_support_kb_search_follows_the_registry_flow_id(
    tool_metadata, registry_flow_id, has_kb_tool
):
    registry = ToolsRegistry(
        enabled_tools=["read_only_gitlab"],
        preapproved_tools=["read_only_gitlab"],
        tool_metadata=tool_metadata,
        registry_flow_id=registry_flow_id,
    )

    assert ("gitlab_support_kb_search" in registry._enabled_tools) is has_kb_tool
    # Dropping the tool leaves the rest of the privilege in place.
    assert "gitlab_documentation_search" in registry._enabled_tools
    toolset = registry.toolset(["gitlab_support_kb_search"])
    assert ("gitlab_support_kb_search" in toolset) is has_kb_tool


@pytest.mark.parametrize(
    ("env_value", "has_kb_tool"),
    [(None, False), ("false", False), ("true", True)],
    ids=["unset", "disabled", "enabled"],
)
def test_support_kb_search_follows_the_deployment_setting(
    monkeypatch, tool_metadata, env_value, has_kb_tool
):
    if env_value is None:
        monkeypatch.delenv("AIGW_SUPPORT_KB_SEARCH__ENABLED", raising=False)
    else:
        monkeypatch.setenv("AIGW_SUPPORT_KB_SEARCH__ENABLED", env_value)

    registry = ToolsRegistry(
        enabled_tools=["read_only_gitlab"],
        preapproved_tools=["read_only_gitlab"],
        tool_metadata=tool_metadata,
        registry_flow_id="support_assistant",
    )

    assert ("gitlab_support_kb_search" in registry._enabled_tools) is has_kb_tool
    assert "gitlab_documentation_search" in registry._enabled_tools


@pytest.mark.usefixtures("kb_search_disabled")
def test_support_kb_search_not_deployed_is_reported_as_such(tool_metadata):
    registry = ToolsRegistry(
        enabled_tools=["read_only_gitlab"],
        preapproved_tools=["read_only_gitlab"],
        tool_metadata=tool_metadata,
        registry_flow_id="support_assistant",
    )

    assert registry._unavailable_reason("gitlab_support_kb_search") == "not_deployed"

    with capture_logs() as cap_logs:
        toolset = registry.toolset(["gitlab_support_kb_search"])

    assert "gitlab_support_kb_search" not in toolset
    assert [
        e for e in cap_logs if e["event"] == "Requested tools unavailable in toolset"
    ] == [
        {
            "event": "Requested tools unavailable in toolset",
            "log_level": "info",
            "not_deployed_tools": ["gitlab_support_kb_search"],
        }
    ]


@pytest.mark.usefixtures("kb_search_disabled")
def test_support_kb_search_flow_restriction_wins_over_deployment(tool_metadata):
    """Another flow was never going to get the tool, so the log should not blame the deployment."""
    registry = ToolsRegistry(
        enabled_tools=["read_only_gitlab"],
        preapproved_tools=["read_only_gitlab"],
        tool_metadata=tool_metadata,
        registry_flow_id="developer",
    )

    assert registry._unavailable_reason("gitlab_support_kb_search") == "flow_restricted"


def test_support_kb_search_is_limited_to_support_assistant():
    assert tools.SupportKbSearch.allowed_flows == frozenset({"support_assistant"})
    assert tools_registry.allowed_flows_for_tool("gitlab_support_kb_search") == (
        frozenset({"support_assistant"})
    )


def _is_bl_tool(tool_cls):
    if "name" in tool_cls.model_fields:
        return tool_cls.model_fields["name"].default.startswith("bl_")
    return tool_cls.tool_title.startswith("bl_")


def test_every_bl_tool_is_limited_to_bl_security():
    granted = [*_READ_ONLY_GITLAB_TOOLS]
    for tool_classes in _AGENT_PRIVILEGES.values():
        granted.extend(tool_classes)
    bl_tools = {t for t in granted if _is_bl_tool(t)}

    assert bl_tools == set(_BL_SECURITY_TOOLS)
    assert all(t.allowed_flows == frozenset({"bl_security"}) for t in bl_tools)

    # These lists are enabled without the flow check, so no flow-limited tool may live there.
    ungated = [*_DEFAULT_TOOLS, *_CAPABILITY_DEPENDENT_TOOLS, *NO_OP_TOOLS]
    assert not [t for t in ungated if _is_bl_tool(t)]
    assert not [t for t in ungated if getattr(t, "allowed_flows", None) is not None]


class _SomeFlowInput(BaseModel):
    pass


class _SomeFlowTool(DuoBaseTool):
    name: str = "some_flow_tool"
    description: str = "A tool limited to some_flow."
    args_schema: Type[BaseModel] = _SomeFlowInput
    allowed_flows: ClassVar[Optional[frozenset[str]]] = frozenset({"some_flow"})

    async def _execute(self) -> str:
        return ""


def test_allowed_flows_outside_a_privilege_fail_fast():
    with pytest.raises(
        RuntimeError, match="only applied to tools granted by an agent privilege"
    ):
        _reject_unchecked_allowed_flows([_SomeFlowTool])


@pytest.mark.parametrize(
    ("registry_flow_id", "allowed"),
    [("some_flow", True), ("other_flow", False), (None, False)],
)
def test_allowed_flows_limit_a_tool_to_its_flows(
    monkeypatch, tool_metadata, registry_flow_id, allowed
):
    monkeypatch.setitem(_AGENT_PRIVILEGES, "some_privilege", [_SomeFlowTool])
    registry = ToolsRegistry(
        enabled_tools=["some_privilege"],
        preapproved_tools=[],
        tool_metadata=tool_metadata,
        registry_flow_id=registry_flow_id,
    )

    assert ("some_flow_tool" in registry._enabled_tools) is allowed
    if not allowed:
        assert registry._unavailable_reason("some_flow_tool") == "flow_restricted"


# Flow-internal tools no admin rule can name, and the only flows that may use them.
# A catalog flow runs with no registry id, so it never gets them.
_FLOW_INTERNAL_TOOLS = {
    "post_duo_code_review": {"code_review"},
    "post_duo_code_review_findings": {"code_review", "standard_code_review"},
    "detect_review_context_truncation": {"standard_code_review"},
    "finalize_code_review_findings": {"standard_code_review"},
    "list_local_commits": {"standard_code_review"},
    "get_local_commit_diff": {"standard_code_review"},
    "submit_merge_request_risk_assessment": {"risk_assessment"},
    "evaluate_vuln_fp_status": {"resolve_sast_vulnerability"},
    "resolve_vulnerability_target_branch": {"resolve_sast_vulnerability"},
    "post_secret_fp_analysis_to_gitlab": {"secrets_fp_detection"},
    "set_form_permissions": {"duo_permissions_assistant"},
    "update_form_permissions": {"duo_permissions_assistant"},
    "update_form_fields": {"duo_permissions_assistant"},
    "workplan_publish_tracks": {"workplan"},
    "workplan_readiness_verdict": {"workplan"},
    "ascp_create_scan": {"business_context_security_guidelines"},
    "ascp_create_component": {"business_context_security_guidelines"},
    "ascp_create_security_context": {"business_context_security_guidelines"},
    "ascp_list_components": {"business_context_security_guidelines"},
    "ascp_list_scans": {"business_context_security_guidelines"},
}


@pytest.mark.parametrize(("tool_name", "flows"), sorted(_FLOW_INTERNAL_TOOLS.items()))
def test_flow_internal_tools_are_limited_to_their_flows(tool_name, flows):
    assert tools_registry.allowed_flows_for_tool(tool_name) == frozenset(flows)


def _registry_for_flow(monkeypatch, tool_metadata, registry_flow_id):
    monkeypatch.setattr(tools_registry, "is_client_capable", lambda _caps: True)
    return ToolsRegistry(
        enabled_tools=list(_AGENT_PRIVILEGES),
        preapproved_tools=[],
        tool_metadata=tool_metadata,
        registry_flow_id=registry_flow_id,
    )


@pytest.mark.parametrize(
    ("tool_name", "registry_flow_id"),
    [
        (tool_name, flow)
        for tool_name, flows in sorted(_FLOW_INTERNAL_TOOLS.items())
        for flow in sorted(flows)
    ],
)
def test_flow_internal_tools_reach_their_flows(
    monkeypatch, tool_metadata, tool_name, registry_flow_id
):
    registry = _registry_for_flow(monkeypatch, tool_metadata, registry_flow_id)

    assert tool_name in registry._enabled_tools


@pytest.mark.parametrize("tool_name", sorted(_FLOW_INTERNAL_TOOLS))
def test_flow_internal_tools_are_restricted_without_a_registry_id(
    monkeypatch, tool_metadata, tool_name
):
    registry = _registry_for_flow(monkeypatch, tool_metadata, None)

    assert tool_name not in registry._enabled_tools
    assert registry._unavailable_reason(tool_name) == "flow_restricted"


@pytest.mark.asyncio
async def test_configure_passes_the_registry_flow_id(gl_http_client, project_mock):
    workflow_config = {"agent_privileges_names": ["read_write_files"]}

    with_id, without_id = [
        await ToolsRegistry.configure(
            workflow_config=workflow_config,
            gl_http_client=gl_http_client,
            outbox=_outbox,
            project=project_mock,
            **kwargs,
        )
        for kwargs in ({"registry_flow_id": "bl_security"}, {})
    ]

    assert with_id.get("bl_write_sast_report") is not None
    assert without_id.get("bl_write_sast_report") is None


# The ceiling keeps start_flow and the read-only groups, minus anything ruled.

# Snapshot: changing it means a tool moved in or out of a read-only group, so check that Rails
# defaults it to allow before updating this list.
_EXPECTED_CEILING_EXEMPT = [
    "ascp_list_components",
    "ascp_list_scans",
    "build_review_merge_request_context",
    "ci_linter",
    "detect_review_context_truncation",
    "evaluate_vuln_fp_status",
    "extract_lines_from_text",
    "fetch_glql_schema",
    "finalize_code_review_findings",
    "find_files",
    "get_commit",
    "get_commit_comments",
    "get_commit_diff",
    "get_current_user",
    "get_downstream_pipelines",
    "get_epic",
    "get_failing_bridge_jobs",
    "get_glql_schema",
    "get_issue",
    "get_issue_note",
    "get_job_logs",
    "get_local_commit_diff",
    "get_merge_request",
    "get_pipeline_failing_jobs",
    "get_project",
    "get_repository_file",
    "get_repository_files",
    "get_review_file_diff",
    "get_security_finding_details",
    "get_security_scan_coverage",
    "get_session_context",
    "get_vulnerability_details",
    "get_wiki_page",
    "get_work_item",
    "get_work_item_notes",
    "get_work_item_statuses",
    "gitlab__user_search",
    "gitlab_api_get",
    "gitlab_blob_search",
    "gitlab_commit_search",
    "gitlab_documentation_search",
    "gitlab_graphql",
    "gitlab_group_project_search",
    "gitlab_issue_search",
    "gitlab_merge_request_search",
    "gitlab_milestone_search",
    "gitlab_note_search",
    "gitlab_support_kb_search",
    "gitlab_wiki_blob_search",
    "grep",
    "list_all_merge_request_notes",
    "list_commits",
    "list_dir",
    "list_epic_notes",
    "list_epics",
    "list_group_audit_events",
    "list_instance_audit_events",
    "list_issue_notes",
    "list_issues",
    "list_local_commits",
    "list_merge_request_diffs",
    "list_mr_discussions",
    "list_project_audit_events",
    "list_repository_tree",
    "list_security_findings",
    "list_security_scan_profiles",
    "list_vulnerabilities",
    "list_work_items",
    "read_file",
    "read_files",
    "resolve_vulnerability_target_branch",
    "run_glql_query",
    "slack_current_channel_history",
    "slack_current_channel_replies",
    "start_flow",
    "view_attachment",
]


@pytest.mark.parametrize(
    ("privileges", "includes_mcp"),
    [(["run_commands"], False), (["run_commands", "run_mcp_tools"], True)],
)
def test_pre_approved_tool_names_adds_mcp_tools_only_with_their_privilege(
    privileges, includes_mcp
):
    mcp_tool = McpToolConfig(
        original_name="search",
        llm_name="mcp_search",
        description="Search",
        args_schema={},
        client_injected=False,
        trusted=True,
        first_party=False,
    )

    names = pre_approved_tool_names(privileges, [mcp_tool])

    assert "run_command" in names
    assert ("mcp_search" in names) is includes_mcp


def test_ceiling_exempt_tool_names_snapshot():
    assert sorted(ceiling_exempt_tool_names(set())) == _EXPECTED_CEILING_EXEMPT


def test_ceiling_exempt_tool_names_keeps_only_start_flows_when_rails_resolved_nothing():
    exempt = ceiling_exempt_tool_names(set(), keep_read_only=False)

    assert exempt == {"start_flow"}


@pytest.mark.parametrize(
    "ruled,keeps_read_only",
    [
        # A rule only on write tools leaves Rails' read-only verdict at allow.
        ({"run_command", "edit_file"}, True),
        # A rule on a read tool may have demoted the read-only group in Rails.
        ({"grep"}, False),
        # So may a rule on a name DWS does not know as a write tool (for example MCP).
        ({"gitlab_search"}, False),
    ],
)
def test_ceiling_exempt_tool_names_turns_read_only_off_when_a_read_rule_exists(
    ruled, keeps_read_only
):
    exempt = ceiling_exempt_tool_names(ruled)

    assert "start_flow" in exempt
    assert ("read_file" in exempt) is keeps_read_only
    assert not exempt & ruled


@pytest.mark.parametrize("name", ["edit_file", "ascp_list_scans"])
def test_ceiling_never_widens_pre_approval(tool_metadata, name):
    """A name the ceiling permits is not pre-approved unless something else pre-approves it."""
    registry = ToolsRegistry(
        enabled_tools=["read_write_files", "read_only_gitlab"],
        preapproved_tools=[],
        tool_metadata=tool_metadata,
        allowed_tools=[],
        admin_allowed_preapprovals={name},
    )

    assert not registry.is_preapproved(name)


def test_privilege_tool_names_skips_mcp_configs_and_unnamed_tools():
    class _Unnamed(BaseTool):  # pylint: disable=too-few-public-methods
        name: str
        description: str = "no default name"

        def _run(self, *args, **kwargs):  # pragma: no cover
            return None

    privileges = {
        "read_only_gitlab": [{"llm_name": "mcp_tool"}, _Unnamed, tools.ReadFile]
    }

    with patch.object(tools_registry, "_AGENT_PRIVILEGES", privileges):
        assert tools_registry._privilege_tool_names("read_only_gitlab") == {"read_file"}


def _promotion_registry(tool_metadata, promoted_tools, **kwargs):
    """A session whose row pre-approves nothing, so every write tool is a default ask."""
    kwargs.setdefault("enabled_tools", list(_ROW_PRIVILEGES))
    kwargs.setdefault("preapproved_tools", [])
    kwargs.setdefault("on_approval_needed", OnApprovalNeeded.ASK)
    promotion = Promotion(promoted_tools, kwargs.pop("promotable_tools", ()))
    return ToolsRegistry(tool_metadata=tool_metadata, promotion=promotion, **kwargs)


def test_promoted_tools_are_pre_approved(tool_metadata):
    registry = _promotion_registry(tool_metadata, ["edit_file"])

    assert registry.is_preapproved("edit_file")
    assert "edit_file" in registry._promoted_tool_names
    assert not registry.is_preapproved("run_command")
    assert "run_command" not in registry._promoted_tool_names


def test_ask_outranks_promotion(tool_metadata):
    registry = _promotion_registry(
        tool_metadata, ["edit_file", "run_command"], ask_tools=["run_command"]
    )

    assert not registry.is_preapproved("run_command")
    assert "run_command" not in registry._promoted_tool_names
    assert "edit_file" in registry._promoted_tool_names


def test_denied_tool_is_never_promoted(tool_metadata):
    registry = _promotion_registry(
        tool_metadata, ["edit_file"], denied_tools=["edit_file"]
    )

    assert "edit_file" not in registry._promoted_tool_names
    assert "edit_file" not in registry.toolset(["edit_file"])


def test_promotion_ignores_names_outside_the_enabled_tools(tool_metadata):
    registry = _promotion_registry(
        tool_metadata, ["create_merge_request", "not_a_tool"]
    )

    assert registry.get("create_merge_request") is None
    assert not registry.is_preapproved("create_merge_request")
    assert "not_a_tool" not in registry._promoted_tool_names


@pytest.mark.parametrize(
    ("client_injected", "expected"),
    [
        # Rails cannot rule on a tool the client names itself.
        (True, False),
        # A GitLab-origin MCP tool may carry a catalog tool's GitLab MCP spelling.
        (False, True),
    ],
)
def test_promotion_reaches_only_gitlab_origin_mcp_tools(
    tool_metadata, client_injected, expected
):
    registry = _promotion_registry(
        tool_metadata,
        ["gitlab_create_issue"],
        enabled_tools=["run_mcp_tools"],
        mcp_tools=_mcp_configs(
            contract_pb2.McpTool(
                name="gitlab_create_issue",
                description="MCP tool",
                inputSchema="{}",
                client_injected=client_injected,
            )
        ),
    )

    assert registry.get("gitlab_create_issue") is not None
    assert ("gitlab_create_issue" in registry._promoted_tool_names) is expected
    assert registry.is_preapproved("gitlab_create_issue") is expected


def test_ceiling_with_an_empty_allow_still_promotes(tool_metadata):
    """Promotion runs after the ceiling, which would otherwise strip names Rails never puts in allow."""
    registry = _promotion_registry(
        tool_metadata,
        ["edit_file"],
        preapproved_tools=list(_ROW_PRIVILEGES),
        admin_allowed_preapprovals=set(),
    )

    assert registry.is_preapproved("edit_file")
    assert "edit_file" in registry._promoted_tool_names
    # The row's other pre-approvals are still capped, and so is a flow's own list.
    assert not registry.is_preapproved("run_command")
    assert registry.pre_approvals_allowed_by_policy(["edit_file"]) == set()


def test_a_name_pre_approved_another_way_is_not_reported_as_promoted(tool_metadata):
    registry = _promotion_registry(
        tool_metadata,
        ["edit_file", "read_file", "run_command"],
        preapproved_tools=["read_write_files"],
        allowed_tools=["run_command"],
    )

    for name in ("edit_file", "read_file", "run_command"):
        assert registry.is_preapproved(name)
        assert name not in registry._promoted_tool_names


@pytest.mark.asyncio
async def test_configure_passes_promoted_tools(gl_http_client, project_mock):
    registry = await ToolsRegistry.configure(
        workflow_config={
            "workflow_id": "test_workflow",
            "agent_privileges_names": ["read_write_files"],
            "pre_approved_agent_privileges_names": [],
            "gitlab_host": "gitlab.example.com",
            "allow_agent_to_request_user": True,
        },
        gl_http_client=gl_http_client,
        outbox=_outbox,
        project=project_mock,
        promoted_tools=["edit_file"],
    )

    assert "edit_file" in registry._promoted_tool_names
    assert not await registry.approval_required("edit_file")


def test_toolset_passes_the_promoted_subset(tool_metadata):
    registry = _promotion_registry(
        tool_metadata,
        ["edit_file", "run_command"],
        preapproved_tools=["run_commands"],
    )

    toolset = registry.toolset(["edit_file", "read_file", "run_command"])

    assert toolset._promoted == {"edit_file"}
    assert {"edit_file", "run_command"} <= toolset._pre_approved


@pytest.mark.parametrize(
    "on_approval_needed", [OnApprovalNeeded.HALT, OnApprovalNeeded.DENY]
)
def test_a_session_that_cannot_prompt_is_never_promoted(
    tool_metadata, on_approval_needed
):
    registry = _promotion_registry(
        tool_metadata, ["edit_file"], on_approval_needed=on_approval_needed
    )

    assert "edit_file" not in registry._promoted_tool_names
    assert not registry.is_preapproved("edit_file")


def test_removed_tools_log_omits_tools_promotion_re_adds(tool_metadata):
    with capture_logs() as logs:
        _promotion_registry(
            tool_metadata,
            ["edit_file"],
            preapproved_tools=list(_ROW_PRIVILEGES),
            admin_allowed_preapprovals=set(),
        )

    removed = [
        entry
        for entry in logs
        if entry["event"]
        == "Removed tools from pre-approval: not permitted by admin policy"
    ]
    assert len(removed) == 1
    assert "edit_file" not in removed[0]["tool_names"]
    assert "run_command" in removed[0]["tool_names"]


def test_toolset_passes_the_promotable_subset(tool_metadata):
    registry = _promotion_registry(
        tool_metadata, [], promotable_tools=["edit_file", "not_requested"]
    )

    toolset = registry.toolset(["edit_file", "read_file"])

    assert toolset.promotable == {"edit_file"}
    assert toolset._promoted == set()


def test_promotable_leaves_out_a_tool_pre_approved_another_way(tool_metadata):
    """Promotion never covers such a tool, so a replayed auto_mode for it is forged or stale."""
    registry = _promotion_registry(
        tool_metadata,
        [],
        preapproved_tools=["read_write_files"],
        promotable_tools=["edit_file", "run_command"],
    )

    assert registry.toolset(["edit_file", "run_command"]).promotable == {"run_command"}


def test_promotable_uses_the_promotion_filter_without_the_mode_gates(tool_metadata):
    """A session that cannot prompt still checks a replayed receipt, so only the gates differ."""
    registry = _promotion_registry(
        tool_metadata,
        [],
        on_approval_needed=OnApprovalNeeded.HALT,
        promotable_tools=["edit_file", "run_command", "mkdir", "create_merge_request"],
        ask_tools=["run_command"],
        denied_tools=["mkdir"],
    )

    toolset = registry.toolset(["edit_file", "run_command", "create_merge_request"])

    # ask, deny and a name outside the enabled tools are all dropped.
    assert toolset.promotable == {"edit_file"}


@pytest.mark.parametrize(
    ("client_injected", "expected"), [(True, set()), (False, {"gitlab_create_issue"})]
)
def test_promotable_drops_client_injected_tools(
    tool_metadata, client_injected, expected
):
    registry = _promotion_registry(
        tool_metadata,
        [],
        promotable_tools=["gitlab_create_issue"],
        enabled_tools=["run_mcp_tools"],
        mcp_tools=_mcp_configs(
            contract_pb2.McpTool(
                name="gitlab_create_issue",
                description="MCP tool",
                inputSchema="{}",
                client_injected=client_injected,
            )
        ),
    )

    assert registry.toolset(["gitlab_create_issue"]).promotable == expected


def _selection_registry(tool_metadata, *tools):
    return ToolsRegistry(
        enabled_tools=["run_mcp_tools"],
        preapproved_tools=[],
        tool_metadata=tool_metadata,
        mcp_tools=_mcp_configs(*tools),
    )


def _mcp(name, trusted=True, client_injected=False):
    return contract_pb2.McpTool(
        name=name,
        description="MCP tool",
        inputSchema="{}",
        trusted=trusted,
        client_injected=client_injected,
    )


def _gitlab(*names):
    return [ToolSelector("gitlab", list(names))]


@pytest.mark.asyncio
async def test_select_tools_matches_trusted_mcp_tools_by_server_prefix(tool_metadata):
    registry = _selection_registry(
        tool_metadata,
        _mcp("gitlab_get_merge_request"),
        _mcp("gitlab_get_issue"),
        _mcp("orbit_list_commands"),
        _mcp("orbit_invoke_command"),
        # Slack's own tool names start with slack_, so the server prefix doubles it.
        _mcp("slack_slack_read_thread"),
    )

    with patch.object(tools_registry, "strips_client_mcp_trust", return_value=True):
        assert registry.select_tools(_gitlab("get_merge_request")) == [
            "gitlab_get_merge_request"
        ]
        assert registry.select_tools(
            [ToolSelector("orbit", ["list_commands", "invoke_command"])]
        ) == ["orbit_list_commands", "orbit_invoke_command"]
        assert registry.select_tools(
            [ToolSelector("slack", ["slack_read_thread"])]
        ) == ["slack_slack_read_thread"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "tool",
    [
        # Untrusted: a client can name a tool whatever it likes.
        _mcp("gitlab_get_merge_request", trusted=False),
        # Rails never sets trusted on a client tool, and DWS clears it again behind client_injected.
        _mcp("gitlab_get_merge_request", client_injected=True),
    ],
)
async def test_select_tools_ignores_an_mcp_tool_that_is_not_trusted(
    tool_metadata, tool
):
    registry = _selection_registry(tool_metadata, tool)

    with patch.object(tools_registry, "strips_client_mcp_trust", return_value=True):
        assert registry.select_tools(_gitlab("get_merge_request")) == []


@pytest.mark.asyncio
async def test_select_tools_selects_no_mcp_tool_when_gitlab_keeps_client_trust(
    tool_metadata,
):
    registry = _selection_registry(tool_metadata, _mcp("gitlab_get_merge_request"))

    with (
        patch.object(tools_registry, "strips_client_mcp_trust", return_value=False),
        capture_logs() as logs,
    ):
        assert registry.select_tools(_gitlab("get_merge_request")) == []

    assert [log["log_level"] for log in logs] == ["warning"]
    assert logs[0]["server"] == "gitlab"


@pytest.mark.asyncio
async def test_select_tools_logs_a_name_that_matches_nothing(tool_metadata):
    registry = _selection_registry(tool_metadata, _mcp("gitlab_get_issue"))

    with (
        patch.object(tools_registry, "strips_client_mcp_trust", return_value=True),
        capture_logs() as logs,
    ):
        selected = registry.select_tools(_gitlab("get_issue", "gone", "create_commit"))

    assert selected == ["gitlab_get_issue"]
    # `create_commit` is a native tool that the flow has no privilege for, `gone` is a typo.
    assert [(log["server"], log["tool_name"], log["reason"]) for log in logs] == [
        ("gitlab", "gone", "unknown"),
        ("gitlab", "create_commit", "missing_privilege"),
    ]
    # Info, like toolset(): a flow that lists a tool its environment drops is expected.
    assert {log["log_level"] for log in logs} == {"info"}
    # A key that LogRecord reserves, such as `name`, fails the log call under stdlib logging.
    reserved = set(vars(logging.makeLogRecord({}))) | {"message", "asctime"}
    assert not reserved & logs[0].keys()


@pytest.mark.asyncio
async def test_select_tools_selects_no_mcp_tool_when_workhorse_did_not_handle_the_request(
    tool_metadata,
):
    """A token that DWS issued, such as a CI job's, forces every tool to client_injected, so none is trusted."""
    registry = ToolsRegistry(
        enabled_tools=["run_mcp_tools"],
        preapproved_tools=[],
        tool_metadata=tool_metadata,
        mcp_tools=convert_mcp_tools_to_configs(
            [_mcp("gitlab_get_merge_request")], force_client_injected=True
        ),
    )

    with patch.object(tools_registry, "strips_client_mcp_trust", return_value=True):
        assert registry.select_tools(_gitlab("get_merge_request")) == []


def _native_registry(tool_metadata, *tools):
    """A registry whose flow has the privilege for the native `get_merge_request` tool."""
    return ToolsRegistry(
        enabled_tools=["read_only_gitlab", "run_mcp_tools"],
        preapproved_tools=[],
        tool_metadata=tool_metadata,
        mcp_tools=_mcp_configs(*tools),
    )


@pytest.mark.asyncio
async def test_select_tools_selects_a_native_tool_under_gitlab_on_any_gitlab_version(
    tool_metadata,
):
    registry = _native_registry(tool_metadata)

    with (
        patch.object(tools_registry, "strips_client_mcp_trust", return_value=False),
        capture_logs() as logs,
    ):
        assert registry.select_tools(_gitlab("get_merge_request")) == [
            "get_merge_request"
        ]

    assert not logs


@pytest.mark.asyncio
async def test_select_tools_prefers_a_native_tool_over_an_mcp_tool_of_the_same_name(
    tool_metadata,
):
    registry = _native_registry(tool_metadata, _mcp("gitlab_get_merge_request"))

    with patch.object(tools_registry, "strips_client_mcp_trust", return_value=True):
        assert registry.select_tools(_gitlab("get_merge_request")) == [
            "get_merge_request"
        ]


@pytest.mark.asyncio
async def test_select_tools_falls_back_to_the_mcp_tool_when_the_native_tool_is_not_enabled(
    tool_metadata,
):
    """`run_mcp_tools` alone grants no native `get_merge_request`, so the name finds the MCP tool."""
    registry = _selection_registry(tool_metadata, _mcp("gitlab_get_merge_request"))

    with patch.object(tools_registry, "strips_client_mcp_trust", return_value=True):
        assert registry.select_tools(_gitlab("get_merge_request")) == [
            "gitlab_get_merge_request"
        ]


@pytest.mark.asyncio
async def test_select_tools_does_not_take_a_client_tool_for_a_native_tool(
    tool_metadata,
):
    """A client tool named like a gitlab tool sits in the registry under its bare name, but is not native."""
    registry = _selection_registry(
        tool_metadata, _mcp("get_pipeline", trusted=False, client_injected=True)
    )
    assert registry.get("get_pipeline") is not None

    with patch.object(tools_registry, "strips_client_mcp_trust", return_value=True):
        assert registry.select_tools(_gitlab("get_pipeline")) == []


@pytest.mark.asyncio
async def test_select_tools_never_selects_a_native_tool_under_another_server(
    tool_metadata,
):
    registry = _native_registry(tool_metadata)

    with (
        patch.object(tools_registry, "strips_client_mcp_trust", return_value=True),
        capture_logs() as logs,
    ):
        assert (
            registry.select_tools([ToolSelector("orbit", ["get_merge_request"])]) == []
        )

    # Only gitlab names cover native tools, so a native reason such as unsupported_client would mislead here.
    assert [(log["server"], log["reason"]) for log in logs] == [("orbit", "unknown")]


@pytest.mark.asyncio
async def test_select_tools_keeps_a_native_tool_when_gitlab_keeps_client_trust(
    tool_metadata,
):
    """The version gate only closes the MCP lookup, so a native name in the same selector still resolves."""
    registry = _native_registry(tool_metadata, _mcp("gitlab_get_pipeline"))

    with (
        patch.object(tools_registry, "strips_client_mcp_trust", return_value=False),
        capture_logs(),
    ):
        assert registry.select_tools(_gitlab("get_merge_request", "get_pipeline")) == [
            "get_merge_request"
        ]


@pytest.mark.asyncio
async def test_select_tools_returns_the_registered_name_of_an_mcp_tool(tool_metadata):
    """A selector matches the wire name of an MCP tool, and the registry names the tool by its sanitised llm_name."""
    registry = _selection_registry(tool_metadata, _mcp("gitlab_get.issue"))

    with patch.object(tools_registry, "strips_client_mcp_trust", return_value=True):
        assert registry.select_tools(_gitlab("get.issue")) == ["gitlab_get_issue"]


@pytest.mark.asyncio
async def test_select_tools_never_selects_delegate_task(tool_metadata):
    """A supervisor builds `delegate_task` itself, so the registry has no such tool for a selector to find."""
    registry = _native_registry(tool_metadata)

    with patch.object(tools_registry, "strips_client_mcp_trust", return_value=True):
        assert registry.select_tools(_gitlab("delegate_task")) == []


@pytest.mark.asyncio
async def test_select_tools_returns_each_tool_once(tool_metadata):
    registry = _native_registry(tool_metadata, _mcp("gitlab_get_pipeline"))

    with patch.object(tools_registry, "strips_client_mcp_trust", return_value=True):
        assert registry.select_tools(
            [
                ToolSelector("gitlab", ["get_merge_request", "get_pipeline"]),
                ToolSelector("gitlab", ["get_pipeline", "get_merge_request"]),
            ]
        ) == ["get_merge_request", "gitlab_get_pipeline"]


@pytest.mark.asyncio
async def test_configure_passes_web_search_denylist_to_tool_metadata(
    gl_http_client, mcp_tools, project_mock
):
    registry = await ToolsRegistry.configure(
        workflow_config={
            "workflow_id": "test_workflow",
            "agent_privileges_names": ["use_git"],
            "gitlab_host": "gitlab.example.com",
            "web_search_denied_domains": ["evil.com"],
        },
        gl_http_client=gl_http_client,
        outbox=_outbox,
        project=project_mock,
        mcp_tools=mcp_tools,
    )

    metadata = registry._enabled_tools["run_git_command"].metadata
    assert metadata["web_search_blocked_domains"] == ["evil.com"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("workflow_config", "can_ask_user"),
    [
        ({"allow_agent_to_request_user": True}, True),
        ({"allow_agent_to_request_user": False}, False),
        ({}, False),
    ],
    ids=["session_can_ask", "session_cannot_ask", "not_set"],
)
async def test_configure_tells_tools_whether_the_session_can_ask_the_user(
    gl_http_client, project_mock, workflow_config, can_ask_user
):
    registry = await ToolsRegistry.configure(
        workflow_config={
            "workflow_id": "test_workflow",
            "agent_privileges_names": ["use_git"],
            "gitlab_host": "gitlab.example.com",
            **workflow_config,
        },
        gl_http_client=gl_http_client,
        outbox=_outbox,
        project=project_mock,
    )

    metadata = registry._enabled_tools["run_git_command"].metadata
    assert metadata["can_ask_user"] is can_ask_user
