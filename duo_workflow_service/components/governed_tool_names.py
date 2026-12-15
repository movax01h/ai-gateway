"""Tool names the GitLab monolith governs, copied from it so CI can check each DWS tool is governed or locked.

Mirrors `Ai::ToolRules::Registry.all_tool_names` in gitlab-org/gitlab (the AI Catalog built-in tools that
`ee/lib/ai/tool_rules/registry.rb` maps to a privilege group). Admin tool rules can only name these tools.

A privilege-granted tool must either appear here or set `allowed_flows`, so no custom flow can call a tool no
admin rule reaches. Add a name only after the gitlab-org/gitlab MR that catalogs and
maps it, and link that MR next to the name.
"""

# Governed by Rails and served by this service.
RAILS_GOVERNED_TOOL_NAMES: frozenset[str] = frozenset(
    {
        "add_merge_request_reviewers",
        "attach_security_scan_profile",  # gitlab-org/gitlab!277124
        "build_review_merge_request_context",
        "ci_linter",
        "confirm_vulnerability",
        "create_branch",
        "create_commit",
        "create_epic",
        "create_file_with_contents",
        "create_issue",
        "create_issue_note",
        "create_merge_request",
        "create_merge_request_diff_note",
        "create_merge_request_note",
        "create_vulnerability_issue",
        "create_work_item",
        "create_work_item_note",
        "dismiss_vulnerability",
        "edit_file",
        "extract_lines_from_text",
        "fetch_glql_schema",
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
        "get_merge_request",
        "get_pipeline_failing_jobs",
        "get_project",
        "get_repository_file",
        "get_repository_files",
        "get_security_finding_details",
        "get_security_scan_coverage",  # gitlab-org/gitlab!277124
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
        "gitlab_wiki_blob_search",
        "grep",
        "link_vulnerability_to_issue",
        "link_vulnerability_to_merge_request",
        "list_all_merge_request_notes",
        "list_commits",
        "list_dir",
        "list_epic_notes",
        "list_epics",
        "list_group_audit_events",
        "list_instance_audit_events",
        "list_issue_notes",
        "list_issues",
        "list_merge_request_diffs",
        "list_mr_discussions",
        "list_project_audit_events",
        "list_repository_tree",
        "list_security_findings",
        "list_security_scan_profiles",  # gitlab-org/gitlab!277124
        "list_vulnerabilities",
        "list_work_items",
        "mkdir",
        "notify_me_when",
        "post_sast_fp_analysis_to_gitlab",
        "post_suggested_reviewers",
        "read_file",
        "read_files",
        "reply_to_discussion",
        "revert_to_detected_vulnerability",
        "run_command",
        "run_git_command",
        "run_glql_query",
        "run_tests",
        "set_discussion_resolved",
        "submit_mr_review",
        "update_epic",
        "update_issue",
        "update_merge_request",
        "update_vulnerability_severity",
        "update_work_item",
    }
)

# Governed by Rails but served by the GitLab MCP server, not by a DWS tool. Rules reach them through their MCP
# spelling.
MCP_SERVER_ONLY_TOOL_NAMES: frozenset[str] = frozenset(
    {
        "get_merge_request_conflicts",
    }
)

# Privilege-granted, neither governed nor locked on purpose. Rails lists it in `UNGOVERNED_TOOLS` and always
# pre-approves its privilege; the governance ceiling exempts it (`ceiling_exempt_tool_names`).
UNGOVERNED_TOOL_NAMES: frozenset[str] = frozenset(
    {
        "start_flow",
    }
)

# Privilege-granted and not yet governed, each until the linked issue catalogs it in gitlab-org/gitlab. Only ever
# remove names: a new privilege tool is governed or locked before it merges.
KNOWN_GAP_TOOL_NAMES: frozenset[str] = frozenset(
    {
        "view_attachment",  # https://gitlab.com/gitlab-org/gitlab/-/work_items/647506
    }
)
