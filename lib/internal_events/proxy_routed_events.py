"""Internal events that go only through the events proxy, per environment."""

__all__ = ["PROXY_ROUTED_EVENTS", "proxy_routed_events_for"]

PROXY_ROUTED_EVENTS: dict[str, frozenset[str]] = {
    "staging": frozenset(
        {
            "request_access_artifact_registry",
            "request_agent_quick_actions",
            "request_ai_gateway_model_provider_proxy",
            "request_amazon_q_integration",
            "request_amazon_q_integration_complete_code",
            "request_amazon_q_integration_generate_code",
            "request_ask_build",
            "request_ask_commit",
            "request_ask_epic",
            "request_ask_issue",
            "request_ask_merge_request",
            "request_ask_work_item",
            "request_categorize_duo_chat_question",
            "request_code_suggestions",
            "request_codebase_search",
            "request_complete_code",
            "request_description_composer",
            "request_documentation_search",
            "request_duo_agent_platform",
            "request_duo_chat",
            "request_duo_classic_chat",
            "request_duo_workflow",
            "request_duo_workflow_aborted",
            "request_duo_workflow_execute_workflow",
            "request_duo_workflow_failure",
            "request_duo_workflow_success",
            "request_duo_workflow_tool_approval",
            "request_explain_code",
            "request_explain_vulnerability",
            "request_fix_code",
            "request_generate_code",
            "request_generate_commit_message",
            "request_generate_cube_query",
            "request_generate_embeddings_codebase",
            "request_generate_issue_description",
            "request_glab_ask_git_command",
            "request_include_agent_platform_standard_context",
            "request_include_agent_user_environment_context",
            "request_include_dependency_context",
            "request_include_directory_context",
            "request_include_file_context",
            "request_include_issue_context",
            "request_include_local_git_context",
            "request_include_merge_request_context",
            "request_include_os_information_context",
            "request_include_repository_context",
            "request_include_snippet_context",
            "request_include_terminal_context",
            "request_include_user_rule_context",
            "request_malware_advisories",
            "request_measure_comment_temperature",
            "request_observability_all",
            "request_package_licenses",
            "request_refactor_code",
            "request_resolve_vulnerability",
            "request_review_merge_request",
            "request_security_scans",
            "request_self_hosted_duo_agent_platform",
            "request_self_hosted_models",
            "request_semantic_search_issue",
            "request_summarize_comments",
            "request_summarize_issue_discussions",
            "request_summarize_new_merge_request",
            "request_summarize_review",
            "request_troubleshoot_job",
            "request_update_vulnerability_severity",
            "request_write_tests",
        }
    ),
    "production": frozenset(
        {
            "request_ai_gateway_model_provider_proxy",
            "request_amazon_q_integration",
            "request_amazon_q_integration_complete_code",
            "request_amazon_q_integration_generate_code",
            "request_ask_build",
            "request_ask_commit",
            "request_ask_epic",
            "request_ask_issue",
            "request_ask_merge_request",
            "request_ask_work_item",
            "request_complete_code",
            "request_documentation_search",
            "request_duo_agent_platform",
            "request_duo_chat",
            "request_duo_classic_chat",
            "request_explain_code",
            "request_explain_vulnerability",
            "request_fix_code",
            "request_generate_code",
            "request_generate_commit_message",
            "request_generate_embeddings_codebase",
            "request_generate_issue_description",
            "request_glab_ask_git_command",
            "request_include_directory_context",
            "request_include_file_context",
            "request_include_issue_context",
            "request_include_merge_request_context",
            "request_include_repository_context",
            "request_include_snippet_context",
            "request_include_terminal_context",
            "request_refactor_code",
            "request_resolve_vulnerability",
            "request_review_merge_request",
            "request_summarize_comments",
            "request_summarize_new_merge_request",
            "request_summarize_review",
            "request_troubleshoot_job",
            "request_write_tests",
        }
    ),
}


def proxy_routed_events_for(environment: str) -> frozenset[str]:
    """Return the events routed only through the events proxy in an environment.

    An environment that is not listed returns an empty set, so nothing is routed. A listed event also needs internal
    events and the events sidecar enabled to be routed.

    Args:
        environment: The value of ``AIGW_ENVIRONMENT``, for example ``staging`` or ``production``.

    Returns:
        The names of the routed internal events.
    """
    return PROXY_ROUTED_EVENTS.get(environment, frozenset())
