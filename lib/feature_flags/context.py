from contextvars import ContextVar
from enum import StrEnum
from typing import Set

__all__ = ["FeatureFlag", "current_feature_flag_context", "is_feature_enabled"]


class FeatureFlag(StrEnum):
    # Definition: https://gitlab.com/gitlab-org/gitlab/-/blob/master/config/feature_flags/ops/expanded_ai_logging.yml
    EXPANDED_AI_LOGGING = "expanded_ai_logging"
    USE_GENERIC_GITLAB_API_TOOLS = "use_generic_gitlab_api_tools"
    AI_PROMPT_SCANNING = "ai_prompt_scanning"
    AI_AGENT_TOOL_CALL_POLICIES = "ai_agent_tool_call_policies"
    # Gates the experimental `for_each` fan-out, which runs a component's body
    # once per item of a list, see
    # duo_workflow_service/agent_platform/experimental/components/for_each. Not
    # yet defined in gitlab/config/feature_flags -- to be added alongside the
    # first flow config that opts in.
    DAP_FOR_EACH = "dap_for_each"
    # Gates SupervisorAgentComponentV2 (parallel subagent delegation via native
    # LangGraph Send tasks) on top of the per-component `parallel_subagents: true`
    # flow config flag, see
    # duo_workflow_service/agent_platform/v1/components/factory.py. Not yet defined
    # in gitlab/config/feature_flags -- to be added alongside the first flow config
    # that opts in.
    DAP_PARALLEL_SUBAGENTS = "dap_parallel_subagents"
    # Gates attaching customer-defined workspace agents to foundational flows as
    # subagents, see duo_workflow_service/agent_platform/v1/catalog. Definition:
    # https://gitlab.com/gitlab-org/gitlab/-/blob/master/ee/config/feature_flags/wip/dap_workspace_agents.yml
    DAP_WORKSPACE_AGENTS = "dap_workspace_agents"
    DEPENDENCY_BUMP_WEB_SEARCH = "dependency_bump_web_search"
    DUO_CHAT_CLARIFICATION_QUESTION_TOOL = "duo_chat_clarification_question_tool"
    DUO_CHAT_GENERATIVE_UI = "duo_chat_generative_ui"
    DUO_CHAT_TOOL_CALL_LIMITS = "duo_chat_tool_call_limits"
    DUO_DEVELOPER_MODEL_ROUTING = "duo_developer_model_routing"
    AI_MODEL_RELEASE = "ai_model_release"
    # Serves the model catalog from its configured storage instead of the files shipped in the image, while
    # AIGW_MODEL_SELECTION__CATALOG__FEATURE_FLAG_ROLLOUT is on, see
    # ai_gateway/model_selection/model_selection_config.py. Definition (gitlab_com_derisk):
    # https://gitlab.com/gitlab-org/gitlab/-/blob/master/ee/config/feature_flags/gitlab_com_derisk/ai_model_catalog.yml
    AI_MODEL_CATALOG = "ai_model_catalog"
    # Gates tool-read image support, conversion and advertisement together, see
    # duo_workflow_service/tools/filesystem.py. Definition:
    # https://gitlab.com/gitlab-org/gitlab/-/blob/master/ee/config/feature_flags/beta/dap_tool_image_input.yml
    # Rollout: https://gitlab.com/gitlab-org/modelops/applied-ml/code-suggestions/ai-assist/-/work_items/2806
    DAP_TOOL_IMAGE_INPUT = "dap_tool_image_input"
    # Makes team members in the pilot group subject to the usage quota despite
    # the skip_usage_cutoff claim, see lib/usage_quota/client.py. Definition:
    # https://gitlab.com/gitlab-org/gitlab/-/blob/master/ee/config/feature_flags/gitlab_com_derisk/internal_ai_usage.yml
    # Rollout: https://gitlab.com/gitlab-org/modelops/applied-ml/code-suggestions/ai-assist/-/work_items/2951
    INTERNAL_AI_USAGE = "internal_ai_usage"
    # Gates the auto mode tool-approval classifier, which reviews the tool calls
    # that auto mode promotion would otherwise pre-approve. Not yet defined in
    # gitlab/config/feature_flags -- to be added by the Rails MR.
    # Tracking: https://gitlab.com/gitlab-org/gitlab/-/work_items/639804
    # Epic: https://gitlab.com/groups/gitlab-org/-/work_items/24653
    DUO_AUTO_MODE_CLASSIFIER = "duo_auto_mode_classifier"
    # Checks GitLab write tool calls against the tool rules of the project or group they target, see
    # duo_workflow_service/policies/target_tool_governance.py. Definition:
    # https://gitlab.com/gitlab-org/gitlab/-/blob/master/ee/config/feature_flags/beta/duo_workflow_target_tool_governance.yml
    # Epic: https://gitlab.com/groups/gitlab-org/-/work_items/24114
    DUO_WORKFLOW_TARGET_TOOL_GOVERNANCE = "duo_workflow_target_tool_governance"
    # Sends a session entry's status event to Rails once the flow admits the run, instead of on entry, so an entry
    # the flow refuses leaves Rails as it found it, see GitLabWorkflow.admit. Off, the event is sent on entry as
    # before. Definition and push: https://gitlab.com/gitlab-org/gitlab/-/merge_requests/277366
    # Rollout: https://gitlab.com/gitlab-org/gitlab/-/work_items/644547
    # Tracking: https://gitlab.com/gitlab-org/modelops/applied-ml/code-suggestions/ai-assist/-/work_items/4189
    DAP_SEND_ENTRY_STATUS_ON_ADMISSION = "dap_send_entry_status_on_admission"


def is_feature_enabled(feature_name: FeatureFlag | str) -> bool:
    """Check if a feature is enabled.

    Args:
        feature_name: The name of the feature. See:
        https://gitlab.com/gitlab-org/modelops/applied-ml/code-suggestions/ai-assist/-/blob/main/docs/feature_flags.md
    """
    enabled_feature_flags: Set[str] = current_feature_flag_context.get()
    if isinstance(feature_name, FeatureFlag):
        feature_name = feature_name.value
    return feature_name in enabled_feature_flags


current_feature_flag_context: ContextVar[Set[str]] = ContextVar(
    "current_feature_flag_context", default=set()
)
