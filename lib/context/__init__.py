# Context variables shared between ai_gateway and duo_workflow_service

from lib.context.approval_sources import (
    approval_sources,
    get_approval_policy_ref,
    get_approval_source,
    init_approval_sources,
    record_approval_policy_ref,
    record_approval_source,
)
from lib.context.auth import (
    StarletteUser,
    cloud_connector_token_context_var,
    get_current_user,
)
from lib.context.llm_operations import (
    LlmOperations,
    TokenUsage,
    get_llm_operations,
    has_llm_operations,
    init_llm_operations,
    init_token_usage,
    llm_operations,
    token_usage,
)
from lib.context.model import (
    current_model_metadata_context,
    current_model_metadata_with_size_context,
    get_model_metadata,
)
from lib.context.orbit import (
    build_orbit_session_summary_extras,
    init_orbit_counters,
    is_orbit_tool,
    orbit_tool_call_count,
    total_tool_call_count,
)
from lib.context.request_metadata import (
    METADATA_LABELS,
    LLMFinishReason,
    agent_mode,
    build_metadata_labels,
    client_capabilities,
    client_type,
    extract_finish_reason,
    gitlab_instance_id,
    gitlab_realm,
    gitlab_user_id,
    gitlab_version,
    is_gitlab_team_member,
    language_server_version,
)
from lib.context.tool_call import (
    current_tool_call_id,
    current_tool_call_name,
    running_tool_call,
)
from lib.context.tool_executions import (
    ToolExecutions,
    get_tool_executions,
    init_tool_executions,
    tool_executions,
)
from lib.context.tool_loop import (
    ToolLoopStats,
    build_tool_loop_session_summary_extras,
    init_tool_loop_counters,
    record_tool_calls,
)
from lib.context.workflow import (
    get_workflow_id,
    set_workflow_id,
)

__all__ = [  # noqa: RUF022  # grouped by category, not alphabetical
    # request_metadata
    "agent_mode",
    "client_capabilities",
    "client_type",
    "gitlab_instance_id",
    "gitlab_realm",
    "gitlab_user_id",
    "gitlab_version",
    "is_gitlab_team_member",
    "language_server_version",
    "METADATA_LABELS",
    "build_metadata_labels",
    "LLMFinishReason",
    "extract_finish_reason",
    # llm_operations
    "token_usage",
    "llm_operations",
    "TokenUsage",
    "LlmOperations",
    "init_token_usage",
    "init_llm_operations",
    "get_llm_operations",
    "has_llm_operations",
    # tool_executions
    "tool_executions",
    "init_tool_executions",
    "get_tool_executions",
    "ToolExecutions",
    # approval_sources
    "approval_sources",
    "init_approval_sources",
    "record_approval_source",
    "record_approval_policy_ref",
    "get_approval_source",
    "get_approval_policy_ref",
    "current_tool_call_id",
    "current_tool_call_name",
    "running_tool_call",
    # auth
    "cloud_connector_token_context_var",
    "StarletteUser",
    "get_current_user",
    # model
    "current_model_metadata_with_size_context",
    "current_model_metadata_context",
    "get_model_metadata",
    # orbit
    "is_orbit_tool",
    "init_orbit_counters",
    "orbit_tool_call_count",
    "total_tool_call_count",
    "build_orbit_session_summary_extras",
    # tool_loop
    "ToolLoopStats",
    "init_tool_loop_counters",
    "record_tool_calls",
    "build_tool_loop_session_summary_extras",
    # workflow
    "get_workflow_id",
    "set_workflow_id",
]
