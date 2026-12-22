"""Version compatibility utilities for features an instance may not have yet."""

import re

import structlog
from packaging.version import InvalidVersion, Version

from duo_workflow_service.tracking.errors import log_exception
from lib.context import gitlab_version

log = structlog.stdlib.get_logger(__name__)

# Version thresholds for feature availability
DEFAULT_FALLBACK_VERSION = Version("18.6.0")
HIERARCHY_WIDGET_VERSION = Version("18.7.0")
NOTE_RESOLVABLE_AND_RESOLVED_FIELDS_VERSION = Version("18.9.0")
BASE_DISCUSSION_ID_FIELD_VERSION = Version("18.9.0")
DEVELOPMENT_WIDGET_VERSION = Version("18.9.0")
LICENSED_FEATURE_AVAILABILITY_VERSION = Version("18.11.0")
PROJECT_VULNERABILITIES_REST_SCOPE_VERSION = Version("19.0.0")
AGENT_PLAN_WIDGET_VERSION = Version("19.0.0")
GROUP_LEVEL_CUSTOM_INSTRUCTIONS_VERSION = Version("19.0.0")
SET_REVIEWERS_AI_WORKFLOWS_SCOPE_VERSION = Version("19.2.0")
GLQL_SCHEMA_ENDPOINT_VERSION = Version("19.3.0")
AGENT_PLAN_READINESS_VERSION = Version("19.4.0")
LABELS_AI_WORKFLOWS_SCOPE_VERSION = Version("19.4.0")
SUGGESTED_REVIEWERS_ENDPOINT_VERSION = Version("19.4.0")
CLIENT_MCP_TRUST_STRIPPED_VERSION = Version("19.5.0")
CLIENT_MCP_TRUST_STRIPPED_BACKPORT_VERSIONS: dict[tuple[int, ...], Version] = {
    (19, 3): Version("19.3.6"),
    (19, 4): Version("19.4.3"),
}
VULNERABILITY_TRACKED_REF_VERSION = Version("19.5.0")
ASCP_SECURITY_BOUNDARY_VERSION = Version("19.5.0")
SECURITY_SCAN_COVERAGE_TOOLS_VERSION = Version("19.7.0")
SECURITY_TRIAGE_COVERAGE_VERSION = Version("19.8.0")
CREATE_DISCUSSION_AI_WORKFLOWS_SCOPE_VERSION = Version("19.4.0")
TOOL_ACCESS_POLICIES_FIELD_VERSION = Version("19.6.0")
CHAT_TOOL_CALL_LIMITS_VERSION = Version("19.6.0")
SECURITY_SCAN_PROFILE_ATTACH_MODES_VERSION = Version("19.6.0")

# Leading X.Y or X.Y.Z of a version string GitLab reports but PEP 440 cannot
# parse, such as a GDK's `19.3.0-pre-g1234abcd`.
_NUMERIC_VERSION_PREFIX = re.compile(r"^(\d+\.\d+(?:\.\d+)?)")


def get_gitlab_version() -> Version:
    """Get the current GitLab version from context.

    Returns:
        Version object representing the GitLab version.
        Falls back to DEFAULT_FALLBACK_VERSION if version cannot be determined.
    """
    version_str = None
    try:
        version_str = gitlab_version.get()
        if version_str:
            return Version(str(version_str))
    except (InvalidVersion, TypeError) as ex:
        prefix = (
            _NUMERIC_VERSION_PREFIX.match(str(version_str)) if version_str else None
        )
        if prefix:
            return Version(prefix.group(1))
        log_exception(ex, extra={"context": "Failed to parse GitLab version"})

    log.warning(
        "GitLab version not available, using fallback",
        fallback_version=str(DEFAULT_FALLBACK_VERSION),
    )
    return DEFAULT_FALLBACK_VERSION


def strips_client_mcp_trust() -> bool:
    """Whether Workhorse clears the trusted flag on client-supplied MCP tools."""
    version = get_gitlab_version()
    floor = CLIENT_MCP_TRUST_STRIPPED_BACKPORT_VERSIONS.get(
        version.release[:2], CLIENT_MCP_TRUST_STRIPPED_VERSION
    )
    return version >= floor


def supports_hierarchy_widget() -> bool:
    """Check if the current GitLab version supports hierarchy widget fields.

    Returns:
        True if hierarchy widget is supported, False otherwise.
    """
    return get_gitlab_version() >= HIERARCHY_WIDGET_VERSION


def supports_note_resolved_and_resolvable_fields() -> bool:
    """Check if the current GitLab version supports note resolved and resolvable fields.

    Returns:
        True if note resolved and resolvable are supported, False otherwise.
    """
    return get_gitlab_version() >= NOTE_RESOLVABLE_AND_RESOLVED_FIELDS_VERSION


def supports_discussion_id_field() -> bool:
    """Check if the current GitLab version supports base discussion ID field.

    Returns:
        True if note discussion ID is supported, False otherwise.
    """
    return get_gitlab_version() >= BASE_DISCUSSION_ID_FIELD_VERSION


def supports_development_widget() -> bool:
    """Check if the current GitLab version supports development widget fields.

    Returns:
        True if development widget is supported, False otherwise.
    """
    return get_gitlab_version() >= DEVELOPMENT_WIDGET_VERSION


def supports_agent_plan_widget() -> bool:
    """Check if the current GitLab version supports the agent plan widget.

    Returns:
        True if the agent plan widget is supported (GitLab >= 19.0), False otherwise.
    """
    return get_gitlab_version() >= AGENT_PLAN_WIDGET_VERSION


def supports_agent_plan_readiness() -> bool:
    """Check if the agent plan widget input accepts readiness fields.

    `readinessScore` and `readinessScoreFeedback` were added to the
    agentPlan widget input (`AgentPlanInputType`) later than `content`,
    which has existed since the widget type itself shipped in 19.0, so they
    need their own floor rather than riding :func:`supports_agent_plan_widget`.

    Both ride one 19.4 floor: `readinessScore` landed after the 19.3 cut
    (first ships in 19.4) and `readinessScoreFeedback` landed alongside it
    in the same milestone. Both are additionally gated at runtime by the
    `workplan_score` feature flag on the GitLab side, which no version check
    can cover: a 19.4+ instance with the flag disabled still rejects the
    arguments.

    Returns:
        True if readiness fields are accepted (GitLab >= 19.4), False otherwise.
    """
    return get_gitlab_version() >= AGENT_PLAN_READINESS_VERSION


def supports_licensed_feature_availability() -> bool:
    """Check if the GitLab instance exposes the licensedFeatureAvailability GraphQL field."""
    return get_gitlab_version() >= LICENSED_FEATURE_AVAILABILITY_VERSION


def supports_vulnerability_tracked_ref() -> bool:
    """Check if ``Vulnerability.trackedRef`` returns usable data.

    The field (and its ``SecurityTrackedRef.refType``) was added as an experiment
    in GitLab 18.10, but before 19.5 the AI workflow token lacks the permission to
    read it, so it always resolves to ``null``. The threshold is therefore 19.5,
    not the schema introduction milestone: below it the field is either rejected
    (older schema) or uselessly ``null``, so it is omitted and callers fall back
    to the project default branch. An instance that reports no version falls back
    below the floor and is treated as unsupported.

    Returns:
        True if ``trackedRef`` is readable (GitLab >= 19.5), False otherwise.
    """
    return _padded_release(get_gitlab_version()) >= _padded_release(
        VULNERABILITY_TRACKED_REF_VERSION
    )


def supports_ascp_security_boundary() -> bool:
    """Check if ``AscpSecurityContextCreateInput`` accepts ``securityBoundary`` (GitLab >= 19.5)."""
    return _padded_release(get_gitlab_version()) >= _padded_release(
        ASCP_SECURITY_BOUNDARY_VERSION
    )


def supports_security_scan_coverage_tools() -> bool:
    """Check if the scan coverage and scan profile fields accept an ai_workflows token (GitLab >= 19.7)."""
    return _padded_release(get_gitlab_version()) >= _padded_release(
        SECURITY_SCAN_COVERAGE_TOOLS_VERSION
    )


def supports_security_triage_coverage() -> bool:
    """Check if the triage coverage and group flow fields accept an ai_workflows token (GitLab >= 19.8)."""
    return _padded_release(get_gitlab_version()) >= _padded_release(
        SECURITY_TRIAGE_COVERAGE_VERSION
    )


def supports_project_vulnerabilities_rest_scope() -> bool:
    """Check if the project vulnerabilities REST endpoint accepts an ai_workflows token.

    The endpoint is much older, but the ai_workflows scope a flow's token carries was
    only allowed for it in 19.0. Older instances answer 403 for the scope rather than
    for the permission, so callers cannot read a 403 as a permission signal there.

    Returns:
        True if the endpoint is callable with an ai_workflows token, False otherwise.
    """
    return get_gitlab_version() >= PROJECT_VULNERABILITIES_REST_SCOPE_VERSION


def supports_group_level_custom_instructions() -> bool:
    """Check if the GitLab instance supports group level custom instructions.

    Returns:
        True if group level custom instructions are supported, False otherwise.
    """
    return get_gitlab_version() >= GROUP_LEVEL_CUSTOM_INSTRUCTIONS_VERSION


def supports_set_reviewers_mutation() -> bool:
    """Check if mergeRequestSetReviewers accepts an ai_workflows-scoped token.

    The mutation dates to 15.3, but the ai_workflows scope a flow's token carries was
    only allowed for it in 19.2. Older instances reject it outright.

    An instance that reports no version is treated as supported: the fallback
    get_gitlab_version() returns predates 19.2, so gating on it would disable the
    mutation on instances that do support it. GitLab rejects the call if it is
    genuinely too old.

    Returns:
        True if the mutation is callable with an ai_workflows token, False otherwise.
    """
    if not gitlab_version.get():
        return True

    return get_gitlab_version() >= SET_REVIEWERS_AI_WORKFLOWS_SCOPE_VERSION


def _padded_release(version: Version) -> tuple[int, ...]:
    """The release tuple padded to three components, so "19.3" == "19.3.0"."""
    release = version.release[:3]
    return release + (0,) * (3 - len(release))


def supports_labels_by_name() -> bool:
    """Check if labels are readable with an ai_workflows-scoped token (GitLab 19.4)."""
    if not gitlab_version.get():
        return True

    return _padded_release(get_gitlab_version()) >= _padded_release(
        LABELS_AI_WORKFLOWS_SCOPE_VERSION
    )


def supports_create_discussion_mutation() -> bool:
    """Check if createDiscussion accepts an ai_workflows-scoped token (GitLab 19.4).

    The mutation is much older, but only got the scope in gitlab!250861. Unlike the other ai_workflows-scope gates here
    this one fails closed on an unknown version, because the caller falls back to createNote rather than failing.
    """
    return _padded_release(get_gitlab_version()) >= _padded_release(
        CREATE_DISCUSSION_AI_WORKFLOWS_SCOPE_VERSION
    )


def supports_glql_schema_endpoint() -> bool:
    """Check if the GitLab instance serves `GET /api/v4/glql/schema`.

    Returns:
        True if the GLQL schema endpoint is available, False otherwise.
    """
    # Compare .release so pre-release builds like GitLab.com's 19.3.0-pre
    # pass the 19.3.0 floor; comparing full Versions would rank them below it.
    # Padded, because a two-component header like "19.3" releases as (19, 3).
    return _padded_release(get_gitlab_version()) >= _padded_release(
        GLQL_SCHEMA_ENDPOINT_VERSION
    )


def supports_tool_access_policies_field() -> bool:
    """Check if the GitLab instance serves the workflow's `toolAccessPolicies` GraphQL field.

    An instance that reports no version falls back to a version below the floor, so a token
    without the policy claim runs as it did before the field existed.

    Returns:
        True if the field is available, False otherwise.
    """
    return _padded_release(get_gitlab_version()) >= _padded_release(
        TOOL_ACCESS_POLICIES_FIELD_VERSION
    )


def supports_suggested_reviewers_endpoint() -> bool:
    """Check if the GitLab instance serves the merge request suggested_reviewers endpoint.

    An instance that reports no version is treated as supported, for the same reason
    as supports_set_reviewers_mutation: the fallback version predates the endpoint,
    so gating on it would disable the tool on instances that do serve it.

    Returns:
        True if the endpoint is available, False otherwise.
    """
    if not gitlab_version.get():
        return True

    # Compare .release so GitLab.com's 19.4.0-pre passes the 19.4.0 floor.
    return _padded_release(get_gitlab_version()) >= _padded_release(
        SUGGESTED_REVIEWERS_ENDPOINT_VERSION
    )


def supports_chat_tool_call_limits() -> bool:
    """Check if the instance can decode the max_tool_calls checkpoint channel (GitLab 19.6).

    Older versions fail to decode a checkpoint blob holding a bare number. An unknown version fails closed, because such
    an instance could then not load the chat.
    """
    # Compare .release so GitLab.com's 19.6.0-pre passes the 19.6.0 floor.
    return _padded_release(get_gitlab_version()) >= _padded_release(
        CHAT_TOOL_CALL_LIMITS_VERSION
    )


def supports_security_scan_profile_attach_modes() -> bool:
    """Check if ``SecurityScanProfileAttachInput`` accepts ``mode`` and ``groupIds`` (GitLab >= 19.6)."""
    return _padded_release(get_gitlab_version()) >= _padded_release(
        SECURITY_SCAN_PROFILE_ATTACH_MODES_VERSION
    )
