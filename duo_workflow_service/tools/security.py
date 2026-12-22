import asyncio
import json
from collections import Counter
from enum import StrEnum
from typing import Any, ClassVar, Literal, Optional, Type
from urllib.parse import quote

import structlog
from langchain_core.tools import ToolException
from packaging.version import Version
from pydantic import BaseModel, Field, field_validator, model_validator

from duo_workflow_service.gitlab.http_client import GitLabHttpResponse
from duo_workflow_service.tools.ascp.utils import parse_graphql_errors
from duo_workflow_service.tools.duo_base_tool import DuoBaseTool
from duo_workflow_service.tools.security_inputs import (
    MAX_GITLAB_GLOBAL_ID_LENGTH,
    MAX_PROJECT_FULL_PATH_LENGTH,
    MAX_VULNERABILITY_COMMENT_LENGTH,
    MAX_VULNERABILITY_IDS,
    GitLabGlobalIdStr,
    ProjectFullPath,
    VulnerabilityComment,
    VulnerabilityIdList,
    VulnerabilitySeverity,
)
from duo_workflow_service.tools.tier_access_checker import (
    LICENSED_FEATURE_SECURITY_DASHBOARD,
    TierAccessChecker,
)
from duo_workflow_service.tools.version_compatibility import (
    supports_project_vulnerabilities_rest_scope,
    supports_security_scan_coverage_tools,
    supports_security_scan_profile_attach_modes,
    supports_security_triage_coverage,
    supports_vulnerability_tracked_ref,
)
from duo_workflow_service.tools.vulnerabilities.queries.vulnerabilities import (
    build_list_vulnerabilities_query,
)
from duo_workflow_service.tracking.errors import log_exception
from lib.context import gitlab_version

log = structlog.stdlib.get_logger("workflow")

PROJECT_IDENTIFICATION_DESCRIPTION = """
The project must be specified using its full path (e.g., 'namespace/project' or 'group/subgroup/project').
"""

PROJECT_FULL_PATH_FIELD_DESCRIPTION = (
    "The full path of the GitLab project (e.g., 'namespace/project' or 'group/subgroup/project'). "
    f"Maximum {MAX_PROJECT_FULL_PATH_LENGTH} characters."
)

# GitLab's errors when it rejects `trackedRefsScope` (ee VulnerabilityFilterable).
_TRACKED_REFS_SCOPE_REJECTED_ERRORS = frozenset(
    {
        "Require advanced vulnerability management to be enabled!",
        "The vulnerabilities_across_contexts feature flag is not enabled.",
    }
)

ID_LENGTH_DESCRIPTION = f"Maximum {MAX_GITLAB_GLOBAL_ID_LENGTH} characters."

VULNERABILITY_IDS_LIMIT_DESCRIPTION = (
    f"Up to {MAX_VULNERABILITY_IDS} can be provided, "
    f"each at most {MAX_GITLAB_GLOBAL_ID_LENGTH} characters."
)

COMMENT_LENGTH_DESCRIPTION = f"Maximum {MAX_VULNERABILITY_COMMENT_LENGTH:,} characters."


class VulnerabilityReportType(StrEnum):
    """Valid vulnerability report types."""

    SAST = "SAST"
    DEPENDENCY_SCANNING = "DEPENDENCY_SCANNING"
    CONTAINER_SCANNING = "CONTAINER_SCANNING"
    DAST = "DAST"
    SECRET_DETECTION = "SECRET_DETECTION"
    COVERAGE_FUZZING = "COVERAGE_FUZZING"
    API_FUZZING = "API_FUZZING"
    CLUSTER_IMAGE_SCANNING = "CLUSTER_IMAGE_SCANNING"
    CONTAINER_SCANNING_FOR_REGISTRY = "CONTAINER_SCANNING_FOR_REGISTRY"
    GENERIC = "GENERIC"


class VulnerabilityState(StrEnum):
    """Valid vulnerability states."""

    DETECTED = "DETECTED"
    CONFIRMED = "CONFIRMED"
    DISMISSED = "DISMISSED"
    RESOLVED = "RESOLVED"


class VulnerabilityDismissalReason(StrEnum):
    """Valid reasons for dismissing a vulnerability."""

    ACCEPTABLE_RISK = "ACCEPTABLE_RISK"
    FALSE_POSITIVE = "FALSE_POSITIVE"
    MITIGATING_CONTROL = "MITIGATING_CONTROL"
    USED_IN_TESTS = "USED_IN_TESTS"
    NOT_APPLICABLE = "NOT_APPLICABLE"


DISMISSAL_REASONS_DESCRIPTION = ", ".join(VulnerabilityDismissalReason)


__all__ = [
    "AttachSecurityScanProfile",
    "ConfirmVulnerability",
    "CreateVulnerabilityIssue",
    "DismissVulnerability",
    "GetSecurityScanCoverage",
    "LinkVulnerabilityToIssue",
    "LinkVulnerabilityToMergeRequest",
    "ListSecurityScanProfiles",
    "ListVulnerabilities",
    "RevertToDetectedVulnerability",
]


class ListVulnerabilitiesInput(BaseModel):
    """Input validation for list vulnerabilities operation."""

    project_full_path: ProjectFullPath = Field(
        description=PROJECT_FULL_PATH_FIELD_DESCRIPTION,
    )
    severity: Optional[list[VulnerabilitySeverity]] = Field(
        default=None,
        description="""
        Filter vulnerabilities by severity levels. Can specify multiple values (e.g., [CRITICAL, HIGH, MEDIUM]).
        If not specified, all severities will be returned.
        """,
    )
    report_type: Optional[list[VulnerabilityReportType]] = Field(
        default=None,
        description="""
        Filter vulnerabilities by report types. Can specify multiple values (e.g., [SAST, DAST]).
        If not specified, all report types will be returned.
        """,
    )
    state: Optional[list[VulnerabilityState]] = Field(
        default=None,
        description="""
        Filter vulnerabilities by state. Can specify multiple values (e.g., [DETECTED, CONFIRMED]).
        DETECTED means the vulnerability is still detected and needs triage.
        Use [DETECTED, CONFIRMED] to exclude vulnerabilities that are already resolved or dismissed.
        If not specified, all states will be returned.
        """,
    )
    per_page: Optional[int] = Field(
        default=100,
        description="Number of results per page (default: 100, max: 100).",
        ge=1,
        le=100,
    )
    page: Optional[int] = Field(
        default=1,
        description="Page number to fetch (default: 1).",
        ge=1,
    )
    fetch_all_pages: Optional[bool] = Field(
        default=True,
        description="Whether to fetch all pages of results (default: True).",
    )


class ListVulnerabilities(DuoBaseTool):
    """Tool for listing persisted project vulnerabilities."""

    tier_check_licensed_feature: ClassVar[str] = LICENSED_FEATURE_SECURITY_DASHBOARD
    name: str = "list_vulnerabilities"
    description: str = f"""List persisted vulnerabilities for an entire project from its main Vulnerability Report.

    {PROJECT_IDENTIFICATION_DESCRIPTION}

    Use this tool to get an overview of the project's current security debt.
    Where the GitLab instance supports it, the list covers every tracked branch and tag.
    Check summary.tracked_refs_scope: ALL_REFS means every tracked branch and tag is included.
    DEFAULT means GitLab's default scope, which can be the default branch only.
    When available, each vulnerability includes its trackedRef: the branch or tag name, and whether it is a BRANCH or a TAG,
    and the summary counts the vulnerabilities by branch or tag name in by_tracked_ref.
    This tool operates on the project level and does not require a pipeline ID.

    The tool supports filtering vulnerabilities by:
    - Severity levels (can specify multiple: CRITICAL, HIGH, MEDIUM, LOW, INFO, UNKNOWN)
    - Report type (SAST, DAST, DEPENDENCY_SCANNING, etc.)
    - State (DETECTED, CONFIRMED, DISMISSED, RESOLVED)

    The tool exposes FP detection metadata in the latestFlag field including:
    - Detection status and confidence scores
    - AI reasoning for FP detection
    - Detection service origin and timestamps

    **Do NOT use this tool to list security findings from a specific pipeline; to list security findings from a specific pipeline, use the 'list_security_findings' tool.**

    For example:
    - List all vulnerabilities in a project:
        list_vulnerabilities(project_full_path="namespace/project")

    - List only critical and high vulnerabilities in a project:
        list_vulnerabilities(
            project_full_path="namespace/project",
            severity=[VulnerabilitySeverity.CRITICAL, VulnerabilitySeverity.HIGH]
        )

    - List only SAST vulnerabilities in a project:
        list_vulnerabilities(
            project_full_path="namespace/project",
            report_type=[VulnerabilityReportType.SAST]
        )

    - List only critical SAST vulnerabilities in a project:
        list_vulnerabilities(
            project_full_path="namespace/project",
            severity=[VulnerabilitySeverity.CRITICAL]
            report_type=[VulnerabilityReportType.SAST]
        )

    - List only vulnerabilities that still need action (exclude resolved and dismissed):
        list_vulnerabilities(
            project_full_path="namespace/project",
            state=[VulnerabilityState.DETECTED, VulnerabilityState.CONFIRMED]
        )
    """
    args_schema: Type[BaseModel] = ListVulnerabilitiesInput

    async def _execute(self, **kwargs: Any) -> str:
        """Execute the vulnerability listing."""
        project_full_path = kwargs.pop("project_full_path")
        fetch_all_pages = kwargs.pop("fetch_all_pages", True)
        per_page = kwargs.pop("per_page", 100)
        severity = kwargs.pop("severity", None)
        report_type = kwargs.pop("report_type", None)
        state = kwargs.pop("state", None)

        include_tracked_ref = supports_vulnerability_tracked_ref()
        # Results from every ref are only told apart by trackedRef, so the scope is
        # only asked for when trackedRef is readable. Without advanced vulnerability
        # management, GitLab rejects the scope, so the first request is retried
        # without it.
        use_tracked_refs_scope = include_tracked_ref

        all_vulnerabilities: list[dict[str, Any]] = []
        cursor = None

        while True:
            variables = {
                "projectFullPath": project_full_path,
                "first": per_page,
            }

            if cursor is not None:
                variables["after"] = cursor

            if severity:
                variables["severity"] = [s.value for s in severity]

            if report_type:
                variables["reportType"] = [rt.value for rt in report_type]

            if state:
                variables["state"] = [st.value for st in state]

            if use_tracked_refs_scope:
                variables["trackedRefsScope"] = "ALL_REFS"

            query = build_list_vulnerabilities_query(
                include_tracked_refs_scope=use_tracked_refs_scope,
                include_tracked_ref=include_tracked_ref,
            )
            response = await self.gitlab_client.apost(
                path="/api/graphql",
                body=json.dumps({"query": query, "variables": variables}),
            )

            response = self._process_http_response(
                identifier="query", response=response
            )

            # Parse JSON if response is a string
            if isinstance(response, str):
                response = json.loads(response)

            # GitLab answers HTTP 200 with `errors` and `vulnerabilities: null`.
            if response and (errors := response.get("errors")):
                messages = parse_graphql_errors(errors)
                # A later page can't drop the scope: its cursor belongs to the scoped list.
                if (
                    use_tracked_refs_scope
                    and cursor is None
                    and any(
                        message in _TRACKED_REFS_SCOPE_REJECTED_ERRORS
                        for message in messages
                    )
                ):
                    log.warning(
                        "Listing vulnerabilities from every tracked ref failed, retrying without the scope",
                        tool=self.name,
                        project_full_path=project_full_path,
                        reason="tracked_refs_scope_rejected",
                        errors=messages,
                    )
                    use_tracked_refs_scope = False
                    continue

                raise ToolException(f"GraphQL errors: {'; '.join(messages)}")

            if not response or "data" not in response:
                raise ToolException("Invalid GraphQL response")

            project_data = response.get("data", {}).get("project")
            if not project_data:
                raise ToolException(
                    f"Project not found or access denied: {project_full_path}"
                )

            vulnerabilities_data = project_data.get("vulnerabilities", {})
            vulnerabilities = vulnerabilities_data.get("nodes") or []

            all_vulnerabilities.extend(vulnerabilities)

            # Redaction is per project, so an empty page means either no access or no
            # more rows; `hasNextPage` still counts redacted rows, so don't follow it.
            if not vulnerabilities:
                break

            page_info = vulnerabilities_data.get("pageInfo", {})
            if not fetch_all_pages or not page_info.get("hasNextPage"):
                break

            cursor = page_info.get("endCursor")
            if not cursor:
                break

        # A returned vulnerability proves the caller can read the project's report, so
        # the permission check only needs to run when nothing came back.
        if not all_vulnerabilities:
            await self._verify_vulnerability_report_access(project_full_path)

        severity_counts = Counter(
            vuln.get("severity", "UNKNOWN") for vuln in all_vulnerabilities
        )
        report_type_counts = Counter(
            vuln.get("reportType", "UNKNOWN") for vuln in all_vulnerabilities
        )
        state_counts = Counter(
            vuln.get("state", "UNKNOWN") for vuln in all_vulnerabilities
        )

        summary: dict[str, Any] = {
            "total": len(all_vulnerabilities),
            "by_severity": dict(severity_counts),
            "by_report_type": dict(report_type_counts),
            "by_state": dict(state_counts),
            "tracked_refs_scope": "ALL_REFS" if use_tracked_refs_scope else "DEFAULT",
        }
        if include_tracked_ref:
            summary["by_tracked_ref"] = dict(
                Counter(
                    (vuln.get("trackedRef") or {}).get("name") or "UNKNOWN"
                    for vuln in all_vulnerabilities
                )
            )

        return json.dumps(
            {
                "vulnerabilities": all_vulnerabilities,
                "summary": summary,
                "pagination": {
                    "total_items": len(all_vulnerabilities),
                },
            }
        )

    async def _verify_vulnerability_report_access(self, project_full_path: str) -> None:
        """Raise if the caller cannot read the project's vulnerability report.

        GraphQL silently drops vulnerabilities the caller may not read, so a user
        without security dashboard access gets an empty list instead of an error. The
        REST list endpoint authorizes `read_security_resource` explicitly and answers
        403, which separates "no access" from "no vulnerabilities".
        """
        if not supports_project_vulnerabilities_rest_scope():
            return

        encoded_path = quote(project_full_path, safe="")

        try:
            response = await self.gitlab_client.aget(
                path=f"/api/v4/projects/{encoded_path}/vulnerabilities",
                params={"per_page": 1},
                parse_json=False,
            )
        except Exception as e:
            log_exception(
                e,
                extra={
                    "context": "Vulnerability report access check failed",
                    "tool": self.name,
                },
            )
            return

        if not isinstance(response, GitLabHttpResponse):
            return

        if response.status_code != 403:
            # Fail open, but keep exhausted-retry 5xx and 401 responses visible.
            if not 200 <= response.status_code < 300:
                log.warning(
                    "Vulnerability report access check returned unexpected status",
                    tool=self.name,
                    status_code=response.status_code,
                )
            return

        # The REST 403 is the same whether the tier lacks the security dashboard or the
        # user lacks `read_security_resource`. `DuoBaseTool._arun` only runs the tier
        # check after `_execute` returns, which this raise would skip, so run it first
        # to surface a tier problem as `TierAccessDeniedException` with its plan details.
        await TierAccessChecker(
            tool_name=self.name,
            gitlab_client=self.gitlab_client,
            project=self.project,
            relative_url_root=self.gitlab_relative_url_root,
        ).check_tier_access(
            self.tier_check_licensed_feature,
            "[]",
            {"project_full_path": project_full_path},
        )

        log.warning(
            "Vulnerability report access denied",
            tool=self.name,
            project_full_path=project_full_path,
            reason="report_access_denied",
        )

        raise ToolException(
            f"Vulnerability report access denied: {project_full_path}. "
            "The project is readable but its vulnerability report is not, so no "
            "vulnerabilities could be listed. Either these credentials (the user or "
            "the GitLab Duo service account) lack permission to read the report, or "
            "Security and compliance is turned off for the project. This empty result "
            "is caused by missing access and must not be reported as the project "
            "having no vulnerabilities."
        )

    def format_display_message(
        self, args: ListVulnerabilitiesInput, _tool_response: Any = None
    ) -> str:
        """Format a user-friendly display message."""
        message = f"List vulnerabilities in project {args.project_full_path}"
        filters = []

        if args.severity:
            filters.append(f"severity: {', '.join([s.value for s in args.severity])}")
        if args.report_type:
            filters.append(
                f"report type: {', '.join([rt.value for rt in args.report_type])}"
            )
        if args.state:
            filters.append(f"state: {', '.join([st.value for st in args.state])}")

        if filters:
            message += f" ({', '.join(filters)})"

        return message


class DismissVulnerabilityInput(BaseModel):
    vulnerability_id: GitLabGlobalIdStr = Field(
        description=f"ID of the vulnerability to be dismissed. {ID_LENGTH_DESCRIPTION}"
    )
    comment: VulnerabilityComment = Field(
        description=f"Comment why vulnerability was dismissed. {COMMENT_LENGTH_DESCRIPTION}"
    )
    dismissal_reason: VulnerabilityDismissalReason = Field(
        description=f"Reason why vulnerability should be dismissed ({DISMISSAL_REASONS_DESCRIPTION})"
    )


class DismissVulnerability(DuoBaseTool):
    tier_check_licensed_feature: ClassVar[str] = LICENSED_FEATURE_SECURITY_DASHBOARD
    name: str = "dismiss_vulnerability"
    description: str = f"""Dismiss a security vulnerability in a GitLab project using GraphQL.

    {PROJECT_IDENTIFICATION_DESCRIPTION}

    The tool supports dismissing a vulnerability by ID, with a dismissal reason, and comment.
    The dismiss reason must be one of: {DISMISSAL_REASONS_DESCRIPTION}.
    If a dismissal reason is not given, you will need to ask for one.

    A comment explaining the reason for the dismissal is required and can be up to {MAX_VULNERABILITY_COMMENT_LENGTH:,} characters.
    If a comment is not given, you will need to ask for one.

    For example:
    - Dismiss a vulnerability for being a false positive:
        dismiss_vulnerability(
            vulnerability_id="gid://gitlab/Vulnerability/123",
            dismissal_reason="FALSE_POSITIVE",
            comment="Security review deemed this a false positive"
        )
    """
    args_schema: Type[BaseModel] = DismissVulnerabilityInput

    async def _execute(self, **kwargs: Any) -> str:
        vulnerability_id = kwargs.pop("vulnerability_id")
        comment = kwargs.pop("comment")
        dismissal_reason = kwargs.pop("dismissal_reason")

        # editorconfig-checker-disable
        # Build GraphQL mutation
        mutation = """
mutation($vulnerabilityId: VulnerabilityID!, $comment: String, $dismissalReason: VulnerabilityDismissalReason) {
    vulnerabilityDismiss(input: {
    id: $vulnerabilityId,
    comment: $comment,
    dismissalReason: $dismissalReason
    }) {
    errors
    vulnerability {
        id
        description
        state
        dismissedAt
        dismissalReason
    }
    }
}
"""
        # editorconfig-checker-enable

        # Ensure vulnerability_id has proper GraphQL format
        if not vulnerability_id.startswith("gid://gitlab/Vulnerability/"):
            vulnerability_id = f"gid://gitlab/Vulnerability/{vulnerability_id}"

        variables = {
            "vulnerabilityId": vulnerability_id,
            "comment": comment,
            "dismissalReason": dismissal_reason,
        }

        response = await self.gitlab_client.apost(
            path="/api/graphql",
            body=json.dumps({"query": mutation, "variables": variables}),
        )

        response = self._process_http_response(identifier="mutation", response=response)

        errors = response["data"]["vulnerabilityDismiss"]["errors"]
        if errors:
            raise ToolException(f"Mutation errors: {'; '.join(errors)}")

        return json.dumps(
            {"vulnerability": response["data"]["vulnerabilityDismiss"]["vulnerability"]}
        )

    def format_display_message(
        self, args: DismissVulnerabilityInput, _tool_response: Any = None
    ) -> str:
        return f"Dismiss vulnerability {args.vulnerability_id}"


_SECURITY_SCAN_PROFILE_GID_PREFIX = "gid://gitlab/Security::ScanProfile/"
_ATTACHABLE_DEFAULT_SCAN_PROFILE_KEYS = frozenset(
    {
        "sast",
        "secret_detection",
        "dependency_scanning",
        "skillguard",
        "skill_analyzer",
        "business_logic",
        "business_logic_security_review",
        "triage_and_remediation_conservative",
        "triage_and_remediation_standard",
        "triage_and_remediation_proactive",
    }
)


def _is_attachable_profile(profile_gid: str) -> bool:
    key = profile_gid.removeprefix(_SECURITY_SCAN_PROFILE_GID_PREFIX)
    return key.isdigit() or key in _ATTACHABLE_DEFAULT_SCAN_PROFILE_KEYS


_MAX_SCAN_PROFILE_ATTACH_TARGETS = 100
_MAX_SCAN_PROFILES_PER_ATTACH = 10


def _to_gid(value: str, prefix: str) -> str:
    return value if value.startswith("gid://") else f"{prefix}{value}"


def _attach_failure(profile_id: str, applied: list[str], error: str) -> str:
    return (
        f"Failed to attach {profile_id}: {error}. It may be partly applied. "
        f"Profiles already attached: {', '.join(applied) or 'none'}."
    )


def _id_preview(ids: list[str]) -> str:
    preview = ", ".join(ids[:3])
    return f"{preview} and {len(ids) - 3} more" if len(ids) > 3 else preview


_ATTACH_SECURITY_SCAN_PROFILE_MUTATION = """
mutation($input: SecurityScanProfileAttachInput!) {
    securityScanProfileAttach(input: $input) {
        errors
    }
}
"""

_ATTACH_ATTEMPT_EVENT = "Security scan profile attach attempt"
_ATTACH_RESULT_EVENT = "Security scan profile attach result"
_ATTACH_PARTIAL_REASON = "attach_errors"
_PROFILE_LIMIT_ERROR = "has reached the maximum limit of scan profiles"

_DESTRUCTIVE_MODE_NOTES = {
    "SET": " Removes other profiles of the same scan type from the targets.",
    "REPLACE": " Replaces existing profiles of the same scan type on the targets.",
}


class AttachSecurityScanProfileInput(BaseModel):
    security_scan_profile_ids: list[GitLabGlobalIdStr] = Field(
        min_length=1,
        max_length=_MAX_SCAN_PROFILES_PER_ATTACH,
        description="Global IDs of the scan profiles to attach, applied in order, for example "
        "['gid://gitlab/Security::ScanProfile/sast', 'gid://gitlab/Security::ScanProfile/12'].",
    )
    mode: Literal["SET", "REPLACE", "APPEND", "FILL_PROFILE_GAPS", "FILL_SCAN_GAPS"] = (
        Field(
            description="How the profile is attached relative to existing profiles of the same scan type. "
            "One of FILL_SCAN_GAPS, FILL_PROFILE_GAPS, REPLACE, APPEND or SET; see the tool description."
        )
    )
    project_ids: list[GitLabGlobalIdStr] = Field(
        default_factory=list,
        max_length=_MAX_SCAN_PROFILE_ATTACH_TARGETS,
        description="Project global IDs ('gid://gitlab/Project/1') or numeric IDs to attach the profile to.",
    )
    group_ids: list[GitLabGlobalIdStr] = Field(
        default_factory=list,
        max_length=_MAX_SCAN_PROFILE_ATTACH_TARGETS,
        description="Group global IDs ('gid://gitlab/Group/1') or numeric IDs. "
        "Attaches to every project in the group, in the background.",
    )

    @field_validator(
        "security_scan_profile_ids", "project_ids", "group_ids", mode="before"
    )
    @classmethod
    def coerce_to_list(cls, v: Any) -> Any:
        if isinstance(v, str):
            try:
                parsed = json.loads(v)
            except json.JSONDecodeError as e:
                raise ValueError(f"Invalid JSON string: {e}")
            if not isinstance(parsed, list):
                raise ValueError(
                    f"Expected JSON string to deserialize to a list, got {type(parsed).__name__}"
                )
            return parsed
        return v

    @field_validator("security_scan_profile_ids")
    @classmethod
    def validate_profile_ids(cls, v: list[str]) -> list[str]:
        for profile_id in v:
            profile_gid = _to_gid(profile_id, _SECURITY_SCAN_PROFILE_GID_PREFIX)
            if not _is_attachable_profile(profile_gid):
                raise ValueError(
                    f"Unsupported scan profile '{profile_gid}'. Default profiles must be one of: "
                    f"{', '.join(sorted(_ATTACHABLE_DEFAULT_SCAN_PROFILE_KEYS))}."
                )
        return v

    @model_validator(mode="after")
    def validate_targets(self) -> "AttachSecurityScanProfileInput":
        if not self.project_ids and not self.group_ids:
            raise ValueError("Provide at least one project ID or group ID.")
        if (
            len(self.project_ids) + len(self.group_ids)
            > _MAX_SCAN_PROFILE_ATTACH_TARGETS
        ):
            raise ValueError(
                f"Provide at most {_MAX_SCAN_PROFILE_ATTACH_TARGETS} project and group IDs combined."
            )
        return self


class AttachSecurityScanProfile(DuoBaseTool):
    name: str = "attach_security_scan_profile"
    description: str = """Attach one or more security scan profiles to projects and groups using GraphQL.

    Pass every profile to apply in one call, up to 10, so the user approves once. Each profile is applied
    to the same targets with the same mode, in order.

    Profiles are global IDs. Saved profiles have a numeric ID, for example
    'gid://gitlab/Security::ScanProfile/12'. GitLab default profiles use the scan type key, for example
    'gid://gitlab/Security::ScanProfile/sast'. Only these default profiles are allowed: 'sast',
    'secret_detection', 'dependency_scanning', 'business_logic', 'business_logic_security_review', 'skillguard' or
    'skill_analyzer' (Skill Analyzer), 'triage_and_remediation_conservative', 'triage_and_remediation_standard' and
    'triage_and_remediation_proactive'.

    `mode` is required:
    - FILL_SCAN_GAPS: attach only to projects with no profile of this type and no scan coverage for it.
    - FILL_PROFILE_GAPS: attach only to projects with no profile of this type, even if CI YAML already scans.
    - REPLACE: replace existing profiles of this type, only on projects that already have one.
    - APPEND: add the profile alongside existing profiles of this type.
    - SET: attach to all target projects and remove their other profiles of this type.
    Triage and remediation profiles need FILL_PROFILE_GAPS instead of FILL_SCAN_GAPS, which GitLab rejects for them.

    Pass at least one of `project_ids` or `group_ids`, up to 100 IDs in total.
    Group attaches run in the background: the response only confirms they were scheduled.

    Profiles are attached in order. When some projects already have the maximum number of scan profiles, the
    profile is still attached to the other targets: the tool lists those projects per profile in `profile_errors`
    and continues. Errors for projects in `group_ids` are not reported, because groups are attached in the
    background. On any other error the tool stops and reports the profiles already attached. The failed profile
    may be partly applied.

    For example:
    - Fill SAST and Secret Detection gaps across a group:
        attach_security_scan_profile(
            security_scan_profile_ids=[
                "gid://gitlab/Security::ScanProfile/sast",
                "gid://gitlab/Security::ScanProfile/secret_detection",
            ],
            mode="FILL_SCAN_GAPS",
            group_ids=["gid://gitlab/Group/42"]
        )
    """
    args_schema: Type[BaseModel] = AttachSecurityScanProfileInput

    async def _execute(self, **kwargs: Any) -> str:
        args = AttachSecurityScanProfileInput.model_validate(kwargs)
        if not supports_security_scan_profile_attach_modes():
            raise ToolException(
                "Attaching security scan profiles requires GitLab 19.6 or later."
            )

        profile_ids = [
            _to_gid(pid, _SECURITY_SCAN_PROFILE_GID_PREFIX)
            for pid in args.security_scan_profile_ids
        ]
        project_ids = [
            _to_gid(pid, "gid://gitlab/Project/") for pid in args.project_ids
        ]
        group_ids = [_to_gid(gid, "gid://gitlab/Group/") for gid in args.group_ids]

        applied: list[str] = []
        profile_errors: dict[str, list[str]] = {}
        for profile_id in profile_ids:
            reason, errors = await self._attach(
                {
                    "securityScanProfileId": profile_id,
                    "projectIds": project_ids,
                    "groupIds": group_ids,
                    "mode": args.mode,
                }
            )
            self._log_attach(_ATTACH_ATTEMPT_EVENT, args, reason, profile_id=profile_id)
            if reason == _ATTACH_PARTIAL_REASON:
                profile_errors[profile_id] = errors
            elif reason:
                self._log_attach(
                    _ATTACH_RESULT_EVENT, args, reason, applied_profile_ids=applied
                )
                raise ToolException(
                    _attach_failure(profile_id, applied, "; ".join(errors))
                )
            applied.append(profile_id)

        self._log_attach(
            _ATTACH_RESULT_EVENT,
            args,
            _ATTACH_PARTIAL_REASON if profile_errors else None,
            applied_profile_ids=applied,
        )
        result: dict[str, Any] = {
            "attached_profile_ids": applied,
            "scheduled_for_groups": bool(group_ids),
        }
        if profile_errors:
            result["profile_errors"] = profile_errors
        return json.dumps(result)

    async def _attach(
        self, attach_input: dict[str, Any]
    ) -> tuple[Optional[str], list[str]]:
        try:
            response = self._process_http_response(
                identifier="mutation",
                response=await self.gitlab_client.apost(
                    path="/api/graphql",
                    body=json.dumps(
                        {
                            "query": _ATTACH_SECURITY_SCAN_PROFILE_MUTATION,
                            "variables": {"input": attach_input},
                        }
                    ),
                ),
            )
        except ToolException as e:
            return "http_error", [str(e)]
        except Exception as e:  # pylint: disable=broad-exception-caught
            log_exception(
                e, extra={"context": _ATTACH_ATTEMPT_EVENT, "tool": self.name}
            )
            return "request_error", [str(e) or type(e).__name__]

        attach = (response.get("data") or {}).get("securityScanProfileAttach") or {}
        graphql_errors = [
            str(error.get("message", error)) for error in response.get("errors") or []
        ]
        if graphql_errors:
            return "graphql_error", graphql_errors
        if not attach:
            return "no_result", ["no result returned"]
        attach_errors = attach.get("errors") or []
        if not attach_errors:
            return None, []
        partial = all(_PROFILE_LIMIT_ERROR in error for error in attach_errors)
        return (_ATTACH_PARTIAL_REASON if partial else "attach_error"), attach_errors

    def _log_attach(
        self,
        event: str,
        args: AttachSecurityScanProfileInput,
        reason: Optional[str],
        **fields: Any,
    ) -> None:
        if reason == _ATTACH_PARTIAL_REASON:
            outcome = "partial"
        else:
            outcome = "failure" if reason else "success"
        (log.warning if reason else log.info)(
            event,
            tool=self.name,
            mode=args.mode,
            project_count=len(args.project_ids),
            group_count=len(args.group_ids),
            outcome=outcome,
            reason=reason,
            **fields,
        )

    def format_display_message(
        self, args: AttachSecurityScanProfileInput, _tool_response: Any = None
    ) -> str:
        targets = " and ".join(
            f"{len(ids)} {noun} ({_id_preview(ids)})"
            for noun, ids in (
                ("projects", args.project_ids),
                ("groups", args.group_ids),
            )
            if ids
        )
        return (
            f"Attach scan profiles {', '.join(args.security_scan_profile_ids)} ({args.mode}) "
            f"to {targets}.{_DESTRUCTIVE_MODE_NOTES.get(args.mode, '')}"
        )


class CreateVulnerabilityIssueInput(BaseModel):
    project_full_path: ProjectFullPath = Field(
        description=PROJECT_FULL_PATH_FIELD_DESCRIPTION,
    )
    vulnerability_ids: VulnerabilityIdList = Field(
        description="Array of vulnerability IDs that will be linked to the created issue. "
        f"{VULNERABILITY_IDS_LIMIT_DESCRIPTION}"
    )

    @field_validator("vulnerability_ids", mode="before")
    @classmethod
    def coerce_to_list(cls, v: Any) -> Any:
        if isinstance(v, str):
            try:
                parsed = json.loads(v)
                if not isinstance(parsed, list):
                    raise ValueError(
                        f"Expected JSON string to deserialize to a list, got {type(parsed).__name__}"
                    )
                return parsed
            except json.JSONDecodeError as e:
                raise ValueError(f"Invalid JSON string: {e}")
        return v


class CreateVulnerabilityIssue(DuoBaseTool):
    tier_check_licensed_feature: ClassVar[str] = LICENSED_FEATURE_SECURITY_DASHBOARD
    name: str = "create_vulnerability_issue"
    description: str = f"""Create a GitLab issue linked to security vulnerabilities in a GitLab project using GraphQL.

    {PROJECT_IDENTIFICATION_DESCRIPTION}

    The tool supports creating a GitLab issue linked to vulnerabilities by ID.
    Up to 100 IDs of vulnerabilities can be provided.

    For example:
    - Create an issue for project ID 1 linked with vulnerabilities with ID 2 and 3:
        create_vulnerability_issue(
            project_full_path="namespace/project",
            vulnerability_ids=["gid://gitlab/Vulnerability/2", "gid://gitlab/Vulnerability/3"]
        )
    """
    args_schema: Type[BaseModel] = CreateVulnerabilityIssueInput

    async def _execute(self, **kwargs: Any) -> str:
        project_full_path = kwargs.pop("project_full_path")
        vulnerability_ids = kwargs.pop("vulnerability_ids")

        project_query = """
        query($projectFullPath: ID!) {
            project(fullPath: $projectFullPath) {
                id
            }
        }
        """

        project_variables = {"projectFullPath": project_full_path}

        project_response = await self.gitlab_client.apost(
            path="/api/graphql",
            body=json.dumps({"query": project_query, "variables": project_variables}),
        )

        project_response = self._process_http_response(
            identifier="query", response=project_response
        )

        if not project_response or "data" not in project_response:
            raise ToolException(
                f"Invalid GraphQL response for project: {project_full_path}"
            )

        project_data = project_response.get("data", {}).get("project")
        if not project_data:
            raise ToolException(
                f"Project not found or access denied: {project_full_path}"
            )

        project_id = project_data["id"]

        mutation = """
        mutation($vulnerabilityIds: [VulnerabilityID!]!, $projectId: ProjectID!) {
            vulnerabilitiesCreateIssue(input: { project: $projectId, vulnerabilityIds: $vulnerabilityIds }) {
                issue {
                    id,
                    title,
                    name
                }
                errors
            }
        }
        """

        vulnerability_ids = [
            (
                f"gid://gitlab/Vulnerability/{vid}"
                if not str(vid).startswith("gid://gitlab/Vulnerability/")
                else str(vid)
            )
            for vid in vulnerability_ids
        ]

        variables = {"projectId": project_id, "vulnerabilityIds": vulnerability_ids}

        response = await self.gitlab_client.apost(
            path="/api/graphql",
            body=json.dumps({"query": mutation, "variables": variables}),
        )

        response = self._process_http_response(identifier="mutation", response=response)

        if (
            not response
            or "data" not in response
            or "vulnerabilitiesCreateIssue" not in response["data"]
        ):
            raise ToolException("Invalid GraphQL response")

        errors = response["data"]["vulnerabilitiesCreateIssue"]["errors"]
        if errors:
            raise ToolException(f"Mutation errors: {'; '.join(errors)}")

        return json.dumps(
            {"issue": response["data"]["vulnerabilitiesCreateIssue"]["issue"]}
        )

    def format_display_message(
        self, args: CreateVulnerabilityIssueInput, _tool_response: Any = None
    ) -> str:
        return f"Create issue for vulnerabilities in project {args.project_full_path}"


class LinkVulnerabilityToIssueInput(BaseModel):
    issue_id: GitLabGlobalIdStr = Field(
        description=f"ID of the issue to link to. {ID_LENGTH_DESCRIPTION}"
    )
    vulnerability_ids: VulnerabilityIdList = Field(
        description="Array of vulnerability IDs to link to the given issue. "
        f"{VULNERABILITY_IDS_LIMIT_DESCRIPTION}"
    )


class LinkVulnerabilityToIssue(DuoBaseTool):
    tier_check_licensed_feature: ClassVar[str] = LICENSED_FEATURE_SECURITY_DASHBOARD
    name: str = "link_vulnerability_to_issue"
    description: str = f"""Link a GitLab issue to security vulnerabilities in a GitLab project using GraphQL.

    {PROJECT_IDENTIFICATION_DESCRIPTION}

    The tool supports linking a GitLab issue to vulnerabilities by ID.
    Up to 100 IDs of vulnerabilities can be provided.

    For example:
    - Link issue with ID 1 to a vulnerabilities with ID 23 and 10:
        link_vulnerability_to_issue(
            issue_id="gid://gitlab/Issue/1",
            vulnerability_ids=["gid://gitlab/Vulnerability/23", "gid://gitlab/Vulnerability/10"]
        )
    """
    args_schema: Type[BaseModel] = LinkVulnerabilityToIssueInput

    async def _execute(self, **kwargs: Any) -> str:
        issue_id = kwargs.pop("issue_id")
        vulnerability_ids = kwargs.pop("vulnerability_ids")

        # editorconfig-checker-disable
        # Build GraphQL mutation
        mutation = """
        mutation($vulnerabilityIds: [VulnerabilityID!]!, $issueId: IssueID!) {
          vulnerabilityIssueLinkCreate(input: { issueId: $issueId, vulnerabilityIds: $vulnerabilityIds }) {
            issueLinks {
              id
              issue {
                id,
                title,
                name
              }
              linkType
            }
            errors
          }
        }
        """
        # editorconfig-checker-enable

        # Ensure vulnerability_ids have proper GraphQL format
        vulnerability_ids = [
            (
                f"gid://gitlab/Vulnerability/{vid}"
                if not str(vid).startswith("gid://gitlab/Vulnerability/")
                else str(vid)
            )
            for vid in vulnerability_ids
        ]

        issue_id = (
            f"gid://gitlab/Issue/{issue_id}"
            if not str(issue_id).startswith("gid://gitlab/Issue/")
            else str(issue_id)
        )

        variables = {"issueId": issue_id, "vulnerabilityIds": vulnerability_ids}

        response = await self.gitlab_client.apost(
            path="/api/graphql",
            body=json.dumps({"query": mutation, "variables": variables}),
        )

        response = self._process_http_response(identifier="mutation", response=response)

        errors = response["data"]["vulnerabilityIssueLinkCreate"]["errors"]
        if errors:
            raise ToolException(f"Mutation errors: {'; '.join(errors)}")

        return json.dumps(
            {
                "issueLinks": response["data"]["vulnerabilityIssueLinkCreate"][
                    "issueLinks"
                ]
            }
        )

    def format_display_message(
        self, args: LinkVulnerabilityToIssueInput, _tool_response: Any = None
    ) -> str:
        return f"Link issue to vulnerability {args.vulnerability_ids}"


class LinkVulnerabilityToMergeRequestInput(BaseModel):
    vulnerability_id: GitLabGlobalIdStr = Field(
        description=f"ID of the vulnerability to link to the merge request. {ID_LENGTH_DESCRIPTION}"
    )
    merge_request_id: GitLabGlobalIdStr = Field(
        description=f"ID of the merge request to link to the vulnerability. {ID_LENGTH_DESCRIPTION}"
    )

    @field_validator("vulnerability_id", "merge_request_id", mode="before")
    @classmethod
    def coerce_to_string(cls, v):
        return str(v)


class LinkVulnerabilityToMergeRequest(DuoBaseTool):
    tier_check_licensed_feature: ClassVar[str] = LICENSED_FEATURE_SECURITY_DASHBOARD
    name: str = "link_vulnerability_to_merge_request"
    description: str = f"""Link a security vulnerability to a merge request in a GitLab project using GraphQL.

    {PROJECT_IDENTIFICATION_DESCRIPTION}

    The tool supports linking a vulnerability to a merge request by their respective IDs.
    This creates a relationship between the vulnerability and the merge request that addresses it.
    The Merge Request ID used is the global ID, not the IID.

    The merge request ID given must include `gid://gitlab/MergeRequest/` in the prefix.
    If the ID does not include `gid://gitlab/MergeRequest/` in the prefix:
        - ASK THE USER WHAT THEY HAVE GIVEN YOU
        - If they have given you the MR IID (which is what is shown in the UI), fetch the ID

    For example:
    - Link vulnerability with ID 123 to merge request with ID 456 (IID 245):
        link_vulnerability_to_merge_request(
            vulnerability_id="gid://gitlab/Vulnerability/123",
            merge_request_id="gid://gitlab/MergeRequest/456"
        )
    """
    args_schema: Type[BaseModel] = LinkVulnerabilityToMergeRequestInput

    async def _execute(self, **kwargs: Any) -> str:
        version_18_5 = Version("18.5.0")

        gl_version = Version(gitlab_version.get())  # type: ignore[arg-type]
        if gl_version < version_18_5:
            raise ToolException(
                "This tool is not available, it requires GitLab 18.5 or later."
            )

        vulnerability_id = str(kwargs.pop("vulnerability_id"))
        merge_request_id = str(kwargs.pop("merge_request_id"))

        # Ensure vulnerability_id has proper GraphQL format
        if not vulnerability_id.startswith("gid://gitlab/Vulnerability/"):
            vulnerability_id = f"gid://gitlab/Vulnerability/{vulnerability_id}"

        # Ensure merge_request_id has proper GraphQL format
        if not merge_request_id.startswith("gid://gitlab/MergeRequest/"):
            merge_request_id = f"gid://gitlab/MergeRequest/{merge_request_id}"

        # editorconfig-checker-disable
        # Build GraphQL mutation
        mutation = """
        mutation($vulnerabilityId: VulnerabilityID!, $mergeRequestId: MergeRequestID!) {
          vulnerabilityLinkMergeRequest(input: {
            vulnerabilityId: $vulnerabilityId,
            mergeRequestId: $mergeRequestId
          }) {
            vulnerability {
              id
              mergeRequests {
                nodes {
                  id
                  title
                }
              }
            }
            errors
          }
        }
        """
        # editorconfig-checker-enable

        variables = {
            "vulnerabilityId": vulnerability_id,
            "mergeRequestId": merge_request_id,
        }

        response = await self.gitlab_client.apost(
            path="/api/graphql",
            body=json.dumps({"query": mutation, "variables": variables}),
        )

        response = self._process_http_response(identifier="mutation", response=response)

        errors = response["data"]["vulnerabilityLinkMergeRequest"]["errors"]
        if errors:
            raise ToolException(f"Mutation errors: {'; '.join(errors)}")

        return json.dumps(
            {
                "vulnerability": response["data"]["vulnerabilityLinkMergeRequest"][
                    "vulnerability"
                ]
            }
        )

    def format_display_message(
        self, args: LinkVulnerabilityToMergeRequestInput, _tool_response: Any = None
    ) -> str:
        return f"Link vulnerability {args.vulnerability_id} to merge request {args.merge_request_id}"


class ConfirmVulnerabilityInput(BaseModel):
    vulnerability_id: GitLabGlobalIdStr = Field(
        description="The ID of the vulnerability to be confirmed "
        "(e.g., either digit ids like '123' or gid like 'gid://gitlab/Vulnerability/123'). "
        f"{ID_LENGTH_DESCRIPTION}",
    )
    comment: Optional[VulnerabilityComment] = Field(
        default=None,
        description=f"Comment explaining why the vulnerability was confirmed. {COMMENT_LENGTH_DESCRIPTION}",
    )


class ConfirmVulnerability(DuoBaseTool):
    tier_check_licensed_feature: ClassVar[str] = LICENSED_FEATURE_SECURITY_DASHBOARD
    name: str = "confirm_vulnerability"
    description: str = """Confirm a security vulnerability in a GitLab project.

This tool marks a vulnerability as confirmed, changing its state to CONFIRMED.
This is typically done when a security team has verified that the vulnerability is a real issue
that needs to be addressed.
"""
    args_schema: Type[BaseModel] = ConfirmVulnerabilityInput

    async def _execute(self, **kwargs: Any) -> str:
        vulnerability_id = kwargs.pop("vulnerability_id")
        comment = kwargs.pop("comment", None)

        # Build GraphQL mutation
        mutation = """
mutation($vulnerabilityId: VulnerabilityID!, $comment: String) {
    vulnerabilityConfirm(input: { id: $vulnerabilityId, comment: $comment }) {
    vulnerability {
        id
        state
        title
        severity
        reportType
    }
    errors
    }
}
"""

        # Ensure vulnerability_id has proper GraphQL format
        if not vulnerability_id.startswith("gid://gitlab/Vulnerability/"):
            vulnerability_id = f"gid://gitlab/Vulnerability/{vulnerability_id}"

        variables = {
            "vulnerabilityId": vulnerability_id,
            "comment": comment,
        }

        response = await self.gitlab_client.apost(
            path="/api/graphql",
            body=json.dumps({"query": mutation, "variables": variables}),
        )

        response = self._process_http_response(identifier="mutation", response=response)

        mutation_result = response["data"]["vulnerabilityConfirm"]

        if mutation_result["errors"]:
            raise ToolException(f"GraphQL errors: {mutation_result['errors']}")

        return json.dumps(
            {
                "vulnerability": mutation_result["vulnerability"],
                "success": True,
                "message": "Vulnerability confirmed successfully",
            }
        )

    def format_display_message(
        self, args: ConfirmVulnerabilityInput, _tool_response: Any = None
    ) -> str | None:
        return f"Confirm vulnerability {args.vulnerability_id}"


class RevertToDetectedVulnerabilityInput(BaseModel):
    vulnerability_id: GitLabGlobalIdStr = Field(
        description="The ID of the vulnerability to revert to detected state "
        f"(e.g., 'gid://gitlab/Vulnerability/123'). {ID_LENGTH_DESCRIPTION}",
    )
    comment: Optional[VulnerabilityComment] = Field(
        default=None,
        description="Optional comment explaining why the vulnerability was reverted to detected state. "
        f"{COMMENT_LENGTH_DESCRIPTION}",
    )


class RevertToDetectedVulnerability(DuoBaseTool):
    tier_check_licensed_feature: ClassVar[str] = LICENSED_FEATURE_SECURITY_DASHBOARD
    name: str = "revert_to_detected_vulnerability"
    description: str = f"""Revert a vulnerability's state back to 'detected' status in GitLab using GraphQL.

    The vulnerability is identified by its GitLab internal ID, which can be obtained from the
    list_vulnerabilities tool. An optional comment of up to {MAX_VULNERABILITY_COMMENT_LENGTH:,} characters can be
    provided to explain the reason for reverting.

    For example:
    - Revert a vulnerability without comment:
        revert_to_detected_vulnerability(vulnerability_id="gid://gitlab/Vulnerability/123")
    - Revert with explanation:
        revert_to_detected_vulnerability(vulnerability_id="gid://gitlab/Vulnerability/123", comment="Reverting for re-assessment after code changes")
    """
    args_schema: Type[BaseModel] = RevertToDetectedVulnerabilityInput

    async def _execute(self, **kwargs: Any) -> str:
        vulnerability_id = kwargs.pop("vulnerability_id")
        comment = kwargs.pop("comment", None)

        # editorconfig-checker-disable
        # Build GraphQL mutation

        mutation = """
        mutation($vulnerabilityId: VulnerabilityID!, $comment: String) {
          vulnerabilityRevertToDetected(input: {
            id: $vulnerabilityId
            comment: $comment
          }) {
            errors
            vulnerability {
              id
              title
              state
              severity
            }
          }
        }
        """
        # editorconfig-checker-enable

        variables = {
            "vulnerabilityId": vulnerability_id,
        }

        if comment:
            variables["comment"] = comment

        response = await self.gitlab_client.apost(
            path="/api/graphql",
            body=json.dumps({"query": mutation, "variables": variables}),
        )

        response = self._process_http_response(identifier="mutation", response=response)

        mutation_result = response["data"]["vulnerabilityRevertToDetected"]

        if mutation_result["errors"]:
            raise ToolException(f"Mutation errors: {mutation_result['errors']}")

        return json.dumps(
            {
                "vulnerability": mutation_result["vulnerability"],
                "status": "reverted_to_detected",
            }
        )

    def format_display_message(
        self, args: RevertToDetectedVulnerabilityInput, _tool_response: Any = None
    ) -> str:
        base_message = f"Revert vulnerability {args.vulnerability_id} to detected state"

        if args.comment:
            display_comment = (
                args.comment if len(args.comment) <= 100 else f"{args.comment[:97]}..."
            )
            return f"{base_message} - Reason: {display_comment}"

        return base_message


def _require_scan_coverage_tools_support(action: str) -> None:
    if not supports_security_scan_coverage_tools():
        raise ToolException(f"{action} requires GitLab 19.7 or later.")


def _triage_unavailable(reason: str) -> dict[str, Any]:
    return {
        "available": False,
        "reason": f"Triage and remediation coverage is unavailable: {reason}.",
    }


def _parse_triage_coverage(response: Any, target_type: str) -> dict[str, Any]:
    if errors := response.get("errors"):
        return _triage_unavailable("; ".join(parse_graphql_errors(errors)))

    target = (response.get("data") or {}).get(target_type) or {}
    if target_type == "group":
        coverage = target.get("triageAndRemediationCoverageCounters")
        flow_statuses = target.get("triageAndRemediationFlowStatuses")
    else:
        coverage = (target.get("triageAndRemediationCoverage") or {}).get(
            "capabilities"
        )
        flow_statuses = (target.get("group") or {}).get(
            "triageAndRemediationFlowStatuses"
        )
    if coverage is None or flow_statuses is None:
        return _triage_unavailable(f"not available for this {target_type}")

    if target_type == "group":
        triage: dict[str, Any] = {
            "available": True,
            "enabled_count": coverage["enabledCount"],
            "not_enabled_count": coverage["notEnabledCount"],
            "needs_attention_count": coverage["needsAttentionCount"],
            "flow_missing_count": coverage["flowMissingCount"],
        }
    else:
        triage = {
            "available": True,
            "capabilities": [
                {
                    "trigger_type": c["triggerType"],
                    "enabled": c["enabled"],
                    "run_mode": c.get("runMode"),
                    "flow_status": c["flowStatus"],
                }
                for c in coverage
            ],
        }
    triage["flow_statuses"] = [
        {
            "trigger_type": f["triggerType"],
            "flow_status": f["flowStatus"],
            "flow_name": f.get("flowName"),
        }
        for f in flow_statuses
    ]
    triage["flows_ready"] = bool(flow_statuses) and all(
        f["flowStatus"] in _TRIAGE_FLOW_STATUSES_READY for f in flow_statuses
    )
    return triage


def _scan_coverage_graphql_data(response: Any) -> dict[str, Any]:
    if errors := response.get("errors"):
        raise ToolException(
            f"GraphQL errors: {'; '.join(parse_graphql_errors(errors))}"
        )
    return response.get("data") or {}


_SCAN_COVERAGE_SCANNERS = (
    ("SAST", "SAST", "SAST"),
    # SECRET_DETECTION aggregates pipeline secret detection and push protection, which a Secret Detection profile enables.
    ("SECRET_DETECTION", "Secret Detection", "SECRET_DETECTION"),
    ("DEPENDENCY_SCANNING", "Dependency Scanning", "DEPENDENCY_SCANNING"),
)
_SCAN_COVERAGE_AI_SCANNERS = (
    ("BUSINESS_LOGIC", "Business Logic", "BUSINESS_LOGIC"),
    ("SKILL_ANALYZER", "Skill Analyzer", "SKILL_ANALYZER"),
)
_SCAN_TYPE_ALIASES = {"SKILLGUARD": "SKILL_ANALYZER"}
_SCAN_COVERAGE_PROJECT_COVERED_STATUSES = frozenset({"SUCCESS", "FAILED", "STALE"})
_SCAN_COVERAGE_EXCLUDED_OTHER_TYPES = frozenset(
    {
        analyzer_type
        for _, _, analyzer_type in _SCAN_COVERAGE_SCANNERS + _SCAN_COVERAGE_AI_SCANNERS
    }
    | {"DEPENDENCY_SCANNING_POST_PROCESSING"}
)
_SCAN_COVERAGE_OTHER_NAMES = {
    "SAST_ADVANCED": "Advanced SAST",
    "SAST_IAC": "Infrastructure as Code scanning",
    "DAST": "DAST",
    "CONTAINER_SCANNING": "Container Scanning",
    "CONTAINER_SCANNING_PIPELINE_BASED": "Pipeline container scanning",
    "CONTAINER_SCANNING_FOR_REGISTRY": "Container scanning for registry",
    "SECRET_DETECTION_PIPELINE_BASED": "Pipeline secret detection",
    "SECRET_DETECTION_SECRET_PUSH_PROTECTION": "Secret push protection",
    "COVERAGE_FUZZING": "Coverage-guided fuzzing",
    "API_FUZZING": "API fuzzing",
    "CLUSTER_IMAGE_SCANNING": "Operational container scanning",
}

_GET_SECURITY_SCAN_COVERAGE_QUERY = """
query SecurityScanCoverage($fullPath: ID!) {
    group(fullPath: $fullPath) {
        id
        name
        fullPath
        analyzerStatuses { analyzerType success failure stale totalProjectsCount }
    }
    project(fullPath: $fullPath) {
        id
        name
        fullPath
        analyzerStatuses { analyzerType status }
    }
}
"""

_TRIAGE_FLOW_STATUSES_READY = frozenset({"AVAILABLE", "NOT_APPLICABLE"})

# Business Logic and Skill Analyzer profiles run only when their foundational flow is turned on.
# SkillGuard names in this file are temporary:
# https://gitlab.com/gitlab-org/modelops/applied-ml/code-suggestions/ai-assist/-/work_items/4725
_AI_SCANNER_FLOWS = {
    "BUSINESS_LOGIC": (
        frozenset({"bl_security/experimental"}),
        "Business Logic Security Scan",
    ),
    "SKILL_ANALYZER": (
        frozenset({"skillguard_scan/v1", "skill_analyzer/v1"}),
        "Skill Analyzer Security Scan",
    ),
}

_GET_GROUP_FOUNDATIONAL_FLOWS_QUERY = """
query GroupFoundationalFlows($fullPath: ID!) {
    group(fullPath: $fullPath) {
        duoWorkflowStatusCheck { foundationalFlowsEnabled enabledFoundationalFlows }
    }
}
"""

_GET_PROJECT_FOUNDATIONAL_FLOWS_QUERY = """
query ProjectFoundationalFlows($fullPath: ID!) {
    project(fullPath: $fullPath) {
        duoWorkflowStatusCheck { foundationalFlowsEnabled enabledFoundationalFlows }
    }
}
"""

_GET_GROUP_TRIAGE_COVERAGE_QUERY = """
query GroupTriageCoverage($fullPath: ID!) {
    group(fullPath: $fullPath) {
        triageAndRemediationCoverageCounters { enabledCount notEnabledCount needsAttentionCount flowMissingCount }
        triageAndRemediationFlowStatuses { triggerType flowStatus flowName }
    }
}
"""

_GET_PROJECT_TRIAGE_COVERAGE_QUERY = """
query ProjectTriageCoverage($fullPath: ID!) {
    project(fullPath: $fullPath) {
        triageAndRemediationCoverage { capabilities { triggerType enabled runMode flowStatus } }
        group { triageAndRemediationFlowStatuses { triggerType flowStatus flowName } }
    }
}
"""

_LIST_GROUP_SECURITY_SCAN_PROFILES_QUERY = """
query SecurityScanProfiles($fullPath: ID!) {
    group(fullPath: $fullPath) {
        fullPath
        availableSecurityScanProfiles { id name description scanType gitlabRecommended }
    }
}
"""

_LIST_PROJECT_SECURITY_SCAN_PROFILES_QUERY = """
query SecurityScanProfiles($fullPath: ID!) {
    project(fullPath: $fullPath) {
        group {
            fullPath
            availableSecurityScanProfiles { id name description scanType gitlabRecommended }
        }
    }
}
"""


class SecurityScanFullPathInput(BaseModel):
    full_path: str = Field(
        min_length=1,
        max_length=MAX_PROJECT_FULL_PATH_LENGTH,
        description="Full path of the GitLab group or project, for example 'my-group' or 'my-group/my-project'. "
        f"Maximum {MAX_PROJECT_FULL_PATH_LENGTH} characters.",
    )

    @field_validator("full_path")
    @classmethod
    def normalize_full_path(cls, v: str) -> str:
        path = v.strip("/")
        if not path or "://" in path or ".." in path:
            raise ValueError(
                "Pass the full path of a group or project, not a URL or relative path."
            )
        return path


class ListSecurityScanProfilesInput(SecurityScanFullPathInput):
    target_type: Literal["group", "project"] = Field(
        description="Whether `full_path` is a group or a project. Use `target.type` from get_security_scan_coverage."
    )


class GetSecurityScanCoverage(DuoBaseTool):
    name: str = "get_security_scan_coverage"
    description: str = """Get security scan coverage for a group or project.

    `scanners` holds SAST, Secret Detection and Dependency Scanning, the scan types that scan profiles cover.
    `target` has the group or project `id`, `name`, `full_path` and `type`.
    `ai_scanners` always holds Business Logic and Skill Analyzer, each with the foundational flow it needs
    (`flow_name`) and whether that flow is turned on (`flow_enabled`, null when it cannot be read).
    `other_scanners` holds the other scanners GitLab reports, such as Container Scanning, DAST and
    Secret push protection, but only those that cover at least one project. `fully_covered` only looks
    at `scanners`.
    `triage` holds Triage and Remediation coverage and whether its AI flows are ready (`flows_ready`).
    When it cannot be read, it has `available: false` and a `reason`.

    For a group, each entry has how many projects are covered, how many of those failed or are stale,
    the total, and the percentage.
    For a project, each entry has whether it is covered and its status.
    A project counts as covered when the scanner ran, whether it succeeded, failed or is stale.

    For example:
        get_security_scan_coverage(full_path="my-group")
    """
    args_schema: Type[BaseModel] = SecurityScanFullPathInput

    async def _execute(self, **kwargs: Any) -> str:
        full_path = kwargs["full_path"]
        _require_scan_coverage_tools_support("Reading security scan coverage")

        response = await self.gitlab_client.apost(
            path="/api/graphql",
            body=json.dumps(
                {
                    "query": _GET_SECURITY_SCAN_COVERAGE_QUERY,
                    "variables": {"fullPath": full_path},
                }
            ),
        )
        data = _scan_coverage_graphql_data(
            self._process_http_response(identifier="query", response=response)
        )

        target_type = "group" if data.get("group") else "project"
        target = data.get(target_type)
        if not target:
            raise ToolException(
                f"No group or project found at {full_path}, or you do not have access to it."
            )

        statuses = target.get("analyzerStatuses")
        if statuses is None:
            raise ToolException(
                f"Scan coverage is unavailable for {full_path}: it needs the Ultimate security inventory "
                "and access to it."
            )
        statuses = [
            {
                **row,
                "analyzerType": _SCAN_TYPE_ALIASES.get(
                    row["analyzerType"], row["analyzerType"]
                ),
            }
            for row in statuses
        ]

        if target_type == "group":
            scanners, ai_scanners, other_scanners = self._group_coverage(statuses)
            fully_covered = all(
                s["total_projects"] > 0 and s["projects_without_coverage"] == 0
                for s in scanners
            )
        else:
            scanners, ai_scanners, other_scanners = self._project_coverage(statuses)
            fully_covered = all(s["covered"] for s in scanners)

        ai_scanners_with_flows, triage = await asyncio.gather(
            self._with_flows(ai_scanners, target_type, full_path),
            self._triage_coverage(target_type, full_path),
        )

        return json.dumps(
            {
                "target": {
                    "type": target_type,
                    "id": target["id"],
                    "name": target.get("name"),
                    "full_path": target["fullPath"],
                },
                "fully_covered": fully_covered,
                "scanners": scanners,
                "ai_scanners": ai_scanners_with_flows,
                "other_scanners": other_scanners,
                "triage": triage,
            }
        )

    async def _with_flows(
        self, ai_scanners: list[dict[str, Any]], target_type: str, full_path: str
    ) -> list[dict[str, Any]]:
        enabled_flows = await self._enabled_flows(target_type, full_path)
        result = []
        for scanner in ai_scanners:
            refs, flow_name = _AI_SCANNER_FLOWS[scanner["scan_type"]]
            result.append(
                {
                    **scanner,
                    "flow_name": flow_name,
                    "flow_enabled": (
                        None
                        if enabled_flows is None
                        else not refs.isdisjoint(enabled_flows)
                    ),
                }
            )
        return result

    async def _enabled_flows(
        self, target_type: str, full_path: str
    ) -> Optional[set[str]]:
        if not supports_security_triage_coverage():
            return None

        try:
            response = self._process_http_response(
                identifier="query",
                logger=log,
                response=await self.gitlab_client.apost(
                    path="/api/graphql",
                    body=json.dumps(
                        {
                            "query": (
                                _GET_GROUP_FOUNDATIONAL_FLOWS_QUERY
                                if target_type == "group"
                                else _GET_PROJECT_FOUNDATIONAL_FLOWS_QUERY
                            ),
                            "variables": {"fullPath": full_path},
                        }
                    ),
                ),
            )
            status = ((response.get("data") or {}).get(target_type) or {}).get(
                "duoWorkflowStatusCheck"
            )
            if response.get("errors") or status is None:
                return None
            flows_enabled = status.get("foundationalFlowsEnabled")
            if not flows_enabled:
                return None if flows_enabled is None else set()
            return set(status.get("enabledFoundationalFlows") or [])
        except ToolException:
            return None
        except Exception as e:  # pylint: disable=broad-exception-caught
            log_exception(e, extra={"context": "Foundational flows", "tool": self.name})
            return None

    async def _triage_coverage(
        self, target_type: str, full_path: str
    ) -> dict[str, Any]:
        if not supports_security_triage_coverage():
            return _triage_unavailable("requires GitLab 19.8 or later")

        query = (
            _GET_GROUP_TRIAGE_COVERAGE_QUERY
            if target_type == "group"
            else _GET_PROJECT_TRIAGE_COVERAGE_QUERY
        )
        try:
            return _parse_triage_coverage(
                self._process_http_response(
                    identifier="query",
                    logger=log,
                    response=await self.gitlab_client.apost(
                        path="/api/graphql",
                        body=json.dumps(
                            {
                                "query": query,
                                "variables": {"fullPath": full_path},
                            }
                        ),
                    ),
                ),
                target_type,
            )
        except ToolException:
            return _triage_unavailable("the request failed")
        except Exception as e:  # pylint: disable=broad-exception-caught
            log_exception(e, extra={"context": "Triage coverage", "tool": self.name})
            return _triage_unavailable("an unexpected error occurred")

    @staticmethod
    def _other_rows(statuses: list[dict[str, Any]]) -> list[tuple[str, str, Any]]:
        return [
            (
                row["analyzerType"],
                _SCAN_COVERAGE_OTHER_NAMES.get(
                    row["analyzerType"], row["analyzerType"].replace("_", " ").title()
                ),
                row,
            )
            for row in statuses
            if row["analyzerType"] not in _SCAN_COVERAGE_EXCLUDED_OTHER_TYPES
        ]

    @classmethod
    def _group_coverage(
        cls, statuses: list[dict[str, Any]]
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
        def entry(
            scan_type: str, name: str, row: Optional[dict[str, Any]]
        ) -> dict[str, Any]:
            if row:
                failed = row.get("failure") or 0
                stale = row.get("stale") or 0
                covered = (row.get("success") or 0) + failed + stale
                total = row.get("totalProjectsCount") or 0
            else:
                covered, failed, stale, total = 0, 0, 0, fallback_total
            return {
                "scan_type": scan_type,
                "name": name,
                "covered_projects": covered,
                "failed_projects": failed,
                "stale_projects": stale,
                "total_projects": total,
                "projects_without_coverage": max(total - covered, 0),
                "percent_covered": 100 * covered // total if total else 0,
            }

        rows = {row["analyzerType"]: row for row in statuses}
        # A scanner with no row still has the group's project count on the other rows.
        fallback_total = next(
            (row.get("totalProjectsCount") or 0 for row in statuses), 0
        )
        scanners, ai_scanners = (
            [
                entry(scan_type, name, rows.get(analyzer_type))
                for scan_type, name, analyzer_type in table
            ]
            for table in (_SCAN_COVERAGE_SCANNERS, _SCAN_COVERAGE_AI_SCANNERS)
        )
        others = [entry(*other) for other in cls._other_rows(statuses)]
        return scanners, ai_scanners, [o for o in others if o["covered_projects"] > 0]

    @classmethod
    def _project_coverage(
        cls, statuses: list[dict[str, Any]]
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
        def entry(
            scan_type: str, name: str, row: Optional[dict[str, Any]]
        ) -> dict[str, Any]:
            status = row.get("status") if row else None
            covered = status in _SCAN_COVERAGE_PROJECT_COVERED_STATUSES
            return {
                "scan_type": scan_type,
                "name": name,
                "covered": covered,
                "status": status if covered else "NOT_CONFIGURED",
            }

        rows = {row["analyzerType"]: row for row in statuses}
        scanners, ai_scanners = (
            [
                entry(scan_type, name, rows.get(analyzer_type))
                for scan_type, name, analyzer_type in table
            ]
            for table in (_SCAN_COVERAGE_SCANNERS, _SCAN_COVERAGE_AI_SCANNERS)
        )
        others = [entry(*other) for other in cls._other_rows(statuses)]
        return scanners, ai_scanners, [o for o in others if o["covered"]]

    def format_display_message(
        self, args: SecurityScanFullPathInput, _tool_response: Any = None
    ) -> str:
        return f"Get security scan coverage for {args.full_path}"


class ListSecurityScanProfiles(DuoBaseTool):
    name: str = "list_security_scan_profiles"
    description: str = """List the security scan profiles available to a group or project.

    Each profile has a global ID, a name, a scan type, `gitlab_recommended` and a description.

    For example:
        list_security_scan_profiles(full_path="my-group", target_type="group")
        list_security_scan_profiles(full_path="my-group/my-project", target_type="project")
    """
    args_schema: Type[BaseModel] = ListSecurityScanProfilesInput

    async def _execute(self, **kwargs: Any) -> str:
        full_path = kwargs["full_path"]
        target_type = kwargs["target_type"]
        _require_scan_coverage_tools_support("Listing security scan profiles")

        query = (
            _LIST_PROJECT_SECURITY_SCAN_PROFILES_QUERY
            if target_type == "project"
            else _LIST_GROUP_SECURITY_SCAN_PROFILES_QUERY
        )
        response = await self.gitlab_client.apost(
            path="/api/graphql",
            body=json.dumps({"query": query, "variables": {"fullPath": full_path}}),
        )
        data = _scan_coverage_graphql_data(
            self._process_http_response(identifier="query", response=response)
        )

        if target_type == "project":
            group = (data.get("project") or {}).get("group")
        else:
            group = data.get("group")
        if not group:
            raise ToolException(
                f"No group found for {target_type} {full_path}, or you do not have access to it."
            )

        available_profiles = group.get("availableSecurityScanProfiles")
        if available_profiles is None:
            raise ToolException(
                f"You do not have access to the security scan profiles of {group['fullPath']}."
            )

        profiles = [
            {
                "id": profile["id"],
                "name": profile["name"],
                "scan_type": _SCAN_TYPE_ALIASES.get(
                    profile["scanType"], profile["scanType"]
                ),
                "gitlab_recommended": bool(profile.get("gitlabRecommended")),
                "description": profile.get("description"),
            }
            for profile in available_profiles
            if _is_attachable_profile(profile["id"])
        ]

        return json.dumps({"profiles": profiles})

    def format_display_message(
        self, args: ListSecurityScanProfilesInput, _tool_response: Any = None
    ) -> str:
        return f"List security scan profiles for {args.full_path}"
