from typing import Any, NotRequired, Optional, Tuple, TypedDict
from urllib.parse import urlparse

import structlog

from duo_workflow_service.errors.typing import InvalidWorkflowIdException
from duo_workflow_service.gitlab.http_client import GitlabHttpClient
from duo_workflow_service.gitlab.queries import fetch_query_for_version
from duo_workflow_service.gitlab.schema import PromptInjectionProtectionLevel
from duo_workflow_service.gitlab.url_parser import GitLabUrlParser
from lib.context import gitlab_version

log = structlog.stdlib.get_logger("gitlab_api")


def workflow_global_id(workflow_id: str) -> str:
    """Build a GitLab global ID for a Duo Workflows workflow."""
    return f"gid://gitlab/Ai::DuoWorkflows::Workflow/{workflow_id}"


def project_global_id(project_id: int) -> str:
    """Build a GitLab global ID for a project."""
    return f"gid://gitlab/Project/{project_id}"


class Language(TypedDict):
    name: str
    share: float


class Project(TypedDict):
    id: int
    description: str
    name: str
    http_url_to_repo: str
    web_url: str
    default_branch: Optional[str]
    languages: Optional[list[Language]]
    exclusion_rules: Optional[list[str]]


class Namespace(TypedDict):
    id: int
    description: str
    name: str
    web_url: str


class Checkpoint(TypedDict, total=False):
    checkpoint: str
    compressedCheckpoint: str
    threadTs: str
    parentTs: str
    metadata: str
    # Compaction group, tagged @gl_introduced(version: "19.4.0"); backends
    # without it return null and _hydrate_incremental_state keeps its default.
    currentThread: int


class FoundationalFlowsFeature(TypedDict):
    enabled: bool
    enabled_flows: Optional[list[str]]


class WorkflowFeatures(TypedDict, total=False):
    foundational_flows: FoundationalFlowsFeature


class WorkflowConfig(TypedDict):
    workflow_id: str
    agent_privileges_names: list
    pre_approved_agent_privileges_names: list
    allow_client_injected_mcp_tools: bool
    file_attachments_allowed: bool
    workflow_status: str
    mcp_enabled: bool
    incremental_checkpoints_enabled: bool
    allow_agent_to_request_user: bool
    web_search_enabled: bool
    web_search_allowed_for_group: bool
    web_search_denied_domains: list[str]
    gitlab_host: str
    gitlab_relative_url_root: str
    first_checkpoint: Optional[Checkpoint]
    latest_checkpoint: Optional[Checkpoint]
    prompt_injection_protection_level: PromptInjectionProtectionLevel
    archived: bool
    stalled: bool
    features: NotRequired[WorkflowFeatures]
    source_type: NotRequired[Optional[str]]
    tool_access_policies: NotRequired[Optional[dict]]
    session_owner_username: NotRequired[Optional[str]]


def _tool_access_policies(workflow: dict) -> Any:
    """Return the policy in the shape of the 19.6 JSON field, whichever field the query selected."""
    if "toolAccessPolicy" not in workflow:
        return workflow.get("toolAccessPolicies")

    typed = workflow["toolAccessPolicy"]
    if not isinstance(typed, dict):
        return typed

    # The typed field returns null where the JSON one left the key out.
    policies = {
        key: value
        for key, value in typed.items()
        if value is not None and key != "firstPartyTools"
    }
    tools = typed.get("firstPartyTools")
    if tools is not None:
        try:
            policies["first_party_tools"] = {
                tool["name"]: tool["permission"].lower() for tool in tools
            }
        except (TypeError, KeyError, AttributeError):
            # Not a map, so the policy fails closed when it is parsed.
            policies["first_party_tools"] = tools
    return policies


def _human_owner_username(workflow: dict) -> Optional[str]:
    """The owner's username, only when GitLab says the owner is human.

    GitLab before the `ai_workflows` scope on `human` returns null for it, so those sessions get no owner.
    """
    owner = workflow.get("user") or {}
    return owner.get("username") if owner.get("human") is True else None


def _group_allows_web_search(project_data: dict, namespace_data: dict) -> bool:
    """Web-search grant from the workflow's top-level group, off unless granted.

    None means GitLab < 19.4, where an admin has no way to grant it at all.
    """
    for container in ((project_data.get("namespace") or {}), namespace_data):
        allowed = ((container.get("rootNamespace") or {}).get("aiSettings") or {}).get(
            "webSearchEnabled"
        )
        if allowed is not None:
            return allowed

    return False


def _web_search_allowed(
    workflow: dict, project_data: dict, namespace_data: dict
) -> bool:
    """Web-search grant as resolved by GitLab, else the top-level group setting.

    GitLab >= 19.6 resolves webSearchAllowed (the instance setting outside GitLab.com); older versions strip it to None.
    """
    allowed = workflow.get("webSearchAllowed")
    if allowed is not None:
        return allowed

    return _group_allows_web_search(project_data, namespace_data)


def _path_suffix_root(web_url: str, suffix: str) -> Optional[str]:
    """The part of ``web_url``'s path before ``suffix``, or ``None`` if the path does not end in it."""
    path = urlparse(web_url).path.rstrip("/")
    if path == suffix:
        return ""
    if path.endswith(suffix) and path[: -len(suffix)].startswith("/"):
        return path[: -len(suffix)].rstrip("/")
    return None


def _relative_url_root(project_data: dict, namespace_data: dict) -> str:
    """Work out the instance's relative URL root (e.g. ``/gitlab``) from a web URL and its full path.

    DWS is only told the instance host, so the root is whatever precedes the full path in the web URL. The project is
    preferred. A group's web URL is ``<root>/groups/<fullPath>``, and a user namespace's is ``<root>/<fullPath>``.
    Returns ``""`` when there is no root, and when the web URL does not end in the full path, since a guess would
    strip a real group from every URL.
    """
    candidates: list[tuple[str, str]] = []
    if project_data.get("webUrl") and project_data.get("fullPath"):
        candidates.append((project_data["webUrl"], f"/{project_data['fullPath']}"))
    elif namespace_data.get("webUrl") and namespace_data.get("fullPath"):
        full_path = namespace_data["fullPath"]
        candidates.append((namespace_data["webUrl"], f"/groups/{full_path}"))
        candidates.append((namespace_data["webUrl"], f"/{full_path}"))

    for web_url, suffix in candidates:
        root = _path_suffix_root(web_url, suffix)
        if root is not None:
            return GitLabUrlParser.normalize_relative_url_root(root)

    if candidates:
        log.info(
            "Could not derive the relative URL root from the web URL",
            web_url=candidates[0][0],
        )
    return ""


async def fetch_workflow_and_container_data(
    client: GitlabHttpClient,
    workflow_id: str,
    tool_access_policies_project_id: Optional[int] = None,
    with_tool_access_policies: bool = False,
) -> Tuple[Project | None, Namespace | None, WorkflowConfig]:
    query = fetch_query_for_version(gitlab_version.get())

    variables: dict = {"workflowId": workflow_global_id(workflow_id)}
    if with_tool_access_policies:
        variables["withToolAccessPolicies"] = True
        if tool_access_policies_project_id:
            variables["projectId"] = project_global_id(tool_access_policies_project_id)

    try:
        response = await client.graphql(query, variables)
    except Exception as e:
        # Check if the error message indicates workflow not found
        if "Workflow not found" in str(e):
            raise InvalidWorkflowIdException(str(e))
        raise

    workflows = response.get("duoWorkflowWorkflows", {}).get("nodes", [])

    if not workflows:
        raise InvalidWorkflowIdException(
            f"No workflow found for workflow ID: {workflow_id}"
        )

    # Get the first workflow (assuming there's at least one)
    workflow = workflows[0]

    # Extract project data
    project_data = workflow.get("project") or {}
    namespace_data = workflow.get("namespace") or {}

    project = (
        Project(
            id=extract_id_from_global_id(workflow.get("projectId", "0")),
            name=project_data.get("name", ""),
            http_url_to_repo=project_data.get("httpUrlToRepo", ""),
            web_url=project_data.get("webUrl", ""),
            description=project_data.get("description", ""),
            languages=project_data.get("languages", []),
            default_branch=extract_default_branch_from_project_repository(workflow),
            exclusion_rules=project_data.get("duoContextExclusionSettings", {}).get(
                "exclusionRules", []
            ),
        )
        if project_data
        else None
    )

    namespace = (
        Namespace(
            id=extract_id_from_global_id(workflow.get("namespaceId", "0")),
            name=namespace_data.get("name", ""),
            web_url=namespace_data.get("webUrl", ""),
            description=namespace_data.get("description", ""),
        )
        if namespace_data
        else None
    )

    # Convert GraphQL response to expected Container format
    # Extract prompt injection protection level from the workflow's namespace or the
    # project's parent namespace.
    # Default to LOG_ONLY for GitLab < 18.8 where aiSettings is not available.
    # LOG_ONLY mode scans in background without interrupting workflow or showing UI messages.
    web_url = project_data.get("webUrl", "") or namespace_data.get("webUrl", "")

    prompt_injection_protection_level = PromptInjectionProtectionLevel.LOG_ONLY

    ai_settings = (
        (project_data.get("namespace") or {}).get("aiSettings", {})
        or namespace_data.get("aiSettings", {})
        or {}  # set ai_settings default to empty dict in case project and namespace data are both None
    )

    prompt_injection_protection_level = PromptInjectionProtectionLevel.from_graphql(
        ai_settings.get("promptInjectionProtectionLevel")
    )

    gitlab_host = GitLabUrlParser.extract_host_from_url(web_url)

    if not gitlab_host:
        raise RuntimeError(
            f"Failed to extract gitlab host from web_url for workflow {workflow_id}"
        )

    status_check = project_data.get("duoWorkflowStatusCheck") or {}
    # lowercase it to match the Rails source_type values used in agent_platform_session_created events.
    source_type = (
        workflow.get("sourceType").lower() if workflow.get("sourceType") else None
    )

    workflow_config = WorkflowConfig(
        workflow_id=workflow_id,
        agent_privileges_names=workflow.get("agentPrivilegesNames", []),
        pre_approved_agent_privileges_names=workflow.get(
            "preApprovedAgentPrivilegesNames", []
        ),
        allow_client_injected_mcp_tools=bool(
            workflow.get("allowClientInjectedMcpTools", False)
        ),
        # Missing on GitLab < 19.6, where no admin could have allowed attachments.
        file_attachments_allowed=bool(workflow.get("fileAttachmentsAllowed", False)),
        workflow_status=workflow.get("statusName", ""),
        mcp_enabled=workflow.get("mcpEnabled", False),
        incremental_checkpoints_enabled=workflow.get(
            "incrementalCheckpointsEnabled", False
        ),
        allow_agent_to_request_user=workflow.get("allowAgentToRequestUser", False),
        web_search_enabled=workflow.get("webSearchEnabled", False),
        web_search_allowed_for_group=_web_search_allowed(
            workflow, project_data, namespace_data
        ),
        web_search_denied_domains=workflow.get("webSearchDeniedDomains") or [],
        first_checkpoint=workflow.get("firstCheckpoint", None),
        latest_checkpoint=workflow.get("latestCheckpoint", None),
        gitlab_host=gitlab_host,
        gitlab_relative_url_root=_relative_url_root(project_data, namespace_data),
        prompt_injection_protection_level=prompt_injection_protection_level,
        archived=workflow.get("archived", None),
        stalled=workflow.get("stalled", None),
        source_type=source_type,
        tool_access_policies=_tool_access_policies(workflow),
        session_owner_username=_human_owner_username(workflow),
        features={
            "foundational_flows": {
                "enabled": status_check.get("foundationalFlowsEnabled", True),
                "enabled_flows": status_check.get("enabledFoundationalFlows"),
            }
        },
    )

    return project, namespace, workflow_config


def extract_default_branch_from_project_repository(workflow: dict) -> Optional[str]:
    repository_str = (
        workflow.get("project", {}).get("statisticsDetailsPaths") or {}
    ).get("repository", "")

    if repository_str and isinstance(repository_str, str):
        _, separator, branch = repository_str.partition("/-/tree/")
        if separator and branch:
            return branch

    return None


def extract_id_from_global_id(global_id: str):
    extracted_id = 0
    if global_id and isinstance(global_id, str) and "gid://" in global_id:
        extracted_id = int(global_id.rsplit("/", maxsplit=1)[-1])
    elif global_id and isinstance(global_id, str) and global_id.startswith("#"):
        extracted_id = int(global_id.rsplit("#", maxsplit=1)[-1])
    else:
        extracted_id = int(global_id) if global_id else 0

    return extracted_id


def empty_workflow_config() -> WorkflowConfig:
    return {
        "workflow_id": "",
        "agent_privileges_names": [],
        "pre_approved_agent_privileges_names": [],
        "allow_client_injected_mcp_tools": False,
        "file_attachments_allowed": False,
        "allow_agent_to_request_user": False,
        "mcp_enabled": False,
        "incremental_checkpoints_enabled": False,
        "first_checkpoint": None,
        "latest_checkpoint": None,
        "workflow_status": "",
        "gitlab_host": "",
        "gitlab_relative_url_root": "",
        "prompt_injection_protection_level": PromptInjectionProtectionLevel.LOG_ONLY,
        "archived": False,
        "stalled": False,
        "web_search_enabled": False,
        "web_search_allowed_for_group": False,
        "web_search_denied_domains": [],
    }
