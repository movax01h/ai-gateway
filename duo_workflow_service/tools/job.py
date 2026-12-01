import json
from typing import Any, List, NamedTuple, Optional, Type
from urllib.parse import urlencode

import structlog
from langchain_core.tools import ToolException
from pydantic import BaseModel, Field

from duo_workflow_service.client_capabilities import is_client_capable
from duo_workflow_service.gitlab.url_parser import GitLabUrlParseError, GitLabUrlParser
from duo_workflow_service.tools.duo_base_tool import DuoBaseTool
from duo_workflow_service.tools.gitlab_resource_input import ProjectResourceInput
from duo_workflow_service.tools.tool_output_manager import (
    TruncationConfig,
    TruncationDirection,
)

log = structlog.stdlib.get_logger("workflow")


class JobURLValidationResult(NamedTuple):
    project_id: Optional[str]
    job_id: Optional[int]
    errors: List[str]


class GetLogsFromJobInput(ProjectResourceInput):
    job_id: Optional[int] = Field(
        default=None,
        description="The ID of the job. Required if URL is not provided.",
    )
    byte_offset: Optional[int] = Field(
        default=None,
        description="Byte position to start reading the job trace from. Use to resume reading a large trace.",
    )
    byte_limit: Optional[int] = Field(
        default=None,
        description="Max number of bytes to return from the job trace. Use to cap the response size for large jobs.",
    )


class GetLogsFromJob(DuoBaseTool):
    name: str = "get_job_logs"

    # editorconfig-checker-disable
    description: str = """Get the trace for a job.

    Use this tool to get more details for specific jobs within a pipeline.

    To identify a job you must provide either:
    - project_id and job_id, or
    - A GitLab SaaS URL like:
      - https://gitlab.com/namespace/project/-/jobs/42
      - https://gitlab.com/group/subgroup/project/-/jobs/42
    - A self-managed GitLab URL like:
      - https://gitlab.example.com/namespace/project/-/jobs/42
      - https://gitlab.example.com/group/subgroup/project/-/jobs/42

    For example:
    - Given project_id 13 and job_id 9, the tool call would be:
        get_job_logs(project_id=13, job_id=9)
    - Given the URL https://gitlab.com/namespace/project/-/jobs/103, the tool call would be:
        get_job_logs(url="https://gitlab.com/namespace/project/-/jobs/103")

    You can obtain the project_id and job_id from the pipeline details.
    """
    # editorconfig-checker-enable

    args_schema: Type[BaseModel] = GetLogsFromJobInput
    truncation_config: TruncationConfig = Field(
        default_factory=lambda: TruncationConfig(
            truncated_size=150 * 1024,  # 150 KiB
            direction=TruncationDirection.FROM_END,  # Keep the most recent logs (bottom)
        )
    )

    def _validate_job_url(
        self,
        url: Optional[str],
        project_id: Optional[int | str],
        job_id: Optional[int],
    ) -> JobURLValidationResult:
        """Validate job URL and extract project_id and job_id.

        Args:
            url: The GitLab URL to parse
            project_id: The project ID provided by the user
            job_id: The job ID provided by the user

        Returns:
            JobURLValidationResult containing:
                - The validated project_id (or None if validation failed)
                - The validated job_id (or None if validation failed)
                - A list of error messages (empty if validation succeeded)
        """
        errors = []
        try:
            project_id = self._normalize_project_id(project_id)
        except GitLabUrlParseError as e:
            return JobURLValidationResult(
                None, job_id, [f"Failed to parse 'project_id': {e!s}"]
            )

        if not url:
            if not project_id:
                errors.append("'project_id' must be provided when 'url' is not")
            if not job_id:
                errors.append("'job_id' must be provided when 'url' is not")
            return JobURLValidationResult(
                None if project_id is None else str(project_id),
                job_id,
                errors,
            )

        try:
            # Parse URL and validate netloc against gitlab_host
            url_project_id, url_job_id = GitLabUrlParser.parse_job_url(
                url, self.gitlab_host, relative_url_root=self.gitlab_relative_url_root
            )

            # If both URL and IDs are provided, check if they match
            if project_id is not None and str(project_id) != url_project_id:
                errors.append(
                    f"Project ID mismatch: provided '{project_id}' but URL contains '{url_project_id}'"
                )
            if job_id is not None and job_id != url_job_id:
                errors.append(
                    f"Job ID mismatch: provided '{job_id}' but URL contains '{url_job_id}'"
                )

            # Use the IDs from the URL
            return JobURLValidationResult(url_project_id, url_job_id, errors)
        except GitLabUrlParseError as e:
            errors.append(f"Failed to parse URL: {e!s}")
            return JobURLValidationResult(
                None if project_id is None else str(project_id), job_id, errors
            )

    async def _execute(self, **kwargs: Any) -> str:
        url = kwargs.get("url", None)
        project_id = kwargs.get("project_id", None)
        job_id = kwargs.get("job_id", None)
        byte_limit = kwargs.get("byte_limit", None)
        byte_offset = kwargs.get("byte_offset", None)

        validation_result = self._validate_job_url(url, project_id, job_id)

        if validation_result.errors:
            raise ToolException("; ".join(validation_result.errors))

        path = f"/api/v4/projects/{validation_result.project_id}/jobs/{validation_result.job_id}/trace"
        query_params = {}
        if byte_limit is not None:
            query_params["byte_limit"] = byte_limit
        if byte_offset is not None:
            query_params["byte_offset"] = byte_offset
        if query_params:
            if is_client_capable("job_trace_pagination"):
                path = f"{path}?{urlencode(query_params)}"
            else:
                log.warning(
                    "Ignoring byte_limit/byte_offset because they are not supported by this client version."
                )

        response = await self.gitlab_client.aget(
            path=path,
            parse_json=False,
        )

        trace = self._process_http_response("fetch job trace", response, log)
        if not trace:
            return "No job found"

        return json.dumps({"job_id": validation_result.job_id, "trace": trace})

    def format_display_message(
        self, args: GetLogsFromJobInput, _tool_response: Any = None
    ) -> str:
        if args.url:
            return f"Get logs for {args.url}"
        return f"Get logs for job #{args.job_id} in project {args.project_id}"
