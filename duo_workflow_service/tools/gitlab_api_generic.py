"""Generic GitLab API tools for read-only operations.

These tools provide generic access to GitLab REST API and GraphQL API for read operations, reducing token consumption
and maintenance overhead compared to specialized tools.
"""

import json
import re
from typing import Any, Dict, Optional, Type
from urllib.parse import unquote, urlencode, urlsplit

import structlog
from gitlab_cloud_connector import GitLabUnitPrimitive
from graphql import parse as parse_graphql
from graphql.language.ast import DocumentNode, OperationDefinitionNode, OperationType
from graphql.language.printer import print_ast
from langchain_core.tools import ToolException
from pydantic import BaseModel, Field, field_validator

from duo_workflow_service.gitlab.http_client import GitLabHttpResponse
from duo_workflow_service.tools.duo_base_tool import DuoBaseTool

log = structlog.stdlib.get_logger("workflow")


class GitLabApiGetInput(BaseModel):
    """Input schema for gitlab_api_get tool."""

    endpoint: Optional[str] = Field(
        default=None,
        description=(
            "The GitLab API endpoint path (e.g., '/api/v4/projects/13/merge_requests/42'). "
            "Must start with '/api/v4/'."
        ),
    )
    params: Dict[str, Any] = Field(
        default_factory=dict,
        description=(
            "Optional query parameters as a dictionary. "
            "Example: {'state': 'opened', 'per_page': 20, 'page': 1}"
        ),
    )

    @field_validator("params", mode="before")
    @classmethod
    def _coerce_params_from_json_string(cls, value: Any) -> Any:
        """Coerce a JSON-encoded string into a dict before validation.

        Some LLMs (notably Qwen-based models) occasionally double-serialize
        nested dict parameters in their tool-call output, so the model emits
        `params` as a JSON-encoded string like `'{"ref":"main"}'` instead of
        a real object `{"ref": "main"}`. The outer `arguments` JSON is
        parsed correctly by LangChain, but the inner `params` arrives as a
        `str`, which would fail Pydantic's `Dict[str, Any]` validation.

        To tolerate this, if the model passes a string we attempt to
        `json.loads` it. If parsing succeeds and the result is a dict, we
        substitute it for the string so downstream code can iterate it
        normally. Non-JSON strings are passed through unchanged so that
        Pydantic can raise its normal validation error.
        """
        if isinstance(value, str):
            try:
                parsed = json.loads(value)
            except (json.JSONDecodeError, ValueError):
                return value
            if isinstance(parsed, dict):
                return parsed
        return value


class GitLabGraphQLInput(BaseModel):
    """Input schema for gitlab_graphql tool."""

    query: str = Field(
        description=(
            "The GraphQL query string. Only queries are supported, not mutations or subscriptions. "
            "Best practice: Always name your queries for better traceability (e.g., 'query GetProject'). "
            "Example: 'query GetProject($projectPath: ID!) { project(fullPath: $projectPath) { name description } }'"
        )
    )
    variables: Dict[str, Any] = Field(
        default_factory=dict,
        description=(
            "Optional variables for the GraphQL query as a dictionary. "
            "Example: {'projectPath': 'namespace/project', 'iid': '42'}"
        ),
    )

    @field_validator("variables", mode="before")
    @classmethod
    def _coerce_variables_from_json_string(cls, value: Any) -> Any:
        """Coerce a JSON-encoded string into a dict before validation.

        Mirrors the behaviour of ``GitLabApiGetInput._coerce_params_from_json_string``:
        some LLMs double-serialize nested dict parameters, so ``variables``
        may arrive as a JSON-encoded string instead of a dict. Parsing the
        string up front avoids spurious Pydantic validation errors and lets
        downstream code treat the field as a plain dict.
        """
        if isinstance(value, str):
            try:
                parsed = json.loads(value)
            except (json.JSONDecodeError, ValueError):
                return value
            if isinstance(parsed, dict):
                return parsed
        return value


def validate_api_endpoint(endpoint: str) -> str:
    """Validate an API endpoint path to prevent path traversal and injection.

    Raises:
        ToolException: If the endpoint fails validation.
    """
    disallowed = ("\x00", "\r", "\n", "%00")
    if any(c in endpoint for c in disallowed):
        raise ToolException("Invalid endpoint")

    parsed = urlsplit(endpoint)
    if parsed.scheme or parsed.netloc or parsed.query or parsed.fragment:
        raise ToolException(
            "Invalid endpoint: must be a path only, use 'params' for query parameters"
        )

    decoded_path = unquote(parsed.path).replace("\\", "/")
    if ".." in decoded_path.split("/"):
        raise ToolException("Invalid endpoint: must not contain path traversal (..)")

    if not decoded_path.startswith("/api/v4/"):
        raise ToolException("Invalid endpoint: must resolve to a path under '/api/v4/'")

    return endpoint


class GitLabApiGet(DuoBaseTool):
    """Generic tool for making read-only GitLab REST API GET requests.

    This tool provides access to any GitLab REST API GET endpoint, reducing the need
    for specialized tools for every read operation.

    Security: Only supports GET requests. All write operations (POST, PUT, DELETE) must
    use specialized tools with proper validation.

    Examples:
        # Using endpoint directly
        gitlab_api_get(endpoint="/api/v4/projects/13/merge_requests/42")

        # Using endpoint with parameters
        gitlab_api_get(
            endpoint="/api/v4/projects/13/merge_requests",
            params={"state": "opened", "author_username": "janedoe"}
        )

        # Get project information
        gitlab_api_get(endpoint="/api/v4/projects/13")

        # List merge request notes
        gitlab_api_get(endpoint="/api/v4/projects/13/merge_requests/42/notes")

        # List issues with filters
        gitlab_api_get(
            endpoint="/api/v4/projects/13/issues",
            params={"state": "opened", "labels": "bug,urgent"}
        )
    """

    name: str = "gitlab_api_get"
    description: str = (
        "Make read-only GET requests to any GitLab REST API endpoint of the GitLab instance "
        "the user is currently using. Use this to retrieve information about projects, "
        "merge requests, issues, pipelines, commits, epics, work items, users, todos, wikis "
        "or any other GitLab resource. "
        "\n\nCommon API patterns:\n"
        "- Projects: /api/v4/projects/{id}\n"
        "- Merge Requests: /api/v4/projects/{id}/merge_requests/{iid}\n"
        "- Issues and Work Items: /api/v4/projects/{id}/issues/{iid}\n"
        "- Pipelines: /api/v4/projects/{id}/pipelines/{id}\n"
        "- Commits: /api/v4/projects/{id}/repository/commits/{sha}\n"
        "- Repository Tree: /api/v4/projects/{id}/repository/tree with params={'path': 'sub/dir', 'ref': '<branch, tag or SHA>'}\n"
        "- Repository File: /api/v4/projects/{id}/repository/files/{file_path} with params={'ref': '<branch, tag or SHA>'}\n"
        "- Users: /api/v4/users/{id}\n"
        "\nPagination:\n"
        "- List endpoints return paginated results. Always set params={'per_page': 100} to fetch the maximum "
        "number of items per request.\n"
        "- The response includes a 'pagination' object with 'next_page', 'total', and 'total_pages' fields. "
        "However, 'total' and 'total_pages' are omitted if there are more than 10,000 records. "
        "If 'next_page' is not empty, pass params={'page': <next_page>, 'per_page': 100} to fetch the next page.\n"
        "\nTips:\n"
        "- ref=HEAD resolves to the default branch only. For a merge request's changes, pass its head SHA or branch as ref.\n"
        "- Use the params dict for query parameters (e.g., path, ref, per_page),"
        " don't append them to the endpoint URL.\n"
        "- For /repository/files/{file_path} endpoints, the file_path MUST be URL-encoded."
        " For example: /api/v4/projects/1/repository/files/src%%2Flib%%2Fmy%%20file.py\n"
        "\nSee https://docs.gitlab.com/ee/api/ for full API documentation."
    )
    args_schema: Type[BaseModel] = GitLabApiGetInput
    unit_primitive: Optional[GitLabUnitPrimitive] = None

    async def _execute(
        self,
        endpoint: Optional[str] = None,
        params: Dict[str, Any] = {},
        **kwargs: Any,
    ) -> str:
        """Execute the generic GitLab API GET request.

        Args:
            endpoint: The API endpoint path (must always start with /api/v4/, don't add the full URL)
            params: Query parameters as a dictionary (defaults to empty dict)
            **kwargs: Additional keyword arguments (ignored)

        Returns:
            JSON string with the API response or error information
        """
        if not endpoint:
            raise ToolException(
                "The 'endpoint' parameter must be provided. "
                "Please provide an API endpoint path."
            )

        # The GitLab REST API has no /work_items/ endpoint yet
        # redirect to the equivalent /issues/ endpoint.
        # TODO: remove this block when `work_items` endpoint is introduced in
        # https://gitlab.com/groups/gitlab-org/-/work_items/9673
        endpoint = re.sub(
            r"^(/api/v4/projects/[^/]+)/work_items(/|$)",
            r"\1/issues\2",
            endpoint,
        )

        endpoint = validate_api_endpoint(endpoint)

        # Build query string if params are provided
        query_string = ""
        if params:
            # Filter out None values
            filtered_params = {k: v for k, v in params.items() if v is not None}
            if filtered_params:
                query_string = "?" + urlencode(filtered_params, doseq=True)

        # Construct full path
        full_path = f"{endpoint}{query_string}"

        log.info("Making generic GitLab API GET request", extra={"path": full_path})

        response = await self.gitlab_client.aget(
            path=full_path,
            parse_json=False,
        )

        body = self._process_http_response("GitLab API GET request", response, log)

        response_payload: dict = {"status": "success"}

        # Only attach pagination when headers are present to keep single-resource
        # responses lean and preserve backward compatibility. It goes before
        # ``data`` so it survives when the display copy of a large response is
        # truncated.
        pagination = self._extract_pagination_headers(response)
        if pagination:
            response_payload["pagination"] = pagination

        response_payload.update(
            self._build_data_payload(body, response.headers.get("content-type"))
        )

        return json.dumps(response_payload)

    @staticmethod
    def _build_data_payload(body: Any, content_type: Optional[str]) -> Dict[str, Any]:
        """Build the ``data`` (and optional ``content_type``) part of the response.

        JSON bodies (already parsed or JSON-encoded strings) are returned as parsed data. Empty bodies yield an empty
        dict. A body whose ``Content-Type`` is not JSON, such as a raw file or a job trace, is returned as text even if
        it happens to parse as JSON (a file containing ``1.10`` must not become the number ``1.1``). Without a
        ``Content-Type`` header, a body that fails to parse as JSON is returned as text.
        """
        if isinstance(body, (dict, list)):
            return {"data": body}

        # Anything else is the protobuf ``HttpResponse.body`` string, or None.
        if body is None or not body.strip():
            return {"data": {}}

        if content_type and "json" not in content_type.lower():
            return {"content_type": "text", "data": body}

        try:
            return {"data": json.loads(body)}
        except json.JSONDecodeError:
            return {"content_type": "text", "data": body}

    @staticmethod
    def _extract_pagination_headers(
        response: GitLabHttpResponse,
    ) -> Optional[Dict[str, str]]:
        """Extract GitLab pagination headers from a response.

        Returns a dict with pagination metadata if any pagination headers are present, or None if the response has no
        pagination info.
        """
        next_page = response.headers.get("x-next-page", "")
        total = response.headers.get("x-total", "")
        total_pages = response.headers.get("x-total-pages", "")

        if not any([next_page, total, total_pages]):
            return None

        pagination: Dict[str, str] = {}
        if next_page:
            pagination["next_page"] = next_page
        if total:
            pagination["total"] = total
        if total_pages:
            pagination["total_pages"] = total_pages
        return pagination

    def format_display_message(
        self, args: GitLabApiGetInput, _tool_response: Any = None
    ) -> str:
        """Format a display message for the tool execution."""
        if args.endpoint:
            params_str = f" with params {args.params}" if args.params else ""
            return f"Making GitLab API request: {args.endpoint}{params_str}"
        return "Making GitLab API request"


class GitLabGraphQL(DuoBaseTool):
    """Generic tool for making read-only GitLab GraphQL queries.

    This tool provides access to GitLab's GraphQL API for complex read operations.
    It only supports queries, not mutations or subscriptions, maintaining read-only access.

    Security: Only supports GraphQL queries. All mutations (write operations) and
    subscriptions (real-time data streaming) must use specialized tools with proper validation.

    Best Practices:
        - Always name your queries (e.g., "query GetMergeRequest") for better traceability in logs
        - Use descriptive operation names that indicate the query's purpose
        - Consider using @skip or @include directives for conditional fields based on GitLab version

    Examples:
        # Named query for merge request details (RECOMMENDED)
        gitlab_graphql(
            query='''
                query GetMergeRequestDetails($projectPath: ID!, $iid: String!) {
                    project(fullPath: $projectPath) {
                        mergeRequest(iid: $iid) {
                            title
                            description
                            author { username }
                            diffStats { additions deletions }
                            notes { nodes { body author { username } } }
                        }
                    }
                }
            ''',
            variables={"projectPath": "namespace/project", "iid": "42"}
        )

        # Named query with multiple resources
        gitlab_graphql(
            query='''
                query GetProjectOverview($projectPath: ID!) {
                    project(fullPath: $projectPath) {
                        name
                        description
                        mergeRequests(first: 10, state: opened) {
                            nodes {
                                title
                                author { username }
                                createdAt
                            }
                        }
                        issues(first: 5, state: opened) {
                            nodes {
                                title
                                assignees { nodes { username } }
                            }
                        }
                    }
                }
            ''',
            variables={"projectPath": "namespace/project"}
        )

        # Query with conditional field using @include (version-aware pattern)
        gitlab_graphql(
            query='''
                query GetUserDetails($username: String!, $includeStatus: Boolean!) {
                    user(username: $username) {
                        name
                        username
                        status @include(if: $includeStatus) {
                            message
                            availability
                        }
                    }
                }
            ''',
            variables={"username": "johndoe", "includeStatus": True}
        )
    """

    name: str = "gitlab_graphql"
    description: str = (
        "Execute read-only GraphQL queries against the GitLab GraphQL API. "
        "Use this for complex queries that need to fetch data from multiple related resources "
        "or when you need more flexibility than the REST API provides. "
        "\n\nBest Practice: Always name your queries (e.g., 'query GetMergeRequest') for better "
        "traceability in logs and debugging. Use descriptive operation names that indicate the "
        "query's purpose."
        "\n\nOnly queries are supported; mutations (write operations) and subscriptions "
        "(real-time data streaming) are not allowed. "
    )
    args_schema: Type[BaseModel] = GitLabGraphQLInput
    unit_primitive: Optional[GitLabUnitPrimitive] = None

    @staticmethod
    def _document_contains_mutation_or_subscription(document: DocumentNode) -> bool:
        """Check if a parsed GraphQL document contains mutation or subscription operations.

        Args:
            document: The parsed GraphQL AST

        Returns:
            True if the document contains any mutations or subscriptions, False otherwise
        """
        for definition in document.definitions:
            if isinstance(definition, OperationDefinitionNode):
                if definition.operation == OperationType.MUTATION:
                    log.warning(
                        "Blocked GraphQL mutation attempt",
                        extra={"query_preview": print_ast(document)[:200]},
                    )
                    return True
                if definition.operation == OperationType.SUBSCRIPTION:
                    log.warning(
                        "Blocked GraphQL subscription attempt",
                        extra={"query_preview": print_ast(document)[:200]},
                    )
                    return True

        return False

    async def _execute(
        self, query: str, variables: Dict[str, Any] = {}, **kwargs: Any
    ) -> str:
        """Execute a GraphQL query against the GitLab GraphQL API.

        Args:
            query: The GraphQL query string
            variables: Variables for the query as a dictionary (defaults to empty dict)
            **kwargs: Additional keyword arguments (ignored)

        Returns:
            JSON string with the GraphQL response or error information
        """
        # Parse the query into an AST. This also rejects malformed input.
        document: DocumentNode = parse_graphql(query)

        if self._document_contains_mutation_or_subscription(document):
            raise ToolException(
                "GraphQL mutations and subscriptions are not allowed. "
                "This tool only supports read-only queries. "
                "Use specialized tools for write operations."
            )

        # SECURITY: Send the normalized AST, not the raw input, to Rails.
        # Raw queries can contain \r characters that Python and Ruby GraphQL
        # parsers treat differently (Python treats \r as a line terminator,
        # Ruby does not). An attacker can exploit this to craft a query that
        # Python validates as a read-only query but Ruby executes as a
        # mutation. print_ast produces a canonical form with no comments or
        # ambiguous whitespace, eliminating this class of parser-differential
        # attacks.
        payload: Dict[str, Any] = {"query": print_ast(document)}
        if variables:
            payload["variables"] = variables

        log.info(
            "Making GitLab GraphQL query", extra={"has_variables": bool(variables)}
        )

        response = await self.gitlab_client.apost(
            path="/api/graphql",
            body=json.dumps(payload),
        )

        body = self._process_http_response("GitLab GraphQL query", response, log)

        # Parse response body
        if isinstance(body, dict):
            result = body
        else:
            result = json.loads(body)

        # Check for GraphQL errors in the response
        if result.get("errors"):
            raise ToolException(
                f"GraphQL query returned errors: {json.dumps(result['errors'])}"
            )

        return json.dumps(
            {
                "status": "success",
                "data": result.get("data"),
            }
        )

    def format_display_message(
        self, args: GitLabGraphQLInput, _tool_response: Any = None
    ) -> str:
        """Format a display message for the tool execution."""
        has_vars = " with variables" if args.variables else ""
        return f"Executing GitLab GraphQL query{has_vars}"
