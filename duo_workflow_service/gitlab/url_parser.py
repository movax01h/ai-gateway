import re
from typing import List, Literal, NamedTuple, Tuple
from urllib.parse import quote, unquote, urlparse, urlunparse

import structlog

PROJECT_URL_REGEX = r"^(.+?)(?:/-/.*)?$"
ISSUE_URL_REGEX = r"^(.+?)/-/issues/(\d+)"
GROUP_URL_REGEX = r"^(?:groups/)?(.+?)(?:/-/.*)?$"
EPIC_URL_REGEX = r"^(?:groups/)?(.+?)/-/epics/(\d+)"
MR_URL_REGEX = r"^(.+?)/-/merge_requests/(\d+)"
JOB_URL_REGEX = r"^(.+?)/-/jobs/(\d+)"
PIPELINE_URL_REGEX = r"^(.+?)/-/pipelines/(\d+)"
REPOSITORY_FILE_URL_REGEX = r"^(.+?)/-/blob/([^/]+)/(.+)$"
COMMIT_URL_REGEX = r"^(.+?)/-/commit/([a-fA-F0-9]{5,40})"
WORK_ITEM_URL_REGEX = (
    r"^(?:groups/)?(?P<full_path>.+)/-/(work_items|issues|epics)/(?P<iid>\d+)$"
)

SESSION_URL_PATH = "/-/automate/agent-sessions/"
log = structlog.stdlib.get_logger("url_parser")


def sanitize_url_credentials(url: str) -> str:
    """Strip any userinfo (e.g. ``oauth:<token>@``) from a URL.

    Executors may send a remote ``origin`` URL that embeds the workflow OAuth
    token (``https://oauth:<token>@host/project.git``). DWS must never forward
    that form to third parties such as LangSmith. The returned URL keeps the
    scheme, host, port, path, query, and fragment, and drops only the userinfo.

    Args:
        url: The URL to sanitize.

    Returns:
        The URL without userinfo, the input unchanged when it carries no
        userinfo, or an empty string when it cannot be parsed.
    """
    if not url:
        return url

    try:
        parsed = urlparse(url)
        if "@" not in parsed.netloc:
            return url
        host = parsed.hostname or ""
        if parsed.port is not None:
            host = f"{host}:{parsed.port}"
        return urlunparse(parsed._replace(netloc=host))
    except ValueError:
        # Fail closed: a URL we cannot parse must not reach the trace store
        # with potential credentials in it.
        return ""


class ParsedWorkItemUrl(NamedTuple):
    parent_type: Literal["group", "project"]
    full_path: str
    work_item_iid: int


class GitLabUrlParseError(Exception):
    """Exception raised when a GitLab URL cannot be parsed correctly."""

    pass


class GitLabUrlParser:
    """Utility class for parsing GitLab URLs into their component IDs."""

    @staticmethod
    def _validate_url_netloc(url: str, gitlab_host: str) -> None:
        """Validate that the URL's netloc matches the gitlab_host.

        Args:
            url: The URL to validate
            gitlab_host: The GitLab host to compare against

        Raises:
            GitLabUrlParseError: If the netloc doesn't match gitlab_host
        """
        try:
            parsed_url = urlparse(url)
            netloc = parsed_url.netloc

            if netloc != gitlab_host:
                raise GitLabUrlParseError(
                    f"URL netloc '{netloc}' does not match gitlab_host '{gitlab_host}'"
                )
        except Exception as e:
            if isinstance(e, GitLabUrlParseError):
                raise
            raise GitLabUrlParseError(f"Could not validate URL netloc: {url}") from e

    @staticmethod
    def extract_host_from_url(url: str) -> str:
        """Extract the host from a GitLab URL.

        Args:
            url: The GitLab URL to parse

        Returns:
            The host part of the URL (e.g., 'gitlab.com')

        Raises:
            GitLabUrlParseError: If the URL cannot be parsed
        """
        try:
            parsed_url = urlparse(url)
            host = parsed_url.netloc
            if not host:
                raise GitLabUrlParseError(f"Could not extract host from URL: {url}")
            return host
        except Exception as e:
            raise GitLabUrlParseError(f"Could not extract host from URL: {url}") from e

    @staticmethod
    def normalize_relative_url_root(relative_url_root: str) -> str:
        """Return the root as ``""`` or ``/segment[/segment]`` without a trailing slash."""
        root = (relative_url_root or "").strip("/")
        return f"/{root}" if root else ""

    @staticmethod
    def strip_relative_url_root(path: str, relative_url_root: str) -> str:
        """Remove the relative URL root from a URL path.

        The root is only removed as a whole leading segment, so a root of ``/git`` leaves ``/git-tools/foo`` alone.

        Args:
            path: The URL path, with or without surrounding slashes
            relative_url_root: Relative URL root of the instance (e.g. '/gitlab')

        Returns:
            The path without the root, with surrounding slashes stripped
        """
        path = path.strip("/")
        root = GitLabUrlParser.normalize_relative_url_root(relative_url_root).strip("/")
        if not root:
            return path
        if path == root:
            return ""
        if path.startswith(root + "/"):
            return path[len(root) + 1 :].strip("/")
        return path

    @staticmethod
    def project_path_from_web_url(web_url: str, relative_url_root: str = "") -> str:
        """Return the project full path of a project ``web_url``, without the relative URL root."""
        return GitLabUrlParser.strip_relative_url_root(
            urlparse(web_url).path, relative_url_root
        )

    @staticmethod
    def _extract_path_components(
        url: str, pattern: str, error_message: str, relative_url_root: str = ""
    ) -> List[str]:
        """Extract components from a URL path using a regex pattern.

        Args:
            url: The GitLab URL to parse
            pattern: Regex pattern to match against the path
            error_message: Error message to use if parsing fails
            relative_url_root: Relative URL root of the instance, stripped from the path first

        Returns:
            List of matched groups from the regex

        Raises:
            GitLabUrlParseError: If the URL cannot be parsed with the given pattern
        """
        try:
            parsed_url = urlparse(url)

            path = GitLabUrlParser.strip_relative_url_root(
                parsed_url.path, relative_url_root
            )

            if not path:
                raise GitLabUrlParseError(f"{error_message}: {url}")

            # Decode the path to handle already URL-encoded paths
            decoded_path = unquote(path)
            match = re.search(pattern, decoded_path)

            if not match:
                raise GitLabUrlParseError(f"{error_message}: {url}")

            return list(match.groups())
        except Exception as e:
            if isinstance(e, GitLabUrlParseError):
                raise
            raise GitLabUrlParseError(f"{error_message}: {url}") from e

    @staticmethod
    def parse_project_url(
        url: str, gitlab_host: str, relative_url_root: str = ""
    ) -> str:
        """Extract project path from a GitLab URL.

        Example URLs:
        - https://gitlab.com/namespace/project
        - https://gitlab.example.com/namespace/project

        Args:
            url: The GitLab URL to parse
            gitlab_host: Optional GitLab host to validate against
            relative_url_root: Relative URL root of the instance (e.g. '/gitlab'), stripped from the path

        Returns:
            The URL-encoded project path

        Raises:
            GitLabUrlParseError: If the URL cannot be parsed or if the netloc doesn't match gitlab_host
        """
        GitLabUrlParser._validate_url_netloc(url, gitlab_host)

        # Use a pattern that captures everything up to /-/ if present
        components = GitLabUrlParser._extract_path_components(
            url,
            PROJECT_URL_REGEX,
            "Could not extract project path from URL",
            relative_url_root,
        )

        # URL-encode the project path for API calls
        return quote(components[0], safe="")

    @staticmethod
    def parse_issue_url(
        url: str, gitlab_host: str, relative_url_root: str = ""
    ) -> Tuple[str, int]:
        """Extract project path and issue ID from a GitLab issue URL.

        Example URL:
        - https://gitlab.com/namespace/project/-/issues/42
        - https://gitlab.example.com/namespace/project/-/issues/42

        Args:
            url: The GitLab issue URL to parse
            gitlab_host: Optional GitLab host to validate against
            relative_url_root: Relative URL root of the instance (e.g. '/gitlab'), stripped from the path

        Returns:
            A tuple containing the URL-encoded project path and the issue ID

        Raises:
            GitLabUrlParseError: If the URL cannot be parsed or if the netloc doesn't match gitlab_host
        """
        GitLabUrlParser._validate_url_netloc(url, gitlab_host)
        try:
            components = GitLabUrlParser._extract_path_components(
                url, ISSUE_URL_REGEX, "Could not parse issue URL", relative_url_root
            )
            issue_iid = int(components[1])
        except GitLabUrlParseError as e:
            log.info(
                f"Could not parse issue URL: {url}: {e}, trying again with work item regex"
            )
            components = GitLabUrlParser._extract_path_components(
                url,
                WORK_ITEM_URL_REGEX,
                "Could not parse issue or work item URL",
                relative_url_root,
            )
            issue_iid = int(components[2])

        # URL-encode the project path for API calls
        encoded_path = quote(components[0], safe="")
        return encoded_path, issue_iid

    @staticmethod
    def parse_group_url(url: str, gitlab_host: str, relative_url_root: str = "") -> str:
        """Extract group path from a GitLab URL.

        Example URLs:
        - https://gitlab.com/groups/namespace/group
        - https://gitlab.example.com/groups/namespace/group

        Args:
            url: The GitLab URL to parse
            gitlab_host: Optional GitLab host to validate against
            relative_url_root: Relative URL root of the instance (e.g. '/gitlab'), stripped from the path

        Returns:
            The URL-encoded group path

        Raises:
            GitLabUrlParseError: If the URL cannot be parsed or if the netloc doesn't match gitlab_host
        """
        GitLabUrlParser._validate_url_netloc(url, gitlab_host)

        # Use a pattern that captures an optional 'groups/' prefix and everything up to /-/ if present
        components = GitLabUrlParser._extract_path_components(
            url,
            GROUP_URL_REGEX,
            "Could not extract group path from URL",
            relative_url_root,
        )

        # URL-encode the group path for API calls
        return quote(components[0], safe="")

    @staticmethod
    def parse_epic_url(
        url: str, gitlab_host: str, relative_url_root: str = ""
    ) -> Tuple[str, int]:
        """Extract group path and epic ID from a GitLab epic URL.

        Example URLs:
        - https://gitlab.com/groups/namespace/group/-/epics/42
        - https://gitlab.example.com/groups/namespace/group/-/epics/42

        Args:
            url: The GitLab URL to parse
            gitlab_host: Optional GitLab host to validate against
            relative_url_root: Relative URL root of the instance (e.g. '/gitlab'), stripped from the path

        Returns:
            A tuple containing the URL-encoded group path and the epic ID

        Raises:
            GitLabUrlParseError: If the URL cannot be parsed or if the netloc doesn't match gitlab_host
        """
        GitLabUrlParser._validate_url_netloc(url, gitlab_host)

        # Use a pattern that captures an optional 'groups/' prefix, the group path, and the epic ID
        components = GitLabUrlParser._extract_path_components(
            url,
            EPIC_URL_REGEX,
            "Could not parse epic URL",
            relative_url_root,
        )

        # URL-encode the group path for API calls
        encoded_path = quote(components[0], safe="")
        epic_iid = int(components[1])

        return encoded_path, epic_iid

    @staticmethod
    def parse_merge_request_url(
        url: str, gitlab_host: str, relative_url_root: str = ""
    ) -> Tuple[str, int]:
        """Extract project path and merge request ID from a GitLab merge request URL.

        Example URLs:
        - https://gitlab.com/namespace/project/-/merge_requests/123
        - https://gitlab.example.com/namespace/project/-/merge_requests/123
        - https://gitlab.com/group/subgroup/project/-/merge_requests/123

        Args:
            url: The GitLab merge request URL to parse
            gitlab_host: Optional GitLab host to validate against
            relative_url_root: Relative URL root of the instance (e.g. '/gitlab'), stripped from the path

        Returns:
            A tuple containing the URL-encoded project path and the merge request ID

        Raises:
            GitLabUrlParseError: If the URL cannot be parsed or if the netloc doesn't match gitlab_host
        """
        GitLabUrlParser._validate_url_netloc(url, gitlab_host)

        components = GitLabUrlParser._extract_path_components(
            url,
            MR_URL_REGEX,
            "Could not parse merge request URL",
            relative_url_root,
        )

        # URL-encode the project path for API calls
        encoded_path = quote(components[0], safe="")
        merge_request_iid = int(components[1])

        return encoded_path, merge_request_iid

    @staticmethod
    def parse_job_url(
        url: str, gitlab_host: str, relative_url_root: str = ""
    ) -> Tuple[str, int]:
        """Extract project path and job ID from a GitLab job URL.

        Example URLs:
        - https://gitlab.com/namespace/project/-/jobs/42
        - https://gitlab.example.com/namespace/project/-/jobs/42

        Args:
            url: The GitLab job URL to parse
            gitlab_host: Optional GitLab host to validate against
            relative_url_root: Relative URL root of the instance (e.g. '/gitlab'), stripped from the path

        Returns:
            A tuple containing the URL-encoded project path and the job ID

        Raises:
            GitLabUrlParseError: If the URL cannot be parsed or if the netloc doesn't match gitlab_host
        """
        GitLabUrlParser._validate_url_netloc(url, gitlab_host)

        components = GitLabUrlParser._extract_path_components(
            url,
            JOB_URL_REGEX,
            "Could not parse job URL",
            relative_url_root,
        )

        # URL-encode the project path for API calls
        encoded_path = quote(components[0], safe="")
        job_id = int(components[1])

        return encoded_path, job_id

    @staticmethod
    def parse_pipeline_url(
        url: str, gitlab_host: str, relative_url_root: str = ""
    ) -> Tuple[str, int]:
        """Extract project path and pipeline ID from a GitLab pipeline URL.

        Example URL:
        - https://gitlab.example.com/namespace/project/-/pipelines/42

        Args:
            url: The GitLab pipeline URL to parse
            gitlab_host: Optional GitLab host to validate against
            relative_url_root: Relative URL root of the instance (e.g. '/gitlab'), stripped from the path

        Returns:
            A tuple containing the URL-encoded project path and the pipeline ID

        Raises:
            GitLabUrlParseError: If the URL cannot be parsed or if the netloc doesn't match gitlab_host
        """
        GitLabUrlParser._validate_url_netloc(url, gitlab_host)

        components = GitLabUrlParser._extract_path_components(
            url,
            PIPELINE_URL_REGEX,
            "Could not parse pipeline URL",
            relative_url_root,
        )

        # URL-encode the project path for API calls
        encoded_path = quote(components[0], safe="")
        pipeline_id = int(components[1])

        return encoded_path, pipeline_id

    @staticmethod
    def parse_repository_file_url(
        url: str, gitlab_host: str, relative_url_root: str = ""
    ) -> Tuple[str, str, str]:
        """Parse GitLab URL into project path, ref, and file path components.

        Example URLs:
        - https://gitlab.com/namespace/project/-/blob/master/README.md
        - https://gitlab.com/group/subgroup/project/-/blob/main/src/file.py

        Args:
            url: The GitLab URL to parse
            gitlab_host: The GitLab host to validate against
            relative_url_root: Relative URL root of the instance (e.g. '/gitlab'), stripped from the path

        Returns:
            A tuple containing the URL-encoded project path, the ref, and the file path

        Raises:
            GitLabUrlParseError: If the URL cannot be parsed or if the netloc doesn't match gitlab_host
        """
        GitLabUrlParser._validate_url_netloc(url, gitlab_host)

        components = GitLabUrlParser._extract_path_components(
            url,
            REPOSITORY_FILE_URL_REGEX,
            "Could not parse repository file URL",
            relative_url_root,
        )

        # URL-encode the project path for API calls
        project_path = quote(components[0], safe="")
        ref = components[1]
        file_path = components[2]

        return project_path, ref, file_path

    @staticmethod
    def parse_commit_url(
        url: str, gitlab_host: str, relative_url_root: str = ""
    ) -> Tuple[str, str]:
        """Extract project path and commit SHA from a GitLab commit URL.

        Example URLs:
        - https://gitlab.com/namespace/project/-/commit/c34bb66f7a5e3a45b5e2d70edd9be12d64855cd6
        - https://gitlab.example.com/namespace/project/-/commit/c34bb66f7a5e3a45b5e2d70edd9be12d64855cd6

        Args:
            url: The GitLab commit URL to parse
            gitlab_host: The GitLab host to validate against
            relative_url_root: Relative URL root of the instance (e.g. '/gitlab'), stripped from the path

        Returns:
            A tuple containing the URL-encoded project path and the commit SHA

        Raises:
            GitLabUrlParseError: If the URL cannot be parsed or if the netloc doesn't match gitlab_host
        """
        GitLabUrlParser._validate_url_netloc(url, gitlab_host)

        components = GitLabUrlParser._extract_path_components(
            url,
            COMMIT_URL_REGEX,
            "Could not parse commit URL",
            relative_url_root,
        )

        # URL-encode the project path for API calls
        encoded_path = quote(components[0], safe="")
        commit_sha = components[1]

        return encoded_path, commit_sha

    @staticmethod
    def parse_work_item_url(
        url: str, gitlab_host: str, relative_url_root: str = ""
    ) -> ParsedWorkItemUrl:
        """Parse a GitLab work item URL and determine if it belongs to a group or project.

        Example URLs:
        - https://gitlab.com/groups/namespace/group/-/work_items/42 (group work item)
        - https://gitlab.com/namespace/project/-/work_items/42 (project work item)

        Args:
            url: The GitLab URL to parse
            gitlab_host: The GitLab host to validate against
            relative_url_root: Relative URL root of the instance (e.g. '/gitlab'), stripped from the path

        Returns:
            ParsedWorkItemUrl containing parent type, full path, and work item IID

        Raises:
            GitLabUrlParseError: If the URL cannot be parsed or is invalid
        """
        GitLabUrlParser._validate_url_netloc(url, gitlab_host)

        try:
            parsed_url = urlparse(url)
            path = GitLabUrlParser.strip_relative_url_root(
                parsed_url.path, relative_url_root
            )

            if not any(
                pattern in path
                for pattern in ["/-/work_items/", "/-/issues/", "/-/epics/"]
            ):
                raise GitLabUrlParseError(f"Not a work item URL: {url}")

            parent_type = GitLabUrlParser.detect_parent_type(url, relative_url_root)

            # Extract components using regex
            components = GitLabUrlParser._extract_path_components(
                url,
                WORK_ITEM_URL_REGEX,
                "Could not parse work item URL",
                relative_url_root,
            )

            if len(components) < 3:
                raise GitLabUrlParseError(f"Invalid work item URL format: {url}")

            full_path = components[0]

            # Validate work item IID
            try:
                work_item_iid = int(components[2])
                if work_item_iid < 1:
                    raise ValueError("Work item IID must be a positive integer")
            except ValueError as ve:
                raise GitLabUrlParseError(f"Invalid work item IID in URL {url}: {ve}")

            return ParsedWorkItemUrl(
                parent_type=parent_type,
                full_path=full_path,
                work_item_iid=work_item_iid,
            )
        except Exception as e:
            if isinstance(e, GitLabUrlParseError):
                raise
            raise GitLabUrlParseError(f"Could not parse work item URL: {url}") from e

    @staticmethod
    def detect_parent_type(
        url: str, relative_url_root: str = ""
    ) -> Literal["group", "project"]:
        """Detect whether a GitLab URL refers to a group or project based on path."""
        path = GitLabUrlParser.strip_relative_url_root(
            urlparse(url).path, relative_url_root
        ).lower()

        if path.startswith("groups/"):
            return "group"

        if path.startswith("projects/"):
            return "project"

        # fallback for ambiguous paths (e.g., /gitlab-org or /gitlab-org/project)
        parts = path.split("/")
        if len(parts) == 1:
            return "group"
        if len(parts) >= 2:
            return "project"

        return "project"  # default fallback
