# pylint: disable=too-many-lines,too-many-public-methods
from unittest.mock import patch
from urllib.parse import quote

import pytest

from duo_workflow_service.gitlab.url_parser import (
    GitLabUrlParseError,
    GitLabUrlParser,
    ParsedWorkItemUrl,
    sanitize_url_credentials,
)


class TestGitLabUrlParser:
    @pytest.mark.parametrize(
        "url, gitlab_host, should_raise, error_message",
        [
            # Test with matching netloc
            ("https://gitlab.com/namespace/project", "gitlab.com", False, None),
            # Test with non-matching netloc
            (
                "https://gitlab.example.com/namespace/project",
                "gitlab.com",
                True,
                "URL netloc 'gitlab.example.com' does not match gitlab_host 'gitlab.com'",
            ),
        ],
    )
    def test_validate_url_netloc(self, url, gitlab_host, should_raise, error_message):
        if should_raise:
            with pytest.raises(GitLabUrlParseError, match=error_message):
                GitLabUrlParser._validate_url_netloc(url, gitlab_host)
        else:
            # Should not raise an exception
            GitLabUrlParser._validate_url_netloc(url, gitlab_host)

    def test_validate_url_netloc_urlparse_exception_handling(self):
        url = "https://gitlab.com/namespace/project"
        gitlab_host = "gitlab.com"
        error_message = "Could not validate URL netloc"

        # Patch urlparse to raise an exception
        with patch("duo_workflow_service.gitlab.url_parser.urlparse") as mock_urlparse:
            mock_urlparse.side_effect = ValueError("Test exception")

            with pytest.raises(GitLabUrlParseError, match=f"{error_message}: {url}"):
                GitLabUrlParser._validate_url_netloc(url, gitlab_host)

    @pytest.mark.parametrize(
        "url, gitlab_host, expected_result",
        [
            # Test standard project URL
            (
                "https://gitlab.com/namespace/project",
                "gitlab.com",
                quote("namespace/project", safe=""),
            ),
            # Test project URL with trailing slash
            (
                "https://gitlab.com/namespace/project/",
                "gitlab.com",
                quote("namespace/project", safe=""),
            ),
            # Test project URL with issues path
            (
                "https://gitlab.com/namespace/project/-/issues",
                "gitlab.com",
                quote("namespace/project", safe=""),
            ),
            # Test project URL with custom GitLab instance
            (
                "https://gitlab.example.com/namespace/project",
                "gitlab.example.com",
                quote("namespace/project", safe=""),
            ),
            # Test project URL with encoded characters
            (
                "https://gitlab.com/namespace/project-with-dashes",
                "gitlab.com",
                quote("namespace/project-with-dashes", safe=""),
            ),
        ],
    )
    def test_parse_project_url(self, url, gitlab_host, expected_result):
        assert GitLabUrlParser.parse_project_url(url, gitlab_host) == expected_result

    @pytest.mark.parametrize(
        "url, gitlab_host, error_message",
        [
            # Test invalid URL (no project path)
            (
                "https://gitlab.com/",
                "gitlab.com",
                "Could not extract project path from URL",
            ),
            # Test URL with non-matching netloc
            (
                "https://gitlab.example.com/namespace/project",
                "gitlab.com",
                "URL netloc 'gitlab.example.com' does not match gitlab_host 'gitlab.com'",
            ),
        ],
    )
    def test_parse_project_url_error(self, url, gitlab_host, error_message):
        with pytest.raises(GitLabUrlParseError, match=error_message):
            GitLabUrlParser.parse_project_url(url, gitlab_host)

    @pytest.mark.parametrize(
        "url, gitlab_host, expected_project_path, expected_issue_id",
        [
            # Test standard issue URL
            (
                "https://gitlab.com/namespace/project/-/issues/42",
                "gitlab.com",
                quote("namespace/project", safe=""),
                42,
            ),
            # Test issue URL with custom GitLab instance
            (
                "https://gitlab.example.com/namespace/project/-/issues/42",
                "gitlab.example.com",
                quote("namespace/project", safe=""),
                42,
            ),
            # Test issue URL with encoded characters in project path
            (
                "https://gitlab.com/namespace/project-with-dashes/-/issues/42",
                "gitlab.com",
                quote("namespace/project-with-dashes", safe=""),
                42,
            ),
            # Test work item URL for issues
            (
                "https://gitlab.com/namespace/project/-/work_items/42",
                "gitlab.com",
                quote("namespace/project", safe=""),
                42,
            ),
        ],
    )
    def test_parse_issue_url(
        self, url, gitlab_host, expected_project_path, expected_issue_id
    ):
        project_path, issue_id = GitLabUrlParser.parse_issue_url(url, gitlab_host)
        assert project_path == expected_project_path
        assert issue_id == expected_issue_id

    @pytest.mark.parametrize(
        "url, gitlab_host, error_message",
        [
            # Test invalid URL (no issue ID)
            (
                "https://gitlab.com/namespace/project/-/issues",
                "gitlab.com",
                "Could not parse issue or work item URL",
            ),
            # Test invalid URL (issue ID not a number)
            (
                "https://gitlab.com/namespace/project/-/issues/abc",
                "gitlab.com",
                "Could not parse issue or work item URL",
            ),
            # Test invalid URL (not an issue URL)
            (
                "https://gitlab.com/namespace/project",
                "gitlab.com",
                "Could not parse issue or work item URL",
            ),
            # Test URL with non-matching netloc
            (
                "https://gitlab.example.com/namespace/project/-/issues/42",
                "gitlab.com",
                "URL netloc 'gitlab.example.com' does not match gitlab_host 'gitlab.com'",
            ),
        ],
    )
    def test_parse_issue_url_error(self, url, gitlab_host, error_message):
        with pytest.raises(GitLabUrlParseError, match=error_message):
            GitLabUrlParser.parse_issue_url(url, gitlab_host)

    @pytest.mark.parametrize(
        "url, expected_host",
        [
            ("https://gitlab.com/namespace/project.git", "gitlab.com"),
            ("https://gitlab.example.com/namespace/project.git", "gitlab.example.com"),
            ("https://gitlab.com/namespace/project", "gitlab.com"),
            (
                "https://gitlab.example.com:8080/namespace/project",
                "gitlab.example.com:8080",
            ),
        ],
    )
    def test_extract_host_from_url(self, url, expected_host):
        assert GitLabUrlParser.extract_host_from_url(url) == expected_host

    @pytest.mark.parametrize(
        "url",
        [
            "invalid-url",
            "http://",
        ],
    )
    def test_extract_host_from_url_error(self, url):
        with pytest.raises(GitLabUrlParseError):
            GitLabUrlParser.extract_host_from_url(url)

    @pytest.mark.parametrize(
        "url, gitlab_host, expected_result",
        [
            # Test project URL with subgroups
            (
                "https://gitlab.com/group/subgroup/project",
                "gitlab.com",
                quote("group/subgroup/project", safe=""),
            ),
            # Test project URL with multiple subgroups
            (
                "https://gitlab.com/group/subgroup1/subgroup2/project",
                "gitlab.com",
                quote("group/subgroup1/subgroup2/project", safe=""),
            ),
        ],
    )
    def test_parse_project_url_with_subgroups(self, url, gitlab_host, expected_result):
        assert GitLabUrlParser.parse_project_url(url, gitlab_host) == expected_result

    @pytest.mark.parametrize(
        "url, gitlab_host, expected_project_path, expected_issue_id",
        [
            # Test issue URL with subgroups
            (
                "https://gitlab.com/group/subgroup/project/-/issues/42",
                "gitlab.com",
                quote("group/subgroup/project", safe=""),
                42,
            ),
            # Test issue URL with multiple subgroups
            (
                "https://gitlab.com/group/subgroup1/subgroup2/project/-/issues/42",
                "gitlab.com",
                quote("group/subgroup1/subgroup2/project", safe=""),
                42,
            ),
        ],
    )
    def test_parse_issue_url_with_subgroups(
        self, url, gitlab_host, expected_project_path, expected_issue_id
    ):
        project_path, issue_id = GitLabUrlParser.parse_issue_url(url, gitlab_host)
        assert project_path == expected_project_path
        assert issue_id == expected_issue_id

    @pytest.mark.parametrize(
        "url, gitlab_host, expected_result",
        [
            # Test project URL with special characters
            (
                "https://gitlab.com/namespace/project with spaces",
                "gitlab.com",
                quote("namespace/project with spaces", safe=""),
            ),
            # Test project URL with Unicode characters
            (
                "https://gitlab.com/namespace/проект",  # Cyrillic characters
                "gitlab.com",
                quote("namespace/проект", safe=""),
            ),
            # Test project URL with already URL-encoded characters
            (
                "https://gitlab.com/namespace/project%20with%20spaces",
                "gitlab.com",
                quote("namespace/project with spaces", safe=""),
            ),
        ],
    )
    def test_parse_project_url_with_complex_encoding(
        self, url, gitlab_host, expected_result
    ):
        """Test parsing project URLs with complex encoding scenarios."""
        assert GitLabUrlParser.parse_project_url(url, gitlab_host) == expected_result

    @pytest.mark.parametrize(
        "url, gitlab_host, expected_project_path, expected_issue_id",
        [
            # Test issue URL with special characters
            (
                "https://gitlab.com/namespace/project with spaces/-/issues/42",
                "gitlab.com",
                quote("namespace/project with spaces", safe=""),
                42,
            ),
            # Test issue URL with Unicode characters
            (
                "https://gitlab.com/namespace/проект/-/issues/42",  # Cyrillic characters
                "gitlab.com",
                quote("namespace/проект", safe=""),
                42,
            ),
        ],
    )
    def test_parse_issue_url_with_complex_encoding(
        self, url, gitlab_host, expected_project_path, expected_issue_id
    ):
        project_path, issue_id = GitLabUrlParser.parse_issue_url(url, gitlab_host)
        assert project_path == expected_project_path
        assert issue_id == expected_issue_id

    @pytest.mark.parametrize(
        "url, gitlab_host, expected_project_path, expected_merge_request_id",
        [
            # Test standard merge request URL
            (
                "https://gitlab.com/namespace/project/-/merge_requests/123",
                "gitlab.com",
                quote("namespace/project", safe=""),
                123,
            ),
            # Test merge request URL with custom GitLab instance
            (
                "https://gitlab.example.com/namespace/project/-/merge_requests/123",
                "gitlab.example.com",
                quote("namespace/project", safe=""),
                123,
            ),
            # Test merge request URL with encoded characters in project path
            (
                "https://gitlab.com/namespace/project-with-dashes/-/merge_requests/123",
                "gitlab.com",
                quote("namespace/project-with-dashes", safe=""),
                123,
            ),
        ],
    )
    def test_parse_merge_request_url(
        self, url, gitlab_host, expected_project_path, expected_merge_request_id
    ):
        project_path, merge_request_id = GitLabUrlParser.parse_merge_request_url(
            url, gitlab_host
        )
        assert project_path == expected_project_path
        assert merge_request_id == expected_merge_request_id

    @pytest.mark.parametrize(
        "url, gitlab_host, error_message",
        [
            # Test invalid URL (no merge request ID)
            (
                "https://gitlab.com/namespace/project/-/merge_requests",
                "gitlab.com",
                "Could not parse merge request URL",
            ),
            # Test invalid URL (merge request ID not a number)
            (
                "https://gitlab.com/namespace/project/-/merge_requests/abc",
                "gitlab.com",
                "Could not parse merge request URL",
            ),
            # Test invalid URL (not a merge request URL)
            (
                "https://gitlab.com/namespace/project",
                "gitlab.com",
                "Could not parse merge request URL",
            ),
            # Test URL with non-matching netloc
            (
                "https://gitlab.example.com/namespace/project/-/merge_requests/123",
                "gitlab.com",
                "URL netloc 'gitlab.example.com' does not match gitlab_host 'gitlab.com'",
            ),
        ],
    )
    def test_parse_merge_request_url_error(self, url, gitlab_host, error_message):
        with pytest.raises(GitLabUrlParseError, match=error_message):
            GitLabUrlParser.parse_merge_request_url(url, gitlab_host)

    @pytest.mark.parametrize(
        "url, gitlab_host, expected_project_path, expected_merge_request_id",
        [
            # Test merge request URL with subgroups
            (
                "https://gitlab.com/group/subgroup/project/-/merge_requests/123",
                "gitlab.com",
                quote("group/subgroup/project", safe=""),
                123,
            ),
            # Test merge request URL with multiple subgroups
            (
                "https://gitlab.com/group/subgroup1/subgroup2/project/-/merge_requests/123",
                "gitlab.com",
                quote("group/subgroup1/subgroup2/project", safe=""),
                123,
            ),
        ],
    )
    def test_parse_merge_request_url_with_subgroups(
        self, url, gitlab_host, expected_project_path, expected_merge_request_id
    ):
        project_path, merge_request_id = GitLabUrlParser.parse_merge_request_url(
            url, gitlab_host
        )
        assert project_path == expected_project_path
        assert merge_request_id == expected_merge_request_id

    @pytest.mark.parametrize(
        "url, gitlab_host, expected_project_path, expected_merge_request_id",
        [
            # Test merge request URL with special characters
            (
                "https://gitlab.com/namespace/project with spaces/-/merge_requests/123",
                "gitlab.com",
                quote("namespace/project with spaces", safe=""),
                123,
            ),
            # Test merge request URL with Unicode characters
            (
                "https://gitlab.com/namespace/проект/-/merge_requests/123",  # Cyrillic characters
                "gitlab.com",
                quote("namespace/проект", safe=""),
                123,
            ),
        ],
    )
    def test_parse_merge_request_url_with_complex_encoding(
        self, url, gitlab_host, expected_project_path, expected_merge_request_id
    ):
        project_path, merge_request_id = GitLabUrlParser.parse_merge_request_url(
            url, gitlab_host
        )
        assert project_path == expected_project_path
        assert merge_request_id == expected_merge_request_id

    def test_extract_path_components_exception_handling(self):
        url = "https://gitlab.com/namespace/project"
        pattern = "]invalid-pattern["
        error_message = "Test error message"

        with pytest.raises(GitLabUrlParseError, match=f"{error_message}: {url}"):
            GitLabUrlParser._extract_path_components(url, pattern, error_message)

    @pytest.mark.parametrize(
        "url, gitlab_host, expected_group_path",
        [
            # Test standard group URL
            (
                "https://gitlab.com/groups/namespace/group",
                "gitlab.com",
                quote("namespace/group", safe=""),
            ),
            # Test group URL with custom GitLab instance
            (
                "https://gitlab.example.com/groups/namespace/group",
                "gitlab.example.com",
                quote("namespace/group", safe=""),
            ),
            # Test group URL with encoded characters in path
            (
                "https://gitlab.com/groups/namespace/group-with-dashes",
                "gitlab.com",
                quote("namespace/group-with-dashes", safe=""),
            ),
            # Test group URL with epics path
            (
                "https://gitlab.com/groups/namespace/group/-/epics",
                "gitlab.com",
                quote("namespace/group", safe=""),
            ),
            # Test group URL with multiple subgroups
            (
                "https://gitlab.com/groups/parent/subgroup/child",
                "gitlab.com",
                quote("parent/subgroup/child", safe=""),
            ),
        ],
    )
    def test_parse_group_url(self, url, gitlab_host, expected_group_path):
        group_path = GitLabUrlParser.parse_group_url(url, gitlab_host)
        assert group_path == expected_group_path

    @pytest.mark.parametrize(
        "url, gitlab_host, error_message",
        [
            # Test invalid URL (not a group URL)
            (
                "https://gitlab.com",
                "gitlab.com",
                "Could not extract group path from URL",
            ),
            # Test URL with non-matching netloc
            (
                "https://gitlab.example.com/namespace/group",
                "gitlab.com",
                "URL netloc 'gitlab.example.com' does not match gitlab_host 'gitlab.com'",
            ),
        ],
    )
    def test_parse_group_url_error(self, url, gitlab_host, error_message):
        with pytest.raises(GitLabUrlParseError, match=error_message):
            GitLabUrlParser.parse_group_url(url, gitlab_host)

    @pytest.mark.parametrize(
        "url, gitlab_host, expected_group_path, expected_epic_id",
        [
            # Test standard epic URL
            (
                "https://gitlab.com/groups/namespace/group/-/epics/123",
                "gitlab.com",
                quote("namespace/group", safe=""),
                123,
            ),
            # Test epic URL with custom GitLab instance
            (
                "https://gitlab.example.com/namespace/group/-/epics/123",
                "gitlab.example.com",
                quote("namespace/group", safe=""),
                123,
            ),
            # Test epic URL with encoded characters in path
            (
                "https://gitlab.com/namespace/group-with-dashes/-/epics/123",
                "gitlab.com",
                quote("namespace/group-with-dashes", safe=""),
                123,
            ),
            # Test epic URL with multiple subgroups
            (
                "https://gitlab.com/parent/subgroup/group/-/epics/123",
                "gitlab.com",
                quote("parent/subgroup/group", safe=""),
                123,
            ),
        ],
    )
    def test_parse_epic_url(
        self, url, gitlab_host, expected_group_path, expected_epic_id
    ):
        group_path, epic_id = GitLabUrlParser.parse_epic_url(url, gitlab_host)
        assert group_path == expected_group_path
        assert epic_id == expected_epic_id

    @pytest.mark.parametrize(
        "url, gitlab_host, error_message",
        [
            # Test invalid URL (no epic ID)
            (
                "https://gitlab.com/namespace/group/-/epics",
                "gitlab.com",
                "Could not parse epic URL",
            ),
            # Test invalid URL (epic ID not a number)
            (
                "https://gitlab.com/namespace/group/-/epics/abc",
                "gitlab.com",
                "Could not parse epic URL",
            ),
            # Test invalid URL (not an epic URL)
            (
                "https://gitlab.com/namespace/group",
                "gitlab.com",
                "Could not parse epic URL",
            ),
            # Test URL with non-matching netloc
            (
                "https://gitlab.example.com/namespace/group/-/epics/123",
                "gitlab.com",
                "URL netloc 'gitlab.example.com' does not match gitlab_host 'gitlab.com'",
            ),
        ],
    )
    def test_parse_epic_url_error(self, url, gitlab_host, error_message):
        with pytest.raises(GitLabUrlParseError, match=error_message):
            GitLabUrlParser.parse_epic_url(url, gitlab_host)

    @pytest.mark.parametrize(
        "url, gitlab_host, expected_project_path, expected_job_id",
        [
            # Test standard job URL
            (
                "https://gitlab.com/namespace/project/-/jobs/123",
                "gitlab.com",
                quote("namespace/project", safe=""),
                123,
            ),
            # Test job URL with custom GitLab instance
            (
                "https://gitlab.example.com/namespace/project/-/jobs/123",
                "gitlab.example.com",
                quote("namespace/project", safe=""),
                123,
            ),
            # Test job URL with encoded characters in path
            (
                "https://gitlab.com/namespace/project-with-dashes/-/jobs/123",
                "gitlab.com",
                quote("namespace/project-with-dashes", safe=""),
                123,
            ),
            # Test job URL with subgroups
            (
                "https://gitlab.com/group/subgroup/project/-/jobs/123",
                "gitlab.com",
                quote("group/subgroup/project", safe=""),
                123,
            ),
        ],
    )
    def test_parse_job_url(
        self, url, gitlab_host, expected_project_path, expected_job_id
    ):
        project_path, job_id = GitLabUrlParser.parse_job_url(url, gitlab_host)
        assert project_path == expected_project_path
        assert job_id == expected_job_id

    @pytest.mark.parametrize(
        "url, gitlab_host, error_message",
        [
            # Test invalid URL (no job ID)
            (
                "https://gitlab.com/namespace/project/-/jobs",
                "gitlab.com",
                "Could not parse job URL",
            ),
            # Test invalid URL (job ID not a number)
            (
                "https://gitlab.com/namespace/project/-/jobs/abc",
                "gitlab.com",
                "Could not parse job URL",
            ),
            # Test invalid URL (not a job URL)
            (
                "https://gitlab.com/namespace/project",
                "gitlab.com",
                "Could not parse job URL",
            ),
            # Test URL with non-matching netloc
            (
                "https://gitlab.example.com/namespace/project/-/jobs/123",
                "gitlab.com",
                "URL netloc 'gitlab.example.com' does not match gitlab_host 'gitlab.com'",
            ),
        ],
    )
    def test_parse_job_url_error(self, url, gitlab_host, error_message):
        with pytest.raises(GitLabUrlParseError, match=error_message):
            GitLabUrlParser.parse_job_url(url, gitlab_host)

    @pytest.mark.parametrize(
        "url, gitlab_host, expected_project_path, expected_pipeline_id",
        [
            # Test standard pipeline URL
            (
                "https://gitlab.com/namespace/project/-/pipelines/123",
                "gitlab.com",
                quote("namespace/project", safe=""),
                123,
            ),
            # Test pipeline URL with custom GitLab instance
            (
                "https://gitlab.example.com/namespace/project/-/pipelines/123",
                "gitlab.example.com",
                quote("namespace/project", safe=""),
                123,
            ),
            # Test pipeline URL with encoded characters in path
            (
                "https://gitlab.com/namespace/project-with-dashes/-/pipelines/123",
                "gitlab.com",
                quote("namespace/project-with-dashes", safe=""),
                123,
            ),
            # Test pipeline URL with subgroups
            (
                "https://gitlab.com/group/subgroup/project/-/pipelines/123",
                "gitlab.com",
                quote("group/subgroup/project", safe=""),
                123,
            ),
        ],
    )
    def test_parse_pipeline_url(
        self, url, gitlab_host, expected_project_path, expected_pipeline_id
    ):
        project_path, pipeline_id = GitLabUrlParser.parse_pipeline_url(url, gitlab_host)
        assert project_path == expected_project_path
        assert pipeline_id == expected_pipeline_id

    @pytest.mark.parametrize(
        "url, gitlab_host, error_message",
        [
            # Test invalid URL (no pipeline ID)
            (
                "https://gitlab.com/namespace/project/-/pipelines",
                "gitlab.com",
                "Could not parse pipeline URL",
            ),
            # Test invalid URL (pipeline ID not a number)
            (
                "https://gitlab.com/namespace/project/-/pipelines/abc",
                "gitlab.com",
                "Could not parse pipeline URL",
            ),
            # Test invalid URL (not a pipeline URL)
            (
                "https://gitlab.com/namespace/project",
                "gitlab.com",
                "Could not parse pipeline URL",
            ),
            # Test URL with non-matching netloc
            (
                "https://gitlab.example.com/namespace/project/-/pipelines/123",
                "gitlab.com",
                "URL netloc 'gitlab.example.com' does not match gitlab_host 'gitlab.com'",
            ),
        ],
    )
    def test_parse_pipeline_url_error(self, url, gitlab_host, error_message):
        with pytest.raises(GitLabUrlParseError, match=error_message):
            GitLabUrlParser.parse_pipeline_url(url, gitlab_host)

    @pytest.mark.parametrize(
        "url, gitlab_host, expected_project_path, expected_ref, expected_file_path",
        [
            (
                "https://gitlab.com/namespace/project/-/blob/master/README.md",
                "gitlab.com",
                quote("namespace/project", safe=""),
                "master",
                "README.md",
            ),
            (
                "https://gitlab.example.com/namespace/project/-/blob/main/README.md",
                "gitlab.example.com",
                quote("namespace/project", safe=""),
                "main",
                "README.md",
            ),
            (
                "https://gitlab.com/namespace/project-with-dashes/-/blob/master/README.md",
                "gitlab.com",
                quote("namespace/project-with-dashes", safe=""),
                "master",
                "README.md",
            ),
            (
                "https://gitlab.com/namespace/project/-/blob/master/src/main.py",
                "gitlab.com",
                quote("namespace/project", safe=""),
                "master",
                "src/main.py",
            ),
            (
                "https://gitlab.com/namespace/project/-/blob/v1.0.0/README.md",
                "gitlab.com",
                quote("namespace/project", safe=""),
                "v1.0.0",
                "README.md",
            ),
            (
                "https://gitlab.com/namespace/project/-/blob/abc123def456/README.md",
                "gitlab.com",
                quote("namespace/project", safe=""),
                "abc123def456",
                "README.md",
            ),
        ],
        ids=[
            "standard_repository_url",
            "custom_gitlab_instance",
            "project_with_dashes",
            "file_in_subdirectory",
            "tag_as_ref",
            "commit_hash_as_ref",
        ],
    )
    def test_parse_repository_file_url(
        self, url, gitlab_host, expected_project_path, expected_ref, expected_file_path
    ):
        project_path, ref, file_path = GitLabUrlParser.parse_repository_file_url(
            url, gitlab_host
        )
        assert project_path == expected_project_path
        assert ref == expected_ref
        assert file_path == expected_file_path

    @pytest.mark.parametrize(
        "url, gitlab_host, error_message",
        [
            (
                "https://gitlab.com/namespace/project",
                "gitlab.com",
                "Could not parse repository file URL",
            ),
            (
                "https://gitlab.com/namespace/project/-/blob/master",
                "gitlab.com",
                "Could not parse repository file URL",
            ),
            (
                "https://gitlab.com/namespace/project/-/tree/master/src",
                "gitlab.com",
                "Could not parse repository file URL",
            ),
            (
                "https://gitlab.example.com/namespace/project/-/blob/master/README.md",
                "gitlab.com",
                "URL netloc 'gitlab.example.com' does not match gitlab_host 'gitlab.com'",
            ),
        ],
        ids=[
            "no_blob_path",
            "no_file_path",
            "not_blob_url",
            "non_matching_netloc",
        ],
    )
    def test_parse_repository_file_url_error(self, url, gitlab_host, error_message):
        with pytest.raises(GitLabUrlParseError, match=error_message):
            GitLabUrlParser.parse_repository_file_url(url, gitlab_host)

    @pytest.mark.parametrize(
        "url, gitlab_host, expected_project_path, expected_ref, expected_file_path",
        [
            (
                "https://gitlab.com/group/subgroup/project/-/blob/master/README.md",
                "gitlab.com",
                quote("group/subgroup/project", safe=""),
                "master",
                "README.md",
            ),
            (
                "https://gitlab.com/group/subgroup1/subgroup2/project/-/blob/master/README.md",
                "gitlab.com",
                quote("group/subgroup1/subgroup2/project", safe=""),
                "master",
                "README.md",
            ),
        ],
        ids=["with_subgroups", "with_multiple_subgroups"],
    )
    def test_parse_repository_file_url_with_subgroups(
        self, url, gitlab_host, expected_project_path, expected_ref, expected_file_path
    ):
        project_path, ref, file_path = GitLabUrlParser.parse_repository_file_url(
            url, gitlab_host
        )
        assert project_path == expected_project_path
        assert ref == expected_ref
        assert file_path == expected_file_path

    @pytest.mark.parametrize(
        "url, gitlab_host, expected_project_path, expected_ref, expected_file_path",
        [
            (
                "https://gitlab.com/namespace/project/-/blob/master/file with spaces.txt",
                "gitlab.com",
                quote("namespace/project", safe=""),
                "master",
                "file with spaces.txt",
            ),
            (
                "https://gitlab.com/namespace/project with spaces/-/blob/master/README.md",
                "gitlab.com",
                quote("namespace/project with spaces", safe=""),
                "master",
                "README.md",
            ),
            (
                "https://gitlab.com/namespace/project/-/blob/master/документ.md",  # Cyrillic characters
                "gitlab.com",
                quote("namespace/project", safe=""),
                "master",
                "документ.md",
            ),
            (
                "https://gitlab.com/namespace/проект/-/blob/master/README.md",  # Cyrillic characters
                "gitlab.com",
                quote("namespace/проект", safe=""),
                "master",
                "README.md",
            ),
            (
                "https://gitlab.com/namespace/project%20with%20spaces/-/blob/master/file%20with%20spaces.txt",
                "gitlab.com",
                quote("namespace/project with spaces", safe=""),
                "master",
                "file with spaces.txt",
            ),
        ],
        ids=[
            "special_characters_in_path",
            "special_characters_in_project",
            "unicode_characters_in_path",
            "unicode_characters_in_project",
            "already_url_encoded_characters",
        ],
    )
    def test_parse_repository_file_url_with_complex_encoding(
        self, url, gitlab_host, expected_project_path, expected_ref, expected_file_path
    ):
        project_path, ref, file_path = GitLabUrlParser.parse_repository_file_url(
            url, gitlab_host
        )
        assert project_path == expected_project_path
        assert ref == expected_ref
        assert file_path == expected_file_path

    @pytest.mark.parametrize(
        "url, gitlab_host, expected_project_path, expected_commit_sha",
        [
            # Test standard commit URL
            (
                "https://gitlab.com/namespace/project/-/commit/c34bb66f7a5e3a45b5e2d70edd9be12d64855cd6",
                "gitlab.com",
                quote("namespace/project", safe=""),
                "c34bb66f7a5e3a45b5e2d70edd9be12d64855cd6",
            ),
            # Test commit URL with custom GitLab instance
            (
                "https://gitlab.example.com/namespace/project/-/commit/c34bb66f7a5e3a45b5e2d70edd9be12d64855cd6",
                "gitlab.example.com",
                quote("namespace/project", safe=""),
                "c34bb66f7a5e3a45b5e2d70edd9be12d64855cd6",
            ),
            # Test commit URL with subgroups
            (
                "https://gitlab.com/group/subgroup/project/-/commit/c34bb66f7a5e3a45b5e2d70edd9be12d64855cd6",
                "gitlab.com",
                quote("group/subgroup/project", safe=""),
                "c34bb66f7a5e3a45b5e2d70edd9be12d64855cd6",
            ),
            # Test commit URL with encoded characters in project path
            (
                "https://gitlab.com/namespace/project-with-dashes/-/commit/c34bb66f7a5e3a45b5e2d70edd9be12d64855cd6",
                "gitlab.com",
                quote("namespace/project-with-dashes", safe=""),
                "c34bb66f7a5e3a45b5e2d70edd9be12d64855cd6",
            ),
            # Test commit URL with short SHA
            (
                "https://gitlab.com/namespace/project/-/commit/c34bb66f",
                "gitlab.com",
                quote("namespace/project", safe=""),
                "c34bb66f",
            ),
        ],
    )
    def test_parse_commit_url(
        self, url, gitlab_host, expected_project_path, expected_commit_sha
    ):
        project_path, commit_sha = GitLabUrlParser.parse_commit_url(url, gitlab_host)
        assert project_path == expected_project_path
        assert commit_sha == expected_commit_sha

    @pytest.mark.parametrize(
        "url, gitlab_host, error_message",
        [
            # Test invalid URL (no commit SHA)
            (
                "https://gitlab.com/namespace/project/-/commit",
                "gitlab.com",
                "Could not parse commit URL",
            ),
            # Test invalid URL (not a commit URL)
            (
                "https://gitlab.com/namespace/project",
                "gitlab.com",
                "Could not parse commit URL",
            ),
            # Test URL with invalid SHA format
            (
                "https://gitlab.com/namespace/project/-/commit/invalid-sha",
                "gitlab.com",
                "Could not parse commit URL",
            ),
            # Test URL with non-matching netloc
            (
                "https://gitlab.example.com/namespace/project/-/commit/c34bb66f7a5e3a45b5e2d70edd9be12d64855cd6",
                "gitlab.com",
                "URL netloc 'gitlab.example.com' does not match gitlab_host 'gitlab.com'",
            ),
        ],
    )
    def test_parse_commit_url_error(self, url, gitlab_host, error_message):
        with pytest.raises(GitLabUrlParseError, match=error_message):
            GitLabUrlParser.parse_commit_url(url, gitlab_host)

    @pytest.mark.parametrize(
        "url, gitlab_host, expected_parent_type, expected_path, expected_iid",
        [
            # Group-level work item
            (
                "https://gitlab.com/groups/namespace/group/-/work_items/42",
                "gitlab.com",
                "group",
                "namespace/group",
                42,
            ),
            # Project-level work item
            (
                "https://gitlab.com/namespace/project/-/work_items/99",
                "gitlab.com",
                "project",
                "namespace/project",
                99,
            ),
            # Subgroup project
            (
                "https://gitlab.com/groups/parent/subgroup/-/work_items/123",
                "gitlab.com",
                "group",
                "parent/subgroup",
                123,
            ),
            # Deep nested project (non-group)
            (
                "https://gitlab.com/parent/subgroup/project/-/work_items/7",
                "gitlab.com",
                "project",
                "parent/subgroup/project",
                7,
            ),
            # Project with dashes
            (
                "https://gitlab.com/org/my-project-with-dash/-/work_items/55",
                "gitlab.com",
                "project",
                "org/my-project-with-dash",
                55,
            ),
            # Issues URL - project level
            (
                "https://gitlab.com/namespace/project/-/issues/42",
                "gitlab.com",
                "project",
                "namespace/project",
                42,
            ),
            # Issues URL - with subgroups
            (
                "https://gitlab.com/parent/subgroup/project/-/issues/99",
                "gitlab.com",
                "project",
                "parent/subgroup/project",
                99,
            ),
            # Issues URL - project with dashes
            (
                "https://gitlab.com/org/my-project-with-dash/-/issues/123",
                "gitlab.com",
                "project",
                "org/my-project-with-dash",
                123,
            ),
            # Epics URL - group level
            (
                "https://gitlab.com/groups/namespace/group/-/epics/42",
                "gitlab.com",
                "group",
                "namespace/group",
                42,
            ),
            # Epics URL - without explicit groups prefix
            (
                "https://gitlab.com/groups/namespace/group/-/epics/99",
                "gitlab.com",
                "group",
                "namespace/group",
                99,
            ),
            # Epics URL - with subgroups
            (
                "https://gitlab.com/groups/parent/subgroup/-/epics/123",
                "gitlab.com",
                "group",
                "parent/subgroup",
                123,
            ),
            # Epics URL - multiple nested subgroups
            (
                "https://gitlab.com/groups/parent/subgroup1/subgroup2/-/epics/7",
                "gitlab.com",
                "group",
                "parent/subgroup1/subgroup2",
                7,
            ),
            # Custom GitLab instance - work_items
            (
                "https://gitlab.example.com/namespace/project/-/work_items/42",
                "gitlab.example.com",
                "project",
                "namespace/project",
                42,
            ),
            # Custom GitLab instance - issues
            (
                "https://gitlab.example.com/namespace/project/-/issues/99",
                "gitlab.example.com",
                "project",
                "namespace/project",
                99,
            ),
            # Custom GitLab instance - epics
            (
                "https://gitlab.example.com/groups/namespace/group/-/epics/123",
                "gitlab.example.com",
                "group",
                "namespace/group",
                123,
            ),
        ],
        ids=[
            "group_work_item",
            "project_work_item",
            "subgroup_work_item",
            "nested_project_work_item",
            "project_with_dashes_work_item",
            "project_issue",
            "project_issue_with_subgroups",
            "project_issue_with_dashes",
            "group_epic",
            "group_epic_without_groups_prefix",
            "group_epic_with_subgroups",
            "group_epic_nested_subgroups",
            "custom_instance_work_item",
            "custom_instance_issue",
            "custom_instance_epic",
        ],
    )
    def test_parse_work_item_url_success(
        self, url, gitlab_host, expected_parent_type, expected_path, expected_iid
    ):
        result = GitLabUrlParser.parse_work_item_url(url, gitlab_host)
        assert isinstance(result, ParsedWorkItemUrl)
        assert result.parent_type == expected_parent_type
        assert result.full_path == expected_path
        assert result.work_item_iid == expected_iid

    @pytest.mark.parametrize(
        "url, gitlab_host, error_message",
        [
            # Not a work item URL
            (
                "https://gitlab.com/groups/namespace/group",
                "gitlab.com",
                "Not a work item URL",
            ),
            # Incorrect host
            (
                "https://gitlab.example.com/groups/namespace/group/-/work_items/1",
                "gitlab.com",
                "URL netloc 'gitlab.example.com' does not match gitlab_host 'gitlab.com'",
            ),
            # Malformed work item URL (no IID)
            (
                "https://gitlab.com/groups/namespace/group/-/work_items/",
                "gitlab.com",
                "Not a work item URL",
            ),
            # Missing dash section
            (
                "https://gitlab.com/groups/namespace/group/work_items/42",
                "gitlab.com",
                "Not a work item URL",
            ),
            # Non-numeric IID
            (
                "https://gitlab.com/groups/namespace/group/-/work_items/abc",
                "gitlab.com",
                "Could not parse work item URL",
            ),
        ],
        ids=[
            "not_a_work_item_url",
            "incorrect_host",
            "missing_iid",
            "missing_dash_section",
            "non_numeric_iid",
        ],
    )
    def test_parse_work_item_url_errors(self, url, gitlab_host, error_message):
        with pytest.raises(GitLabUrlParseError, match=error_message):
            GitLabUrlParser.parse_work_item_url(url, gitlab_host)

    @pytest.mark.parametrize(
        "url, expected_parent_type",
        [
            # Explicit group path
            ("https://gitlab.com/groups/mygroup", "group"),
            ("https://gitlab.com/groups/mygroup/-/work_items/1", "group"),
            # Explicit project path
            ("https://gitlab.com/projects/mygroup/myproject", "project"),
            ("https://gitlab.com/projects/mygroup/myproject/-/work_items/1", "project"),
            # Ambiguous: one segment, should default to group
            ("https://gitlab.com/mygroup", "group"),
            # Ambiguous: two or more segments, should default to project
            ("https://gitlab.com/mygroup/myproject", "project"),
            ("https://gitlab.com/parent/subgroup/myproject", "project"),
            # Paths with trailing slashes
            ("https://gitlab.com/groups/mygroup/", "group"),
            ("https://gitlab.com/mygroup/myproject/", "project"),
            # Mixed casing
            ("https://gitlab.com/GROUPS/MyGroup", "group"),
            ("https://gitlab.com/PROJECTS/MyGroup/MyProject", "project"),
        ],
    )
    def test_detect_parent_type(self, url, expected_parent_type):
        assert GitLabUrlParser.detect_parent_type(url) == expected_parent_type


H = "https://host"
SHA = "c34bb66f7a5e3a45b5e2d70edd9be12d64855cd6"


class TestRelativeUrlRoot:
    @pytest.mark.parametrize("root", ["/git", "/a/b"])
    @pytest.mark.parametrize(
        "method, path, expected",
        [
            ("parse_project_url", "acme/app", "acme%2Fapp"),
            ("parse_project_url", "acme/sub/app/-/issues", "acme%2Fsub%2Fapp"),
            ("parse_group_url", "groups/acme/sub", "acme%2Fsub"),
            ("parse_group_url", "acme/sub", "acme%2Fsub"),
            ("parse_issue_url", "acme/app/-/issues/4", ("acme%2Fapp", 4)),
            ("parse_issue_url", "acme/app/-/work_items/4", ("acme%2Fapp", 4)),
            ("parse_epic_url", "groups/acme/-/epics/5", ("acme", 5)),
            (
                "parse_merge_request_url",
                "acme/app/-/merge_requests/1",
                ("acme%2Fapp", 1),
            ),
            ("parse_job_url", "acme/app/-/jobs/2", ("acme%2Fapp", 2)),
            ("parse_pipeline_url", "acme/app/-/pipelines/3", ("acme%2Fapp", 3)),
            (
                "parse_repository_file_url",
                "acme/app/-/blob/main/src/a.py",
                ("acme%2Fapp", "main", "src/a.py"),
            ),
            ("parse_commit_url", f"acme/app/-/commit/{SHA}", ("acme%2Fapp", SHA)),
        ],
    )
    def test_root_is_stripped(self, root, method, path, expected):
        url = f"{H}{root}/{path}"

        parse = getattr(GitLabUrlParser, method)

        assert parse(url, "host", relative_url_root=root) == expected
        # The root is retained when the caller does not pass it, as before.
        assert parse(url, "host") != expected

    @pytest.mark.parametrize("root", ["/git", "/git/", "git"])
    def test_root_spelling_is_normalized(self, root):
        url = f"{H}/git/acme/app/-/jobs/2"

        assert GitLabUrlParser.parse_job_url(url, "host", relative_url_root=root) == (
            "acme%2Fapp",
            2,
        )

    def test_look_alike_is_not_stripped(self):
        url = f"{H}/git-tools/foo/-/jobs/2"

        assert GitLabUrlParser.parse_job_url(url, "host", relative_url_root="/git") == (
            "git-tools%2Ffoo",
            2,
        )

    def test_root_absent_from_url_is_ignored(self):
        url = f"{H}/acme/app/-/jobs/2"

        assert GitLabUrlParser.parse_job_url(url, "host", relative_url_root="/git") == (
            "acme%2Fapp",
            2,
        )

    def test_root_only_url_has_no_project(self):
        with pytest.raises(GitLabUrlParseError):
            GitLabUrlParser.parse_project_url(
                f"{H}/git", "host", relative_url_root="/git"
            )

    @pytest.mark.parametrize(
        "path, parent_type, full_path",
        [
            ("groups/acme/-/work_items/1", "group", "acme"),
            ("groups/acme/sub/-/epics/1", "group", "acme/sub"),
            ("acme/app/-/issues/1", "project", "acme/app"),
            ("acme/app/-/work_items/1", "project", "acme/app"),
        ],
    )
    def test_parse_work_item_url(self, path, parent_type, full_path):
        result = GitLabUrlParser.parse_work_item_url(
            f"{H}/git/{path}", "host", relative_url_root="/git"
        )

        assert result == ParsedWorkItemUrl(parent_type, full_path, 1)

    @pytest.mark.parametrize(
        "path, root, expected",
        [
            ("git/groups/acme", "/git", "group"),
            ("git/acme", "/git", "group"),
            ("git/acme/app", "/git", "project"),
            ("git-tools/acme", "/git", "project"),
            ("acme", "", "group"),
            ("git/acme", "", "project"),
        ],
    )
    def test_detect_parent_type(self, path, root, expected):
        assert (
            GitLabUrlParser.detect_parent_type(f"{H}/{path}", relative_url_root=root)
            == expected
        )

    def test_project_path_from_web_url(self):
        assert (
            GitLabUrlParser.project_path_from_web_url(f"{H}/git/acme/app", "/git")
            == "acme/app"
        )
        assert (
            GitLabUrlParser.project_path_from_web_url(f"{H}/git/acme/app")
            == "git/acme/app"
        )


class TestSanitizeUrlCredentials:
    @pytest.mark.parametrize(
        "url, expected",
        [
            # No userinfo: unchanged
            (
                "https://gitlab.com/group/project.git",
                "https://gitlab.com/group/project.git",
            ),
            ("https://gitlab.com/group/project", "https://gitlab.com/group/project"),
            ("", ""),
            # OAuth token userinfo, as built by Rails oauth_remote_commands
            (
                "https://oauth:0123456789abcdef@gitlab.com/group/project.git",
                "https://gitlab.com/group/project.git",
            ),
            # Username-only userinfo
            (
                "https://oauth@gitlab.example.com/group/project.git",
                "https://gitlab.example.com/group/project.git",
            ),
            # Userinfo with a non-default port is kept, minus the credentials
            (
                "https://oauth:token@gitlab.example.com:8443/group/project.git",
                "https://gitlab.example.com:8443/group/project.git",
            ),
            # URL-encoded characters in the password still count as userinfo
            (
                "https://user:p%40ss%3Aword@gitlab.com/group/project.git",
                "https://gitlab.com/group/project.git",
            ),
            # Query and fragment survive sanitization
            (
                "https://oauth:token@gitlab.com/group/project.git?foo=bar#frag",
                "https://gitlab.com/group/project.git?foo=bar#frag",
            ),
            # SCP-like SSH syntax has no URL userinfo: unchanged
            ("git@gitlab.com:group/project.git", "git@gitlab.com:group/project.git"),
            # A '@' in the path is not userinfo: unchanged
            (
                "https://gitlab.com/group/project/-/tree/@head",
                "https://gitlab.com/group/project/-/tree/@head",
            ),
            # Unparsable port fails closed rather than leaking credentials
            ("https://oauth:token@gitlab.com:notaport/project.git", ""),
        ],
        ids=[
            "clean_https_url",
            "clean_https_url_no_suffix",
            "empty",
            "oauth_token_userinfo",
            "username_only_userinfo",
            "userinfo_with_port",
            "url_encoded_password",
            "query_and_fragment_preserved",
            "scp_like_ssh",
            "at_sign_in_path",
            "invalid_port_fails_closed",
        ],
    )
    def test_sanitize_url_credentials(self, url, expected):
        assert sanitize_url_credentials(url) == expected
