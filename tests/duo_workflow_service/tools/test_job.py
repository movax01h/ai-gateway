# pylint: disable=import-outside-toplevel
import json
from unittest.mock import AsyncMock, Mock, patch

import pytest
from langchain_core.tools import ToolException

from duo_workflow_service.gitlab.http_client import GitLabHttpResponse
from duo_workflow_service.tools.job import GetLogsFromJob, GetLogsFromJobInput


@pytest.fixture(name="gitlab_client_mock")
def gitlab_client_mock_fixture():
    return Mock()


@pytest.fixture(name="metadata")
def metadata_fixture(gitlab_client_mock):
    return {
        "gitlab_client": gitlab_client_mock,
        "gitlab_host": "gitlab.com",
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "url,project_id,job_id,expected_path",
    [
        # Test with only URL
        (
            "https://gitlab.com/namespace/project/-/jobs/123",
            None,
            None,
            "/api/v4/projects/namespace%2Fproject/jobs/123/trace",
        ),
        # Test with URL and matching project_id and job_id
        (
            "https://gitlab.com/namespace/project/-/jobs/123",
            "namespace%2Fproject",
            123,
            "/api/v4/projects/namespace%2Fproject/jobs/123/trace",
        ),
    ],
)
async def test_get_job_logs_with_url_success(
    url, project_id, job_id, expected_path, gitlab_client_mock, metadata
):
    mock_response = GitLabHttpResponse(
        status_code=200,
        body="Job 123 trace log",
    )
    gitlab_client_mock.aget = AsyncMock(return_value=mock_response)

    tool = GetLogsFromJob(metadata=metadata)

    response = await tool._arun(url=url, project_id=project_id, job_id=job_id)

    expected_response = json.dumps(
        {
            "job_id": 123,
            "trace": "Job 123 trace log",
        }
    )
    assert response == expected_response

    gitlab_client_mock.aget.assert_called_once_with(
        path=expected_path, parse_json=False
    )


@pytest.mark.asyncio
async def test_get_job_logs(gitlab_client_mock, metadata):
    mock_response = GitLabHttpResponse(
        status_code=200,
        body="Job 1 trace log",
    )
    gitlab_client_mock.aget = AsyncMock(return_value=mock_response)

    tool = GetLogsFromJob(metadata=metadata)

    response = await tool.arun({"project_id": "1", "job_id": "1"})

    # Validate the output
    expected_response = {
        "job_id": 1,
        "trace": "Job 1 trace log",
    }

    assert json.loads(response) == expected_response

    gitlab_client_mock.aget.assert_called_once_with(
        path="/api/v4/projects/1/jobs/1/trace", parse_json=False
    )


@pytest.mark.asyncio
async def test_get_job_logs_for_invalid_job(gitlab_client_mock, metadata):
    mock_response = GitLabHttpResponse(
        status_code=200,
        body="No job found",
    )
    gitlab_client_mock.aget = AsyncMock(return_value=mock_response)

    tool = GetLogsFromJob(metadata=metadata)

    response = await tool.arun({"project_id": "1", "job_id": "123"})

    expected_response = {"job_id": 123, "trace": "No job found"}

    assert json.loads(response) == expected_response

    gitlab_client_mock.aget.assert_called_once_with(
        path="/api/v4/projects/1/jobs/123/trace",
        parse_json=False,
    )


@pytest.mark.asyncio
async def test_get_job_logs_empty_trace(gitlab_client_mock, metadata):
    mock_response = GitLabHttpResponse(
        status_code=200,
        body="",
    )
    gitlab_client_mock.aget = AsyncMock(return_value=mock_response)

    tool = GetLogsFromJob(metadata=metadata)

    response = await tool._arun(project_id="1", job_id="123")

    assert response == "No job found"

    gitlab_client_mock.aget.assert_called_once_with(
        path="/api/v4/projects/1/jobs/123/trace",
        parse_json=False,
    )


@pytest.mark.parametrize(
    "input_data,expected_message",
    [
        (
            GetLogsFromJobInput(project_id=123, job_id=456),
            "Get logs for job #456 in project 123",
        ),
        (
            GetLogsFromJobInput(url="https://gitlab.com/namespace/project/-/jobs/42"),
            "Get logs for https://gitlab.com/namespace/project/-/jobs/42",
        ),
    ],
)
def test_get_job_logs_format_display_message(input_data, expected_message):
    tool = GetLogsFromJob(description="Get job logs description")
    message = tool.format_display_message(input_data)
    assert message == expected_message


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "url,project_id,job_id,error_contains",
    [
        # URL and project_id both given, but don't match
        (
            "https://gitlab.com/namespace/project/-/jobs/123",
            "different%2Fproject",
            123,
            "Project ID mismatch",
        ),
        # URL and job_id both given, but don't match
        (
            "https://gitlab.com/namespace/project/-/jobs/123",
            "namespace%2Fproject",
            456,
            "Job ID mismatch",
        ),
        # URL given isn't a job URL (it's just a project URL)
        (
            "https://gitlab.com/namespace/project",
            None,
            None,
            "Failed to parse URL",
        ),
    ],
)
async def test_get_job_logs_with_url_error(
    url, project_id, job_id, error_contains, gitlab_client_mock, metadata
):
    tool = GetLogsFromJob(metadata=metadata)

    with pytest.raises(ToolException, match=error_contains):
        await tool._arun(url=url, project_id=project_id, job_id=job_id)

    gitlab_client_mock.aget.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "project_id,job_id,expected_errors",
    [
        # Both project_id and job_id are missing
        (
            None,
            None,
            [
                "'project_id' must be provided when 'url' is not",
                "'job_id' must be provided when 'url' is not",
            ],
        ),
        # Only project_id is missing
        (
            None,
            123,
            ["'project_id' must be provided when 'url' is not"],
        ),
        # Only job_id is missing
        (
            "namespace%2Fproject",
            None,
            ["'job_id' must be provided when 'url' is not"],
        ),
    ],
)
async def test_validate_job_url_missing_params(
    project_id, job_id, expected_errors, gitlab_client_mock, metadata
):
    tool = GetLogsFromJob(metadata=metadata)

    with pytest.raises(ToolException) as exc_info:
        await tool._arun(project_id=project_id, job_id=job_id)

    error_message = str(exc_info.value)
    for error in expected_errors:
        assert error in error_message

    gitlab_client_mock.aget.assert_not_called()


@pytest.mark.asyncio
async def test_get_job_logs_api_exception(gitlab_client_mock, metadata):
    gitlab_client_mock.aget = AsyncMock(side_effect=Exception("API error"))

    tool = GetLogsFromJob(metadata=metadata)

    with pytest.raises(Exception, match="API error"):
        await tool._arun(project_id="1", job_id="123")

    gitlab_client_mock.aget.assert_called_once_with(
        path="/api/v4/projects/1/jobs/123/trace",
        parse_json=False,
    )


def test_get_job_logs_has_from_end_truncation_config():
    """Test that GetLogsFromJob is configured with from end truncation."""
    from duo_workflow_service.tools.tool_output_manager import TruncationDirection

    tool = GetLogsFromJob(description="Get job logs description")

    # Verify truncation config is set correctly
    assert tool.truncation_config.max_bytes == 200 * 1024
    assert tool.truncation_config.truncated_size == 150 * 1024
    assert tool.truncation_config.direction == TruncationDirection.FROM_END


@pytest.mark.asyncio
async def test_get_job_logs_truncates_large_logs_from_end(gitlab_client_mock, metadata):
    """Test that large job logs are truncated from the beginning, keeping the end."""
    # Create a large log with identifiable start and end
    large_log = "START_OF_LOG\n" + ("x" * 250 * 1024) + "\nEND_OF_LOG"

    mock_response = GitLabHttpResponse(
        status_code=200,
        body=large_log,
    )
    gitlab_client_mock.aget = AsyncMock(return_value=mock_response)

    tool = GetLogsFromJob(metadata=metadata)

    response = await tool.arun({"project_id": "1", "job_id": "1"})

    # The response should be truncated
    assert "<truncation_notice>" in response
    assert "END_OF_LOG" in response
    assert "START_OF_LOG" not in response


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "byte_limit,byte_offset,expected_query",
    [
        # Only byte_limit
        (1024, None, "?byte_limit=1024"),
        # Only byte_offset
        (None, 512, "?byte_offset=512"),
        # Both byte_limit and byte_offset
        (1024, 512, "?byte_limit=1024&byte_offset=512"),
    ],
)
@patch("duo_workflow_service.tools.job.is_client_capable", return_value=True)
async def test_get_job_logs_with_byte_params(
    _mock_is_client_capable,
    byte_limit,
    byte_offset,
    expected_query,
    gitlab_client_mock,
    metadata,
):
    mock_response = GitLabHttpResponse(
        status_code=200,
        body="partial trace",
    )
    gitlab_client_mock.aget = AsyncMock(return_value=mock_response)

    tool = GetLogsFromJob(metadata=metadata)

    kwargs = {"project_id": "1", "job_id": 1}
    if byte_limit is not None:
        kwargs["byte_limit"] = byte_limit
    if byte_offset is not None:
        kwargs["byte_offset"] = byte_offset

    response = await tool._arun(**kwargs)

    expected_response = json.dumps({"job_id": 1, "trace": "partial trace"})
    assert response == expected_response

    expected_path = f"/api/v4/projects/1/jobs/1/trace{expected_query}"
    gitlab_client_mock.aget.assert_called_once_with(
        path=expected_path, parse_json=False
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "byte_limit,byte_offset",
    [
        (1024, None),
        (None, 512),
        (1024, 512),
    ],
)
@patch("duo_workflow_service.tools.job.log")
@patch("duo_workflow_service.tools.job.is_client_capable", return_value=False)
async def test_get_job_logs_with_byte_params_not_capable(
    _mock_is_client_capable,
    mock_log,
    byte_limit,
    byte_offset,
    gitlab_client_mock,
    metadata,
):
    mock_response = GitLabHttpResponse(status_code=200, body="full trace")
    gitlab_client_mock.aget = AsyncMock(return_value=mock_response)

    tool = GetLogsFromJob(metadata=metadata)

    kwargs = {"project_id": "1", "job_id": 1}
    if byte_limit is not None:
        kwargs["byte_limit"] = byte_limit
    if byte_offset is not None:
        kwargs["byte_offset"] = byte_offset

    response = await tool._arun(**kwargs)

    assert response == json.dumps({"job_id": 1, "trace": "full trace"})
    gitlab_client_mock.aget.assert_called_once_with(
        path="/api/v4/projects/1/jobs/1/trace", parse_json=False
    )
    mock_log.warning.assert_called_once_with(
        "Ignoring byte_limit/byte_offset because they are not supported by this client version."
    )


@pytest.mark.asyncio
@patch("duo_workflow_service.tools.job.is_client_capable")
async def test_get_job_logs_without_byte_params_skips_capability_check(
    mock_is_client_capable,
    gitlab_client_mock,
    metadata,
):
    mock_response = GitLabHttpResponse(
        status_code=200,
        body="full trace",
    )
    gitlab_client_mock.aget = AsyncMock(return_value=mock_response)

    tool = GetLogsFromJob(metadata=metadata)

    await tool._arun(project_id="1", job_id=1)

    mock_is_client_capable.assert_not_called()
    gitlab_client_mock.aget.assert_called_once_with(
        path="/api/v4/projects/1/jobs/1/trace", parse_json=False
    )


@pytest.mark.parametrize(
    "url,project_id,job_id",
    [
        (None, "namespace/project", 123),
        (None, "namespace%2Fproject", 123),
        ("https://gitlab.com/namespace/project/-/jobs/123", "namespace/project", None),
    ],
)
def test_validate_job_url_normalizes_project_id(metadata, url, project_id, job_id):
    tool = GetLogsFromJob(metadata=metadata)

    result = tool._validate_job_url(url, project_id, job_id)

    assert result == ("namespace%2Fproject", 123, [])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "project_id,expected_path",
    [
        ("13#", "/api/v4/projects/13%23/jobs/5/trace"),
        (13, "/api/v4/projects/13/jobs/5/trace"),
    ],
)
async def test_get_job_logs_encodes_project_id_without_slash(
    gitlab_client_mock, metadata, project_id, expected_path
):
    gitlab_client_mock.aget = AsyncMock(
        return_value=GitLabHttpResponse(status_code=200, body="trace")
    )

    tool = GetLogsFromJob(metadata=metadata)

    await tool._arun(project_id=project_id, job_id=5)

    gitlab_client_mock.aget.assert_called_once_with(
        path=expected_path, parse_json=False
    )


def test_validate_job_url_rejects_foreign_project_id_url(gitlab_client_mock):
    tool = GetLogsFromJob(
        metadata={
            "gitlab_client": gitlab_client_mock,
            "gitlab_host": "gitlab.example.com",
        }
    )

    result = tool._validate_job_url(None, "https://gitlab.com/namespace/project", 5)

    assert result == (
        None,
        5,
        [
            "Failed to parse 'project_id': URL netloc 'gitlab.com' does not match "
            "gitlab_host 'gitlab.example.com'"
        ],
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "url,relative_url_root,expected_path",
    [
        (
            "https://gitlab.example.com/git/acme-corp/failed-pipeline/-/jobs/2",
            "/git",
            "/api/v4/projects/acme-corp%2Ffailed-pipeline/jobs/2/trace",
        ),
        (
            "https://gitlab.example.com/git-tools/foo/-/jobs/2",
            "/git",
            "/api/v4/projects/git-tools%2Ffoo/jobs/2/trace",
        ),
        (
            "https://gitlab.example.com/git/acme-corp/failed-pipeline/-/jobs/2",
            "",
            "/api/v4/projects/git%2Facme-corp%2Ffailed-pipeline/jobs/2/trace",
        ),
    ],
)
async def test_get_job_logs_with_relative_url_root(
    url, relative_url_root, expected_path, gitlab_client_mock
):
    gitlab_client_mock.aget = AsyncMock(
        return_value=GitLabHttpResponse(status_code=200, body="Job 2 trace log")
    )
    tool = GetLogsFromJob(
        metadata={
            "gitlab_client": gitlab_client_mock,
            "gitlab_host": "gitlab.example.com",
            "gitlab_relative_url_root": relative_url_root,
        }
    )

    await tool._arun(url=url)

    gitlab_client_mock.aget.assert_called_once_with(
        path=expected_path, parse_json=False
    )
