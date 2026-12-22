# pylint: disable=line-too-long,too-many-lines
import json
from unittest.mock import AsyncMock, Mock, patch

import httpx
import pytest
from langchain_core.tools import ToolException
from packaging.version import InvalidVersion
from pydantic import ValidationError
from structlog.testing import capture_logs

from duo_workflow_service.errors.typing import TierAccessDeniedException
from duo_workflow_service.gitlab.http_client import GitLabHttpResponse
from duo_workflow_service.tools.security import (
    _GET_GROUP_FOUNDATIONAL_FLOWS_QUERY,
    _GET_GROUP_TRIAGE_COVERAGE_QUERY,
    _GET_PROJECT_FOUNDATIONAL_FLOWS_QUERY,
    _GET_PROJECT_TRIAGE_COVERAGE_QUERY,
    AttachSecurityScanProfile,
    AttachSecurityScanProfileInput,
    ConfirmVulnerability,
    ConfirmVulnerabilityInput,
    CreateVulnerabilityIssue,
    CreateVulnerabilityIssueInput,
    DismissVulnerability,
    DismissVulnerabilityInput,
    GetSecurityScanCoverage,
    LinkVulnerabilityToIssue,
    LinkVulnerabilityToIssueInput,
    LinkVulnerabilityToMergeRequest,
    LinkVulnerabilityToMergeRequestInput,
    ListSecurityScanProfiles,
    ListSecurityScanProfilesInput,
    ListVulnerabilities,
    ListVulnerabilitiesInput,
    RevertToDetectedVulnerability,
    RevertToDetectedVulnerabilityInput,
    SecurityScanFullPathInput,
    VulnerabilityDismissalReason,
    VulnerabilityReportType,
    VulnerabilitySeverity,
    VulnerabilityState,
)
from duo_workflow_service.tools.security_inputs import (
    MAX_GITLAB_GLOBAL_ID_LENGTH,
    MAX_PROJECT_FULL_PATH_LENGTH,
    MAX_VULNERABILITY_COMMENT_LENGTH,
    MAX_VULNERABILITY_IDS,
)
from duo_workflow_service.tools.tier_access_checker import (
    LICENSED_FEATURE_SECURITY_DASHBOARD,
)


@pytest.fixture(name="vulnerability_data")
def vulnerability_data_fixture():
    """Fixture for common vulnerability data."""
    return [
        {
            "id": "gid://gitlab/Vulnerability/1",
            "title": "SQL Injection",
            "reportType": "SAST",
            "severity": "CRITICAL",
            "state": "DETECTED",
            "location": {
                "file": "app/controllers/users_controller.rb",
                "startLine": 42,
            },
        },
        {
            "id": "gid://gitlab/Vulnerability/2",
            "title": "Outdated Dependency",
            "reportType": "DEPENDENCY_SCANNING",
            "severity": "HIGH",
            "state": "CONFIRMED",
            "location": {
                "file": "Gemfile.lock",
                "dependency": {
                    "package": {"name": "rails"},
                    "version": "5.2.0",
                },
            },
        },
        {
            "id": "gid://gitlab/Vulnerability/3",
            "title": "Container Vulnerability",
            "reportType": "CONTAINER_SCANNING",
            "severity": "MEDIUM",
            "state": "RESOLVED",
            "location": {
                "image": "alpine:3.14",
                "operatingSystem": "alpine",
                "dependency": {
                    "package": {"name": "openssl"},
                    "version": "1.1.1k",
                },
            },
        },
        {
            "id": "gid://gitlab/Vulnerability/4",
            "title": "Hardcoded Secret",
            "reportType": "SECRET_DETECTION",
            "severity": "HIGH",
            "state": "DISMISSED",
            "location": {
                "file": "config/database.yml",
                "startLine": 15,
            },
        },
    ]


@pytest.fixture(name="empty_vulnerabilities_response")
def empty_vulnerabilities_response_fixture():
    """Fixture for a GraphQL response carrying no vulnerabilities."""
    return {
        "data": {
            "project": {
                "vulnerabilities": {
                    "pageInfo": {"hasNextPage": False, "endCursor": None},
                    "nodes": [],
                }
            }
        }
    }


@pytest.fixture(name="gitlab_client_mock")
def gitlab_client_mock_fixture():
    return Mock()


@pytest.fixture(name="metadata")
def metadata_fixture(gitlab_client_mock):
    return {
        "gitlab_client": gitlab_client_mock,
        "gitlab_host": "gitlab.com",
    }


class TestListVulnerabilitiesInput:
    def test_valid_input(self):
        """Test valid input creation."""
        input_data = ListVulnerabilitiesInput(
            project_full_path="namespace/project",
            severity=[VulnerabilitySeverity.HIGH, VulnerabilitySeverity.CRITICAL],
            report_type=[VulnerabilityReportType.SAST],
            per_page=50,
        )
        assert input_data.project_full_path == "namespace/project"
        assert len(input_data.severity) == 2

    def test_project_path_validation(self):
        """Test project path validation."""
        valid_paths = [
            "namespace/project",
            "group/subgroup/project",
            "my-group_123/project.name",
            "g/" + "p" * (MAX_PROJECT_FULL_PATH_LENGTH - 2),
        ]
        for path in valid_paths:
            input_data = ListVulnerabilitiesInput(project_full_path=path)
            assert input_data.project_full_path == path

        invalid_paths = [
            "../../../etc/passwd",
            "/absolute/path",
            "path/to/project/",
            "ab",
            "g/" + "p" * (MAX_PROJECT_FULL_PATH_LENGTH - 1),
        ]
        for path in invalid_paths:
            with pytest.raises(ValidationError):
                ListVulnerabilitiesInput(project_full_path=path)

    def test_default_values(self):
        """Test that default values are properly set."""
        input_data = ListVulnerabilitiesInput(project_full_path="namespace/project")

        assert input_data.severity is None
        assert input_data.report_type is None
        assert input_data.state is None
        assert input_data.per_page == 100
        assert input_data.page == 1
        assert input_data.fetch_all_pages is True

    def test_pagination_validation(self):
        """Test pagination parameter validation."""
        input_data = ListVulnerabilitiesInput(
            project_full_path="namespace/project",
            per_page=50,
            page=2,
        )
        assert input_data.per_page == 50
        assert input_data.page == 2

        with pytest.raises(ValidationError):
            ListVulnerabilitiesInput(
                project_full_path="namespace/project",
                per_page=101,
            )

        with pytest.raises(ValidationError):
            ListVulnerabilitiesInput(
                project_full_path="namespace/project",
                per_page=0,
            )

        with pytest.raises(ValidationError):
            ListVulnerabilitiesInput(
                project_full_path="namespace/project",
                page=0,
            )


@pytest.mark.asyncio
class TestListVulnerabilities:
    async def test_basic_listing(
        self, gitlab_client_mock, metadata, vulnerability_data
    ):
        """Test basic vulnerability listing without filters."""
        gitlab_client_mock.apost = AsyncMock(
            return_value={
                "data": {
                    "project": {
                        "vulnerabilities": {
                            "pageInfo": {"hasNextPage": False, "endCursor": None},
                            "nodes": vulnerability_data,
                        }
                    }
                }
            }
        )

        tool = ListVulnerabilities(metadata=metadata)
        response = await tool.arun({"project_full_path": "namespace/project"})
        result = json.loads(response)

        assert "vulnerabilities" in result
        assert "summary" in result
        assert len(result["vulnerabilities"]) == 4
        assert result["summary"]["total"] == 4
        assert result["summary"]["by_severity"]["CRITICAL"] == 1
        assert result["summary"]["by_severity"]["HIGH"] == 2
        assert result["summary"]["by_severity"]["MEDIUM"] == 1
        assert result["summary"]["by_state"]["DETECTED"] == 1
        assert result["summary"]["by_state"]["CONFIRMED"] == 1
        assert result["summary"]["by_state"]["RESOLVED"] == 1
        assert result["summary"]["by_state"]["DISMISSED"] == 1

    async def test_severity_filtering(
        self, gitlab_client_mock, metadata, vulnerability_data
    ):
        """Test filtering by multiple severity levels."""
        gitlab_client_mock.apost = AsyncMock(
            return_value={
                "data": {
                    "project": {
                        "vulnerabilities": {
                            "pageInfo": {"hasNextPage": False, "endCursor": None},
                            "nodes": vulnerability_data,
                        }
                    }
                }
            }
        )

        tool = ListVulnerabilities(metadata=metadata)
        await tool.arun(
            {
                "project_full_path": "namespace/project",
                "severity": [
                    VulnerabilitySeverity.CRITICAL,
                    VulnerabilitySeverity.HIGH,
                ],
            }
        )

        call_args = gitlab_client_mock.apost.call_args
        body = json.loads(call_args.kwargs["body"])
        assert body["variables"]["severity"] == ["CRITICAL", "HIGH"]

    async def test_report_type_filtering(
        self, gitlab_client_mock, metadata, vulnerability_data
    ):
        """Test filtering by multiple report types."""
        gitlab_client_mock.apost = AsyncMock(
            return_value={
                "data": {
                    "project": {
                        "vulnerabilities": {
                            "pageInfo": {"hasNextPage": False, "endCursor": None},
                            "nodes": vulnerability_data,
                        }
                    }
                }
            }
        )

        tool = ListVulnerabilities(metadata=metadata)
        await tool.arun(
            {
                "project_full_path": "namespace/project",
                "report_type": [
                    VulnerabilityReportType.SAST,
                    VulnerabilityReportType.DAST,
                ],
            }
        )

        call_args = gitlab_client_mock.apost.call_args
        body = json.loads(call_args.kwargs["body"])
        assert body["variables"]["reportType"] == ["SAST", "DAST"]

    async def test_state_filtering(
        self, gitlab_client_mock, metadata, vulnerability_data
    ):
        """Test filtering by multiple states."""
        gitlab_client_mock.apost = AsyncMock(
            return_value={
                "data": {
                    "project": {
                        "vulnerabilities": {
                            "pageInfo": {"hasNextPage": False, "endCursor": None},
                            "nodes": vulnerability_data,
                        }
                    }
                }
            }
        )

        tool = ListVulnerabilities(metadata=metadata)
        await tool.arun(
            {
                "project_full_path": "namespace/project",
                "state": [
                    VulnerabilityState.DETECTED,
                    VulnerabilityState.CONFIRMED,
                ],
            }
        )

        call_args = gitlab_client_mock.apost.call_args
        body = json.loads(call_args.kwargs["body"])
        assert body["variables"]["state"] == ["DETECTED", "CONFIRMED"]

    async def test_no_state_filter_by_default(
        self, gitlab_client_mock, metadata, vulnerability_data
    ):
        """Test that no state filter is sent when state is not specified."""
        gitlab_client_mock.apost = AsyncMock(
            return_value={
                "data": {
                    "project": {
                        "vulnerabilities": {
                            "pageInfo": {"hasNextPage": False, "endCursor": None},
                            "nodes": vulnerability_data,
                        }
                    }
                }
            }
        )

        tool = ListVulnerabilities(metadata=metadata)
        await tool.arun({"project_full_path": "namespace/project"})

        call_args = gitlab_client_mock.apost.call_args
        body = json.loads(call_args.kwargs["body"])
        assert "state" not in body["variables"]

    async def test_fp_detection_status_in_response(self, gitlab_client_mock, metadata):
        """Test that latestFlag is included in vulnerability response."""
        vulnerability_with_fp_flag = {
            "id": "gid://gitlab/Vulnerability/1",
            "title": "SQL Injection",
            "reportType": "SAST",
            "severity": "CRITICAL",
            "state": "DETECTED",
            "location": {
                "file": "app/controllers/users_controller.rb",
                "startLine": 42,
            },
            "latestFlag": {
                "id": "gid://gitlab/VulnerabilityFlag/1",
                "status": "DETECTED_AS_FP",
                "confidenceScore": 0.95,
                "origin": "AI_DETECTION",
                "description": "Likely false positive based on context analysis",
                "createdAt": "2023-10-01T12:00:00Z",
                "updatedAt": "2023-10-01T12:00:00Z",
            },
        }

        gitlab_client_mock.apost = AsyncMock(
            return_value={
                "data": {
                    "project": {
                        "vulnerabilities": {
                            "pageInfo": {"hasNextPage": False, "endCursor": None},
                            "nodes": [vulnerability_with_fp_flag],
                        }
                    }
                }
            }
        )

        tool = ListVulnerabilities(metadata=metadata)
        response = await tool.arun({"project_full_path": "namespace/project"})
        result = json.loads(response)

        assert len(result["vulnerabilities"]) == 1
        vuln = result["vulnerabilities"][0]
        assert "latestFlag" in vuln
        assert vuln["latestFlag"]["status"] == "DETECTED_AS_FP"
        assert vuln["latestFlag"]["confidenceScore"] == 0.95
        assert vuln["latestFlag"]["origin"] == "AI_DETECTION"

    async def test_pagination(self, gitlab_client_mock, metadata, vulnerability_data):
        """Test pagination with multiple pages."""
        first_page_response = {
            "data": {
                "project": {
                    "vulnerabilities": {
                        "pageInfo": {"hasNextPage": True, "endCursor": "cursor1"},
                        "nodes": vulnerability_data[:2],
                    }
                }
            }
        }

        second_page_response = {
            "data": {
                "project": {
                    "vulnerabilities": {
                        "pageInfo": {"hasNextPage": False, "endCursor": None},
                        "nodes": vulnerability_data[2:],
                    }
                }
            }
        }

        gitlab_client_mock.apost = AsyncMock(
            side_effect=[first_page_response, second_page_response]
        )

        tool = ListVulnerabilities(metadata=metadata)
        response = await tool.arun(
            {
                "project_full_path": "namespace/project",
                "per_page": 2,
                "fetch_all_pages": True,
            }
        )
        result = json.loads(response)

        assert len(result["vulnerabilities"]) == 4
        assert gitlab_client_mock.apost.call_count == 2

        second_call_args = gitlab_client_mock.apost.call_args_list[1]
        body = json.loads(second_call_args.kwargs["body"])
        assert body["variables"]["after"] == "cursor1"

    async def test_pagination_without_cursor(
        self, gitlab_client_mock, metadata, vulnerability_data
    ):
        """Test pagination when endCursor is missing despite hasNextPage being True."""
        response_with_missing_cursor = {
            "data": {
                "project": {
                    "vulnerabilities": {
                        "pageInfo": {"hasNextPage": True, "endCursor": None},
                        "nodes": vulnerability_data[:2],
                    }
                }
            }
        }

        gitlab_client_mock.apost = AsyncMock(return_value=response_with_missing_cursor)

        tool = ListVulnerabilities(metadata=metadata)
        response = await tool.arun(
            {
                "project_full_path": "namespace/project",
                "fetch_all_pages": True,
            }
        )
        result = json.loads(response)

        assert len(result["vulnerabilities"]) == 2
        assert gitlab_client_mock.apost.call_count == 1

    async def test_missing_page_info(
        self, gitlab_client_mock, metadata, vulnerability_data
    ):
        """Test handling when pageInfo is missing from response."""
        response_without_pageinfo = {
            "data": {
                "project": {
                    "vulnerabilities": {
                        "nodes": vulnerability_data[:2],
                    }
                }
            }
        }

        gitlab_client_mock.apost = AsyncMock(return_value=response_without_pageinfo)

        tool = ListVulnerabilities(metadata=metadata)
        response = await tool.arun(
            {
                "project_full_path": "namespace/project",
                "fetch_all_pages": True,
            }
        )
        result = json.loads(response)

        assert len(result["vulnerabilities"]) == 2
        assert gitlab_client_mock.apost.call_count == 1

    async def test_project_not_found(self, gitlab_client_mock, metadata):
        """Test handling when project is not found."""
        gitlab_client_mock.apost = AsyncMock(return_value={"data": {"project": None}})

        tool = ListVulnerabilities(metadata=metadata)
        with pytest.raises(ToolException) as exc_info:
            await tool.arun({"project_full_path": "nonexistent/project"})

        assert "Project not found or access denied: nonexistent/project" in str(
            exc_info.value
        )

    async def test_api_error(self, gitlab_client_mock, metadata):
        """Test handling of API errors."""
        gitlab_client_mock.apost = AsyncMock(side_effect=Exception("Network error"))

        tool = ListVulnerabilities(metadata=metadata)
        with pytest.raises(Exception, match="Network error"):
            await tool.arun({"project_full_path": "namespace/project"})

    async def test_invalid_response_structure(self, gitlab_client_mock, metadata):
        """Test handling of invalid API response structure."""
        gitlab_client_mock.apost = AsyncMock(return_value={"invalid": "response"})

        tool = ListVulnerabilities(metadata=metadata)
        with pytest.raises(ToolException, match="Invalid GraphQL response"):
            await tool.arun({"project_full_path": "namespace/project"})

    async def test_null_nodes_in_response(self, gitlab_client_mock, metadata):
        """Test handling when nodes is null in response."""
        response_with_null_nodes = {
            "data": {
                "project": {
                    "vulnerabilities": {
                        "pageInfo": {"hasNextPage": False, "endCursor": None},
                        "nodes": None,
                    }
                }
            }
        }

        gitlab_client_mock.apost = AsyncMock(return_value=response_with_null_nodes)

        tool = ListVulnerabilities(metadata=metadata)
        response = await tool.arun({"project_full_path": "namespace/project"})
        result = json.loads(response)

        assert len(result["vulnerabilities"]) == 0
        assert result["summary"]["total"] == 0

    async def test_empty_results(self, gitlab_client_mock, metadata):
        """Test handling of empty vulnerability list."""
        gitlab_client_mock.apost = AsyncMock(
            return_value={
                "data": {
                    "project": {
                        "vulnerabilities": {
                            "pageInfo": {"hasNextPage": False, "endCursor": None},
                            "nodes": [],
                        }
                    }
                }
            }
        )

        tool = ListVulnerabilities(metadata=metadata)
        response = await tool.arun({"project_full_path": "namespace/project"})
        result = json.loads(response)

        assert len(result["vulnerabilities"]) == 0
        assert result["summary"]["total"] == 0
        assert result["summary"]["by_severity"] == {}
        assert result["summary"]["by_state"] == {}
        assert result["summary"]["by_report_type"] == {}

    async def test_empty_cursor_string(
        self, gitlab_client_mock, metadata, vulnerability_data
    ):
        """Test pagination when cursor is an empty string."""
        first_response = {
            "data": {
                "project": {
                    "vulnerabilities": {
                        "pageInfo": {"hasNextPage": True, "endCursor": ""},
                        "nodes": vulnerability_data[:2],
                    }
                }
            }
        }

        gitlab_client_mock.apost = AsyncMock(return_value=first_response)

        tool = ListVulnerabilities(metadata=metadata)
        response = await tool.arun(
            {
                "project_full_path": "namespace/project",
                "fetch_all_pages": True,
            }
        )
        result = json.loads(response)

        assert len(result["vulnerabilities"]) == 2
        assert gitlab_client_mock.apost.call_count == 1

    @patch(
        "duo_workflow_service.tools.security.supports_project_vulnerabilities_rest_scope",
        return_value=True,
    )
    async def test_empty_results_when_report_access_denied(
        self,
        _mock_supports_scope,
        gitlab_client_mock,
        metadata,
        empty_vulnerabilities_response,
    ):
        """Test an empty list caused by missing dashboard access raises."""
        gitlab_client_mock.apost = AsyncMock(
            return_value=empty_vulnerabilities_response
        )
        gitlab_client_mock.aget = AsyncMock(
            return_value=GitLabHttpResponse(status_code=403, body="403 Forbidden")
        )

        tool = ListVulnerabilities(metadata=metadata)
        with pytest.raises(ToolException) as exc_info:
            await tool.arun({"project_full_path": "namespace/project"})

        assert "Vulnerability report access denied: namespace/project" in str(
            exc_info.value
        )
        gitlab_client_mock.aget.assert_awaited_once_with(
            path="/api/v4/projects/namespace%2Fproject/vulnerabilities",
            params={"per_page": 1},
            parse_json=False,
        )

    @staticmethod
    def _tier_response(available, required_plan):
        return {
            "data": {
                "project": {
                    "licensedFeatureAvailability": {
                        "available": available,
                        "requiredPlan": required_plan,
                    }
                }
            }
        }

    @patch(
        "duo_workflow_service.tools.tier_access_checker.supports_licensed_feature_availability",
        return_value=True,
    )
    @patch(
        "duo_workflow_service.tools.security.supports_project_vulnerabilities_rest_scope",
        return_value=True,
    )
    async def test_report_access_denied_on_licensed_instance(
        self,
        _mock_supports_scope,
        _mock_supports_licensed_feature,
        gitlab_client_mock,
        metadata,
        empty_vulnerabilities_response,
    ):
        """Test a 403 on a licensed instance raises the permission error."""
        gitlab_client_mock.apost = AsyncMock(
            side_effect=[
                empty_vulnerabilities_response,
                self._tier_response(True, None),
            ]
        )
        gitlab_client_mock.aget = AsyncMock(
            return_value=GitLabHttpResponse(status_code=403, body="403 Forbidden")
        )

        tool = ListVulnerabilities(metadata=metadata)
        with pytest.raises(ToolException) as exc_info:
            await tool.arun({"project_full_path": "namespace/project"})

        assert type(exc_info.value) is ToolException
        assert "Vulnerability report access denied: namespace/project" in str(
            exc_info.value
        )
        assert gitlab_client_mock.apost.await_count == 2

    @patch(
        "duo_workflow_service.tools.tier_access_checker.supports_licensed_feature_availability",
        return_value=True,
    )
    @patch(
        "duo_workflow_service.tools.security.supports_project_vulnerabilities_rest_scope",
        return_value=True,
    )
    async def test_report_access_denied_on_unlicensed_instance_raises_tier_error(
        self,
        _mock_supports_scope,
        _mock_supports_licensed_feature,
        gitlab_client_mock,
        metadata,
        empty_vulnerabilities_response,
    ):
        """Test a 403 on an unlicensed instance surfaces the tier error."""
        gitlab_client_mock.apost = AsyncMock(
            side_effect=[
                empty_vulnerabilities_response,
                self._tier_response(False, "ULTIMATE"),
            ]
        )
        gitlab_client_mock.aget = AsyncMock(
            return_value=GitLabHttpResponse(status_code=403, body="403 Forbidden")
        )

        tool = ListVulnerabilities(metadata=metadata)
        with pytest.raises(TierAccessDeniedException) as exc_info:
            await tool.arun({"project_full_path": "namespace/project"})

        assert "This feature requires a Ultimate GitLab subscription." in str(
            exc_info.value
        )
        assert exc_info.value.required_plan == "ULTIMATE"
        assert exc_info.value.feature == LICENSED_FEATURE_SECURITY_DASHBOARD
        assert gitlab_client_mock.apost.await_count == 2

    @patch(
        "duo_workflow_service.tools.security.supports_project_vulnerabilities_rest_scope",
        return_value=True,
    )
    async def test_redacted_page_stops_pagination(
        self,
        _mock_supports_scope,
        gitlab_client_mock,
        metadata,
    ):
        """Test an empty page with hasNextPage does not fetch further pages."""
        gitlab_client_mock.apost = AsyncMock(
            return_value={
                "data": {
                    "project": {
                        "vulnerabilities": {
                            "pageInfo": {"hasNextPage": True, "endCursor": "cursor1"},
                            "nodes": [],
                        }
                    }
                }
            }
        )
        gitlab_client_mock.aget = AsyncMock(
            return_value=GitLabHttpResponse(status_code=200, body="[]")
        )

        tool = ListVulnerabilities(metadata=metadata)
        response = await tool.arun(
            {"project_full_path": "namespace/project", "fetch_all_pages": True}
        )

        assert json.loads(response)["summary"]["total"] == 0
        assert gitlab_client_mock.apost.await_count == 1
        gitlab_client_mock.aget.assert_awaited_once()

    @pytest.mark.parametrize("status_code", [401, 500, 503])
    @patch(
        "duo_workflow_service.tools.security.supports_project_vulnerabilities_rest_scope",
        return_value=True,
    )
    async def test_unexpected_access_check_status_logs_warning(
        self,
        _mock_supports_scope,
        gitlab_client_mock,
        metadata,
        empty_vulnerabilities_response,
        status_code,
    ):
        """Test a non-2xx, non-403 probe status fails open with a warning."""
        gitlab_client_mock.apost = AsyncMock(
            return_value=empty_vulnerabilities_response
        )
        gitlab_client_mock.aget = AsyncMock(
            return_value=GitLabHttpResponse(status_code=status_code, body="error")
        )

        tool = ListVulnerabilities(metadata=metadata)
        with patch("duo_workflow_service.tools.security.log") as mock_log:
            response = await tool.arun({"project_full_path": "namespace/project"})

        assert json.loads(response)["summary"]["total"] == 0
        mock_log.warning.assert_called_once_with(
            "Vulnerability report access check returned unexpected status",
            tool="list_vulnerabilities",
            status_code=status_code,
        )

    @patch(
        "duo_workflow_service.tools.security.supports_project_vulnerabilities_rest_scope",
        return_value=True,
    )
    async def test_report_access_denied_logs_warning_with_reason(
        self,
        _mock_supports_scope,
        gitlab_client_mock,
        metadata,
        empty_vulnerabilities_response,
    ):
        """Test the denial is logged as a warning carrying a queryable reason."""
        gitlab_client_mock.apost = AsyncMock(
            return_value=empty_vulnerabilities_response
        )
        gitlab_client_mock.aget = AsyncMock(
            return_value=GitLabHttpResponse(status_code=403, body="403 Forbidden")
        )

        tool = ListVulnerabilities(metadata=metadata)
        with patch("duo_workflow_service.tools.security.log") as mock_log:
            with pytest.raises(ToolException):
                await tool.arun({"project_full_path": "namespace/project"})

        mock_log.warning.assert_called_once_with(
            "Vulnerability report access denied",
            tool="list_vulnerabilities",
            project_full_path="namespace/project",
            reason="report_access_denied",
        )

    @patch(
        "duo_workflow_service.tools.security.supports_project_vulnerabilities_rest_scope",
        return_value=True,
    )
    async def test_empty_results_when_report_access_granted(
        self,
        _mock_supports_scope,
        gitlab_client_mock,
        metadata,
        empty_vulnerabilities_response,
    ):
        """Test a genuinely clean project still returns an empty result."""
        gitlab_client_mock.apost = AsyncMock(
            return_value=empty_vulnerabilities_response
        )
        gitlab_client_mock.aget = AsyncMock(
            return_value=GitLabHttpResponse(status_code=200, body="[]")
        )

        tool = ListVulnerabilities(metadata=metadata)
        response = await tool.arun({"project_full_path": "namespace/project"})
        result = json.loads(response)

        assert result["vulnerabilities"] == []
        assert result["summary"]["total"] == 0

    @pytest.mark.parametrize(
        "aget_mock",
        [
            AsyncMock(side_effect=Exception("Network error")),
            AsyncMock(return_value={"unexpected": "dict"}),
        ],
        ids=["raises", "non_http_response"],
    )
    @patch(
        "duo_workflow_service.tools.security.supports_project_vulnerabilities_rest_scope",
        return_value=True,
    )
    async def test_empty_results_when_report_access_check_fails(
        self,
        _mock_supports_scope,
        aget_mock,
        gitlab_client_mock,
        metadata,
        empty_vulnerabilities_response,
    ):
        """Test a failing or unexpected access check leaves the empty result untouched."""
        gitlab_client_mock.apost = AsyncMock(
            return_value=empty_vulnerabilities_response
        )
        gitlab_client_mock.aget = aget_mock

        tool = ListVulnerabilities(metadata=metadata)
        response = await tool.arun({"project_full_path": "namespace/project"})
        result = json.loads(response)

        assert result["summary"]["total"] == 0

    @patch(
        "duo_workflow_service.tools.security.supports_project_vulnerabilities_rest_scope",
        return_value=True,
    )
    async def test_report_access_not_checked_when_results_returned(
        self,
        _mock_supports_scope,
        gitlab_client_mock,
        metadata,
        vulnerability_data,
    ):
        """Test a non-empty listing skips the access check."""
        gitlab_client_mock.apost = AsyncMock(
            return_value={
                "data": {
                    "project": {
                        "vulnerabilities": {
                            "pageInfo": {"hasNextPage": False, "endCursor": None},
                            "nodes": vulnerability_data,
                        }
                    }
                }
            }
        )
        gitlab_client_mock.aget = AsyncMock()

        tool = ListVulnerabilities(metadata=metadata)
        response = await tool.arun({"project_full_path": "namespace/project"})

        assert len(json.loads(response)["vulnerabilities"]) == 4
        gitlab_client_mock.aget.assert_not_awaited()

    @patch("duo_workflow_service.tools.version_compatibility.gitlab_version")
    async def test_report_access_not_checked_on_unsupported_gitlab(
        self,
        mock_gitlab_version,
        gitlab_client_mock,
        metadata,
        empty_vulnerabilities_response,
    ):
        """Test instances too old for the ai_workflows scope are not probed."""
        mock_gitlab_version.get.return_value = "18.11.0"
        gitlab_client_mock.apost = AsyncMock(
            return_value=empty_vulnerabilities_response
        )
        gitlab_client_mock.aget = AsyncMock()

        tool = ListVulnerabilities(metadata=metadata)
        response = await tool.arun({"project_full_path": "namespace/project"})

        assert json.loads(response)["summary"]["total"] == 0
        gitlab_client_mock.aget.assert_not_awaited()


ADVANCED_VULN_MANAGEMENT_ERROR = (
    "Require advanced vulnerability management to be enabled!"
)
ACROSS_CONTEXTS_FLAG_ERROR = (
    "The vulnerabilities_across_contexts feature flag is not enabled."
)


def _vulnerabilities_page(nodes, has_next_page=False, end_cursor=None):
    return {
        "data": {
            "project": {
                "vulnerabilities": {
                    "pageInfo": {
                        "hasNextPage": has_next_page,
                        "endCursor": end_cursor,
                    },
                    "nodes": nodes,
                }
            }
        }
    }


def _graphql_error(message):
    return {
        "errors": [{"message": message}],
        "data": {"project": {"vulnerabilities": None}},
    }


def _request_bodies(gitlab_client_mock):
    return [
        json.loads(call.kwargs["body"])
        for call in gitlab_client_mock.apost.call_args_list
    ]


@pytest.mark.asyncio
@patch("duo_workflow_service.tools.version_compatibility.gitlab_version")
class TestListVulnerabilitiesTrackedRefs:
    @pytest.mark.parametrize(
        "reported,supported",
        [
            (None, False),
            ("18.9.0", False),
            ("19.4.0", False),
            ("19.5.0", True),
            ("19.5.0-pre", True),
        ],
    )
    async def test_scope_and_tracked_ref_by_gitlab_version(
        self,
        mock_gitlab_version,
        gitlab_client_mock,
        metadata,
        vulnerability_data,
        reported,
        supported,
    ):
        """Test the scope is sent, and trackedRef selected, only from 19.5."""
        mock_gitlab_version.get.return_value = reported
        gitlab_client_mock.apost = AsyncMock(
            return_value=_vulnerabilities_page(vulnerability_data)
        )

        tool = ListVulnerabilities(metadata=metadata)
        result = json.loads(await tool.arun({"project_full_path": "namespace/project"}))

        (body,) = _request_bodies(gitlab_client_mock)
        assert body["variables"].get("trackedRefsScope") == (
            "ALL_REFS" if supported else None
        )
        assert ("trackedRefsScope: $trackedRefsScope" in body["query"]) is supported
        assert (
            "$trackedRefsScope: SecurityTrackedRefScope" in body["query"]
        ) is supported
        assert ("trackedRef {" in body["query"]) is supported
        assert result["summary"]["tracked_refs_scope"] == (
            "ALL_REFS" if supported else "DEFAULT"
        )

    @pytest.mark.parametrize(
        "error_message",
        [ADVANCED_VULN_MANAGEMENT_ERROR, ACROSS_CONTEXTS_FLAG_ERROR],
        ids=["advanced_vuln_management", "feature_flag"],
    )
    async def test_retries_without_scope_when_first_request_fails(
        self,
        mock_gitlab_version,
        gitlab_client_mock,
        metadata,
        vulnerability_data,
        error_message,
    ):
        """Test a rejected scope is dropped for the retry and every later page."""
        mock_gitlab_version.get.return_value = "19.5.0"
        gitlab_client_mock.apost = AsyncMock(
            side_effect=[
                _graphql_error(error_message),
                _vulnerabilities_page(
                    vulnerability_data[:2], has_next_page=True, end_cursor="cursor1"
                ),
                _vulnerabilities_page(vulnerability_data[2:]),
            ]
        )

        tool = ListVulnerabilities(metadata=metadata)
        with patch("duo_workflow_service.tools.security.log") as mock_log:
            response = await tool.arun({"project_full_path": "namespace/project"})

        summary = json.loads(response)["summary"]
        assert summary["total"] == 4
        assert summary["tracked_refs_scope"] == "DEFAULT"
        first, retry, second_page = _request_bodies(gitlab_client_mock)
        assert first["variables"]["trackedRefsScope"] == "ALL_REFS"
        for body in (retry, second_page):
            assert "trackedRefsScope" not in body["variables"]
            assert "trackedRefsScope" not in body["query"]
        assert "after" not in retry["variables"]
        assert second_page["variables"]["after"] == "cursor1"
        mock_log.warning.assert_called_once_with(
            "Listing vulnerabilities from every tracked ref failed, retrying without the scope",
            tool="list_vulnerabilities",
            project_full_path="namespace/project",
            reason="tracked_refs_scope_rejected",
            errors=[error_message],
        )

    async def test_raises_without_retry_on_other_first_page_errors(
        self, mock_gitlab_version, gitlab_client_mock, metadata
    ):
        """Test an error that isn't a scope rejection raises instead of dropping the scope."""
        mock_gitlab_version.get.return_value = "19.5.0"
        gitlab_client_mock.apost = AsyncMock(
            return_value=_graphql_error("Something else went wrong")
        )

        tool = ListVulnerabilities(metadata=metadata)
        with pytest.raises(
            ToolException, match="GraphQL errors: Something else went wrong"
        ):
            await tool.arun({"project_full_path": "namespace/project"})

        assert gitlab_client_mock.apost.await_count == 1

    async def test_raises_when_retry_without_scope_fails(
        self, mock_gitlab_version, gitlab_client_mock, metadata
    ):
        """Test a retry rejected again raises GitLab's message instead of retrying again."""
        mock_gitlab_version.get.return_value = "19.5.0"
        gitlab_client_mock.apost = AsyncMock(
            side_effect=[
                _graphql_error(ADVANCED_VULN_MANAGEMENT_ERROR),
                _graphql_error(ADVANCED_VULN_MANAGEMENT_ERROR),
            ]
        )

        tool = ListVulnerabilities(metadata=metadata)
        with pytest.raises(
            ToolException,
            match="GraphQL errors: Require advanced vulnerability management",
        ):
            await tool.arun({"project_full_path": "namespace/project"})

        assert gitlab_client_mock.apost.await_count == 2

    async def test_raises_on_errors_without_scope(
        self, mock_gitlab_version, gitlab_client_mock, metadata
    ):
        """Test an error on GitLab older than 19.5 raises GitLab's message without a retry."""
        mock_gitlab_version.get.return_value = "19.4.0"
        gitlab_client_mock.apost = AsyncMock(return_value=_graphql_error("Field error"))

        tool = ListVulnerabilities(metadata=metadata)
        with pytest.raises(ToolException, match="GraphQL errors: Field error"):
            await tool.arun({"project_full_path": "namespace/project"})

        assert gitlab_client_mock.apost.await_count == 1

    async def test_raises_when_later_scoped_page_fails(
        self, mock_gitlab_version, gitlab_client_mock, metadata, vulnerability_data
    ):
        """Test a later page rejecting the scope raises, since its cursor needs the scope."""
        mock_gitlab_version.get.return_value = "19.5.0"
        gitlab_client_mock.apost = AsyncMock(
            side_effect=[
                _vulnerabilities_page(
                    vulnerability_data[:2], has_next_page=True, end_cursor="cursor1"
                ),
                _graphql_error(ADVANCED_VULN_MANAGEMENT_ERROR),
            ]
        )

        tool = ListVulnerabilities(metadata=metadata)
        with pytest.raises(
            ToolException,
            match="GraphQL errors: Require advanced vulnerability management",
        ):
            await tool.arun({"project_full_path": "namespace/project"})

        assert gitlab_client_mock.apost.await_count == 2

        _, second_page = _request_bodies(gitlab_client_mock)
        assert second_page["variables"]["trackedRefsScope"] == "ALL_REFS"
        assert second_page["variables"]["after"] == "cursor1"

    async def test_counts_by_tracked_ref(
        self, mock_gitlab_version, gitlab_client_mock, metadata, vulnerability_data
    ):
        """Test the summary counts vulnerabilities by branch or tag name on 19.5."""
        mock_gitlab_version.get.return_value = "19.5.0"
        tracked_refs = [
            {"name": "main", "refType": "BRANCH"},
            {"name": "main", "refType": "BRANCH"},
            {"name": "v1.0.0", "refType": "TAG"},
            None,
        ]
        nodes = [
            {**vuln, "trackedRef": ref}
            for vuln, ref in zip(vulnerability_data, tracked_refs)
        ]
        gitlab_client_mock.apost = AsyncMock(return_value=_vulnerabilities_page(nodes))

        tool = ListVulnerabilities(metadata=metadata)
        result = json.loads(await tool.arun({"project_full_path": "namespace/project"}))

        assert result["summary"]["by_tracked_ref"] == {
            "main": 2,
            "v1.0.0": 1,
            "UNKNOWN": 1,
        }
        assert result["vulnerabilities"][2]["trackedRef"] == {
            "name": "v1.0.0",
            "refType": "TAG",
        }

    async def test_no_tracked_ref_counts_before_19_5(
        self, mock_gitlab_version, gitlab_client_mock, metadata, vulnerability_data
    ):
        """Test the summary has no by_tracked_ref when trackedRef isn't selected."""
        mock_gitlab_version.get.return_value = "19.4.0"
        gitlab_client_mock.apost = AsyncMock(
            return_value=_vulnerabilities_page(vulnerability_data)
        )

        tool = ListVulnerabilities(metadata=metadata)
        result = json.loads(await tool.arun({"project_full_path": "namespace/project"}))

        assert "by_tracked_ref" not in result["summary"]


def test_list_vulnerabilities_description_covers_every_tracked_ref():
    """Test the description covers every tracked ref and says how to check the scope."""
    description = ListVulnerabilities.model_fields["description"].default

    assert "every tracked branch and tag" in description
    assert "summary.tracked_refs_scope" in description
    assert "by_tracked_ref" in description


class TestDisplayMessageFormatting:
    def test_format_display_message(self):
        """Test display message formatting with various filters."""
        tool = ListVulnerabilities(metadata={})

        args = ListVulnerabilitiesInput(project_full_path="namespace/project")
        message = tool.format_display_message(args)
        assert message == "List vulnerabilities in project namespace/project"

        args = ListVulnerabilitiesInput(
            project_full_path="namespace/project",
            severity=[VulnerabilitySeverity.HIGH, VulnerabilitySeverity.CRITICAL],
        )
        message = tool.format_display_message(args)
        assert "severity: HIGH, CRITICAL" in message

        args = ListVulnerabilitiesInput(
            project_full_path="namespace/project",
            severity=[VulnerabilitySeverity.HIGH],
            report_type=[VulnerabilityReportType.SAST],
        )
        message = tool.format_display_message(args)

        assert "severity: HIGH" in message
        assert "report type: SAST" in message

        args = ListVulnerabilitiesInput(
            project_full_path="namespace/project",
            state=[VulnerabilityState.DETECTED, VulnerabilityState.CONFIRMED],
        )
        message = tool.format_display_message(args)
        assert "state: DETECTED, CONFIRMED" in message


class TestEnumCoverage:
    def test_all_vulnerability_severities(self):
        """Test all VulnerabilitySeverity enum values."""
        severities = list(VulnerabilitySeverity)
        assert len(severities) == 6
        assert VulnerabilitySeverity.CRITICAL in severities
        assert VulnerabilitySeverity.HIGH in severities
        assert VulnerabilitySeverity.MEDIUM in severities
        assert VulnerabilitySeverity.LOW in severities
        assert VulnerabilitySeverity.INFO in severities
        assert VulnerabilitySeverity.UNKNOWN in severities

    def test_all_vulnerability_report_types(self):
        """Test all VulnerabilityReportType enum values."""
        report_types = list(VulnerabilityReportType)
        assert len(report_types) == 10
        assert VulnerabilityReportType.SAST in report_types
        assert VulnerabilityReportType.DEPENDENCY_SCANNING in report_types
        assert VulnerabilityReportType.CONTAINER_SCANNING in report_types


# Dismiss Vulnerability Tests
@pytest.mark.asyncio
async def test_dismiss_vulnerability(gitlab_client_mock, metadata):
    gitlab_client_mock.apost = AsyncMock(
        return_value={
            "data": {
                "vulnerabilityDismiss": {
                    "errors": [],
                    "vulnerability": {
                        "id": "gid://gitlab/Vulnerability/123",
                        "description": "Test vulnerability",
                        "state": "DISMISSED",
                        "dismissedAt": "2023-01-01T00:00:00Z",
                        "dismissalReason": "FALSE_POSITIVE",
                    },
                }
            }
        }
    )

    tool = DismissVulnerability(metadata=metadata)

    input_data = {
        "vulnerability_id": "gid://gitlab/Vulnerability/123",
        "comment": "Security review deemed this a false positive",
        "dismissal_reason": "FALSE_POSITIVE",
    }

    response = await tool.arun(input_data)

    expected_response = json.dumps(
        {
            "vulnerability": {
                "id": "gid://gitlab/Vulnerability/123",
                "description": "Test vulnerability",
                "state": "DISMISSED",
                "dismissedAt": "2023-01-01T00:00:00Z",
                "dismissalReason": "FALSE_POSITIVE",
            }
        }
    )
    assert response == expected_response

    gitlab_client_mock.apost.assert_called_once()
    call_args = gitlab_client_mock.apost.call_args
    body = json.loads(call_args.kwargs["body"])
    assert body["variables"]["vulnerabilityId"] == "gid://gitlab/Vulnerability/123"
    assert (
        body["variables"]["comment"] == "Security review deemed this a false positive"
    )
    assert body["variables"]["dismissalReason"] == "FALSE_POSITIVE"


@pytest.mark.asyncio
async def test_dismiss_vulnerability_with_numeric_id(gitlab_client_mock, metadata):
    gitlab_client_mock.apost = AsyncMock(
        return_value={
            "data": {
                "vulnerabilityDismiss": {
                    "errors": [],
                    "vulnerability": {
                        "id": "gid://gitlab/Vulnerability/123",
                        "description": "Test vulnerability",
                        "state": "DISMISSED",
                        "dismissedAt": "2023-01-01T00:00:00Z",
                        "dismissalReason": "ACCEPTABLE_RISK",
                    },
                }
            }
        }
    )

    tool = DismissVulnerability(metadata=metadata)

    input_data = {
        "vulnerability_id": "123",  # Numeric ID without GraphQL prefix
        "comment": "Acceptable risk after review",
        "dismissal_reason": "ACCEPTABLE_RISK",
    }

    await tool.arun(input_data)

    # Should automatically add the GraphQL prefix
    gitlab_client_mock.apost.assert_called_once()
    call_args = gitlab_client_mock.apost.call_args
    body = json.loads(call_args.kwargs["body"])
    assert body["variables"]["vulnerabilityId"] == "gid://gitlab/Vulnerability/123"


_OVERSIZED_COMMENT = "x" * (MAX_VULNERABILITY_COMMENT_LENGTH + 1)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "tool_class,input_data,expected_error",
    [
        (
            DismissVulnerability,
            {
                "vulnerability_id": "gid://gitlab/Vulnerability/123",
                "comment": _OVERSIZED_COMMENT,
                "dismissal_reason": "FALSE_POSITIVE",
            },
            "comment",
        ),
        (
            DismissVulnerability,
            {
                "vulnerability_id": "gid://gitlab/Vulnerability/123",
                "comment": "Test comment",
                "dismissal_reason": "INVALID_REASON",
            },
            "dismissal_reason",
        ),
        (
            ConfirmVulnerability,
            {"vulnerability_id": "123", "comment": _OVERSIZED_COMMENT},
            "comment",
        ),
        (
            RevertToDetectedVulnerability,
            {
                "vulnerability_id": "gid://gitlab/Vulnerability/123",
                "comment": _OVERSIZED_COMMENT,
            },
            "comment",
        ),
    ],
)
async def test_state_transition_invalid_inputs_rejected_before_api_call(
    gitlab_client_mock, metadata, tool_class, input_data, expected_error
):
    gitlab_client_mock.apost = AsyncMock()
    tool = tool_class(metadata=metadata)

    with pytest.raises(ValidationError, match=expected_error):
        await tool.arun(input_data)

    gitlab_client_mock.apost.assert_not_called()


@pytest.mark.parametrize(
    "input_class,input_data",
    [
        (
            DismissVulnerabilityInput,
            {
                "vulnerability_id": "123",
                "comment": "x" * MAX_VULNERABILITY_COMMENT_LENGTH,
                "dismissal_reason": "FALSE_POSITIVE",
            },
        ),
        (
            ConfirmVulnerabilityInput,
            {
                "vulnerability_id": "123",
                "comment": "x" * MAX_VULNERABILITY_COMMENT_LENGTH,
            },
        ),
        (
            RevertToDetectedVulnerabilityInput,
            {
                "vulnerability_id": "123",
                "comment": "x" * MAX_VULNERABILITY_COMMENT_LENGTH,
            },
        ),
    ],
)
def test_comment_at_limit_accepted(input_class, input_data):
    assert len(input_class(**input_data).comment) == MAX_VULNERABILITY_COMMENT_LENGTH


@pytest.mark.parametrize(
    "input_class",
    [
        DismissVulnerabilityInput,
        ConfirmVulnerabilityInput,
        RevertToDetectedVulnerabilityInput,
    ],
)
def test_comment_limit_exposed_in_tool_schema(input_class):
    field_schema = input_class.model_json_schema()["properties"]["comment"]
    if "anyOf" in field_schema:
        string_schema = next(
            s for s in field_schema["anyOf"] if s.get("type") == "string"
        )
    else:
        string_schema = field_schema

    assert string_schema["maxLength"] == MAX_VULNERABILITY_COMMENT_LENGTH
    assert (
        f"Maximum {MAX_VULNERABILITY_COMMENT_LENGTH:,} characters"
        in field_schema["description"]
    )


def test_dismissal_reason_enum_exposed_in_tool_schema():
    schema = DismissVulnerabilityInput.model_json_schema()
    reason_schema = schema["$defs"]["VulnerabilityDismissalReason"]

    assert reason_schema["enum"] == [
        reason.value for reason in VulnerabilityDismissalReason
    ]


@pytest.mark.asyncio
async def test_dismiss_vulnerability_with_api_errors(gitlab_client_mock, metadata):
    gitlab_client_mock.apost = AsyncMock(
        return_value={
            "data": {
                "vulnerabilityDismiss": {
                    "errors": ["Vulnerability not found", "Access denied"],
                    "vulnerability": None,
                }
            }
        }
    )

    tool = DismissVulnerability(metadata=metadata)

    input_data = {
        "vulnerability_id": "gid://gitlab/Vulnerability/123",
        "comment": "Test comment",
        "dismissal_reason": "FALSE_POSITIVE",
    }

    with pytest.raises(ToolException) as exc_info:
        await tool.arun(input_data)

    assert "Mutation errors:" in str(exc_info.value)
    assert "Vulnerability not found" in str(exc_info.value)
    assert "Access denied" in str(exc_info.value)


@pytest.mark.parametrize(
    "dismissal_reason",
    [
        "ACCEPTABLE_RISK",
        "FALSE_POSITIVE",
        "MITIGATING_CONTROL",
        "USED_IN_TESTS",
        "NOT_APPLICABLE",
    ],
)
@pytest.mark.asyncio
async def test_dismiss_vulnerability_valid_dismissal_reasons(
    gitlab_client_mock, metadata, dismissal_reason
):
    gitlab_client_mock.apost = AsyncMock(
        return_value={
            "data": {
                "vulnerabilityDismiss": {
                    "errors": [],
                    "vulnerability": {
                        "id": "gid://gitlab/Vulnerability/123",
                        "description": "Test vulnerability",
                        "state": "DISMISSED",
                        "dismissedAt": "2023-01-01T00:00:00Z",
                        "dismissalReason": dismissal_reason,
                    },
                }
            }
        }
    )

    tool = DismissVulnerability(metadata=metadata)

    input_data = {
        "vulnerability_id": "gid://gitlab/Vulnerability/123",
        "comment": "Test comment",
        "dismissal_reason": dismissal_reason,
    }

    response = await tool.arun(input_data)

    # Should not return an error
    response_data = json.loads(response)
    assert "error" not in response_data
    assert "vulnerability" in response_data

    gitlab_client_mock.apost.assert_called_once()


@pytest.mark.parametrize(
    "input_data,expected_message",
    [
        (
            DismissVulnerabilityInput(
                vulnerability_id="gid://gitlab/Vulnerability/123",
                comment="Test comment",
                dismissal_reason=VulnerabilityDismissalReason.FALSE_POSITIVE,
            ),
            "Dismiss vulnerability gid://gitlab/Vulnerability/123",
        ),
        (
            DismissVulnerabilityInput(
                vulnerability_id="456",
                comment="Another test comment",
                dismissal_reason=VulnerabilityDismissalReason.ACCEPTABLE_RISK,
            ),
            "Dismiss vulnerability 456",
        ),
    ],
)
def test_dismiss_vulnerability_format_display_message(input_data, expected_message):
    tool = DismissVulnerability(metadata={})
    assert tool.format_display_message(input_data) == expected_message


@pytest.fixture(name="attach_success_client")
def attach_success_client_fixture(gitlab_client_mock):
    gitlab_client_mock.apost = AsyncMock(
        return_value={"data": {"securityScanProfileAttach": {"errors": []}}}
    )
    return gitlab_client_mock


def _attach_bodies(client):
    return [json.loads(c.kwargs["body"]) for c in client.apost.call_args_list]


@pytest.mark.asyncio
@pytest.mark.usefixtures("mock_gitlab_version")
@pytest.mark.parametrize(
    "gl_version,input_data,expected_variables",
    [
        (
            "19.6.0",
            {
                "security_scan_profile_ids": [
                    "sast",
                    "gid://gitlab/Security::ScanProfile/12",
                ],
                "mode": "FILL_SCAN_GAPS",
                "project_ids": ["1", "gid://gitlab/Project/2"],
                "group_ids": ["42"],
            },
            [
                {
                    "input": {
                        "securityScanProfileId": profile_id,
                        "projectIds": [
                            "gid://gitlab/Project/1",
                            "gid://gitlab/Project/2",
                        ],
                        "groupIds": ["gid://gitlab/Group/42"],
                        "mode": "FILL_SCAN_GAPS",
                    }
                }
                for profile_id in (
                    "gid://gitlab/Security::ScanProfile/sast",
                    "gid://gitlab/Security::ScanProfile/12",
                )
            ],
        ),
        (
            "19.6.0-pre",
            {
                "security_scan_profile_ids": '["gid://gitlab/Security::ScanProfile/12"]',
                "mode": "REPLACE",
                "project_ids": '["gid://gitlab/Project/1"]',
            },
            [
                {
                    "input": {
                        "securityScanProfileId": "gid://gitlab/Security::ScanProfile/12",
                        "projectIds": ["gid://gitlab/Project/1"],
                        "groupIds": [],
                        "mode": "REPLACE",
                    }
                }
            ],
        ),
    ],
    ids=["projects_and_groups", "json_strings_projects_only"],
)
async def test_attach_security_scan_profile(
    attach_success_client, metadata, input_data, expected_variables
):
    tool = AttachSecurityScanProfile(metadata=metadata)

    response = await tool.arun(input_data)

    bodies = _attach_bodies(attach_success_client)
    assert json.loads(response) == {
        "attached_profile_ids": [
            v["input"]["securityScanProfileId"] for v in expected_variables
        ],
        "scheduled_for_groups": bool(input_data.get("group_ids")),
    }
    assert "securityScanProfileAttach(input: $input)" in bodies[0]["query"]
    assert [b["variables"] for b in bodies] == expected_variables


@pytest.mark.parametrize(
    "input_data",
    [
        {"security_scan_profile_ids": ["sast"], "project_ids": ["1"]},
        {
            "security_scan_profile_ids": ["sast"],
            "mode": "OVERWRITE",
            "project_ids": ["1"],
        },
        {"security_scan_profile_ids": [], "mode": "SET", "project_ids": ["1"]},
        {
            "security_scan_profile_ids": [str(i) for i in range(11)],
            "mode": "SET",
            "project_ids": ["1"],
        },
        {"security_scan_profile_ids": "not json", "mode": "SET", "project_ids": ["1"]},
        {"security_scan_profile_ids": '"sast"', "mode": "SET", "project_ids": ["1"]},
        {
            "security_scan_profile_ids": ["sast"],
            "mode": "SET",
            "project_ids": [str(i) for i in range(101)],
        },
        {
            "security_scan_profile_ids": ["sast"],
            "mode": "SET",
            "group_ids": [str(i) for i in range(101)],
        },
    ],
    ids=[
        "missing_mode",
        "unknown_mode",
        "no_profiles",
        "too_many_profiles",
        "invalid_json",
        "json_not_a_list",
        "too_many_projects",
        "too_many_groups",
    ],
)
def test_attach_security_scan_profile_input_validation(input_data):
    with pytest.raises(ValidationError):
        AttachSecurityScanProfileInput(**input_data)


@pytest.mark.parametrize(
    "input_data,message",
    [
        (
            {
                "security_scan_profile_ids": ["sast", "triage_and_remediation"],
                "project_ids": ["1"],
            },
            "Unsupported scan profile 'gid://gitlab/Security::ScanProfile/triage_and_remediation'",
        ),
        (
            {
                "security_scan_profile_ids": ["gid://gitlab/Project/12"],
                "project_ids": ["1"],
            },
            "Unsupported scan profile 'gid://gitlab/Project/12'",
        ),
        (
            {"security_scan_profile_ids": ["sast"]},
            "Provide at least one project ID or group ID",
        ),
        (
            {
                "security_scan_profile_ids": ["sast"],
                "project_ids": [str(i) for i in range(60)],
                "group_ids": [str(i) for i in range(41)],
            },
            "Provide at most 100 project and group IDs combined",
        ),
    ],
    ids=[
        "unsupported_default",
        "mismatched_gid_type",
        "no_targets",
        "too_many_targets",
    ],
)
def test_attach_security_scan_profile_input_rules(input_data, message):
    with pytest.raises(ValidationError, match=message):
        AttachSecurityScanProfileInput(mode="FILL_SCAN_GAPS", **input_data)


def test_attach_security_scan_profile_input_allows_saved_and_default_profiles():
    args = AttachSecurityScanProfileInput(
        security_scan_profile_ids=[
            "12",
            "gid://gitlab/Security::ScanProfile/13",
            "dependency_scanning",
            "skillguard",
            "skill_analyzer",
            "business_logic",
            "gid://gitlab/Security::ScanProfile/business_logic_security_review",
            "triage_and_remediation_conservative",
            "triage_and_remediation_standard",
            "triage_and_remediation_proactive",
        ],
        mode="SET",
        project_ids=[str(i) for i in range(60)],
        group_ids=[str(i) for i in range(40)],
    )

    assert len(args.project_ids) + len(args.group_ids) == 100


@pytest.mark.asyncio
@pytest.mark.usefixtures("mock_gitlab_version")
@pytest.mark.parametrize("gl_version", ["19.5.9"])
async def test_attach_security_scan_profile_requires_gitlab_19_6(
    attach_success_client, metadata
):
    tool = AttachSecurityScanProfile(metadata=metadata)

    with pytest.raises(ToolException, match="requires GitLab 19.6"):
        await tool.arun(
            {
                "security_scan_profile_ids": ["sast"],
                "mode": "FILL_SCAN_GAPS",
                "group_ids": ["42"],
            }
        )

    attach_success_client.apost.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.usefixtures("mock_gitlab_version")
@pytest.mark.parametrize("gl_version", ["19.6.0"])
async def test_attach_security_scan_profile_logs_each_attempt_and_the_result(
    attach_success_client, metadata
):
    tool = AttachSecurityScanProfile(metadata=metadata)

    with capture_logs() as logs:
        await tool.arun(
            {
                "security_scan_profile_ids": ["sast", "12"],
                "mode": "SET",
                "project_ids": ["1", "2"],
                "group_ids": ["42"],
            }
        )

    attach_logs = [log for log in logs if log["event"].startswith("Security scan")]
    common = {
        "log_level": "info",
        "tool": "attach_security_scan_profile",
        "mode": "SET",
        "project_count": 2,
        "group_count": 1,
        "outcome": "success",
        "reason": None,
    }
    assert attach_logs == [
        {
            "event": "Security scan profile attach attempt",
            "profile_id": "gid://gitlab/Security::ScanProfile/sast",
            **common,
        },
        {
            "event": "Security scan profile attach attempt",
            "profile_id": "gid://gitlab/Security::ScanProfile/12",
            **common,
        },
        {
            "event": "Security scan profile attach result",
            "applied_profile_ids": [
                "gid://gitlab/Security::ScanProfile/sast",
                "gid://gitlab/Security::ScanProfile/12",
            ],
            **common,
        },
    ]


@pytest.mark.asyncio
@pytest.mark.usefixtures("mock_gitlab_version")
@pytest.mark.parametrize("gl_version", ["19.6.0"])
@pytest.mark.parametrize(
    "second_response,message,reason",
    [
        (
            {"data": None, "errors": [{"message": "Access denied"}]},
            "Failed to attach gid://gitlab/Security::ScanProfile/13: Access denied",
            "graphql_error",
        ),
        (
            GitLabHttpResponse(status_code=500, body="boom"),
            "Failed to attach gid://gitlab/Security::ScanProfile/13: .*500",
            "http_error",
        ),
        (
            {"data": {}},
            "Failed to attach gid://gitlab/Security::ScanProfile/13: no result returned",
            "no_result",
        ),
        (
            {
                "data": {
                    "securityScanProfileAttach": {
                        "errors": [
                            "A custom scan profile named 'SAST' already exists. Rename it to use the default."
                        ]
                    }
                }
            },
            "Failed to attach gid://gitlab/Security::ScanProfile/13: A custom scan profile named 'SAST'",
            "attach_error",
        ),
        (
            {
                "data": {
                    "securityScanProfileAttach": {
                        "errors": [
                            "Project 'Full' (group/full) has reached the maximum limit of scan profiles.",
                            "An error has occurred during profile attachment",
                        ]
                    }
                }
            },
            "Failed to attach gid://gitlab/Security::ScanProfile/13: .*An error has occurred during profile attachment",
            "attach_error",
        ),
        (
            TimeoutError(),
            "Failed to attach gid://gitlab/Security::ScanProfile/13: TimeoutError",
            "request_error",
        ),
    ],
    ids=[
        "top_level_errors",
        "http_failure",
        "empty_data",
        "profile_name_taken",
        "limit_and_other_errors",
        "request_exception",
    ],
)
async def test_attach_security_scan_profile_stops_on_first_failure(
    gitlab_client_mock, metadata, second_response, message, reason
):
    gitlab_client_mock.apost = AsyncMock(
        side_effect=[
            {"data": {"securityScanProfileAttach": {"errors": []}}},
            second_response,
        ]
    )
    tool = AttachSecurityScanProfile(metadata=metadata)

    with (
        patch("duo_workflow_service.tools.security.log_exception") as log_exception,
        capture_logs() as logs,
        pytest.raises(ToolException, match=message) as exc_info,
    ):
        await tool.arun(
            {
                "security_scan_profile_ids": ["12", "13", "sast"],
                "mode": "APPEND",
                "group_ids": ["42"],
            }
        )

    assert (
        "It may be partly applied. "
        "Profiles already attached: gid://gitlab/Security::ScanProfile/12."
    ) in str(exc_info.value)
    assert gitlab_client_mock.apost.call_count == 2
    assert log_exception.called is (reason == "request_error")
    failure = {
        "log_level": "warning",
        "outcome": "failure",
        "reason": reason,
        "mode": "APPEND",
        "project_count": 0,
        "group_count": 1,
    }
    assert {
        "event": "Security scan profile attach attempt",
        "profile_id": "gid://gitlab/Security::ScanProfile/13",
        **failure,
    }.items() <= logs[-2].items()
    assert {
        "event": "Security scan profile attach result",
        "applied_profile_ids": ["gid://gitlab/Security::ScanProfile/12"],
        **failure,
    }.items() <= logs[-1].items()


@pytest.mark.asyncio
@pytest.mark.usefixtures("mock_gitlab_version")
@pytest.mark.parametrize("gl_version", ["19.6.0"])
async def test_attach_security_scan_profile_reports_partial_attach_and_continues(
    gitlab_client_mock, metadata
):
    limit_error = (
        "Project 'Full' (group/full) has reached the maximum limit of scan profiles."
    )
    gitlab_client_mock.apost = AsyncMock(
        side_effect=[
            {"data": {"securityScanProfileAttach": {"errors": [limit_error]}}},
            {"data": {"securityScanProfileAttach": {"errors": []}}},
        ]
    )
    tool = AttachSecurityScanProfile(metadata=metadata)

    with capture_logs() as logs:
        response = await tool.arun(
            {
                "security_scan_profile_ids": ["12", "sast"],
                "mode": "SET",
                "project_ids": ["1", "2"],
            }
        )

    assert json.loads(response) == {
        "attached_profile_ids": [
            "gid://gitlab/Security::ScanProfile/12",
            "gid://gitlab/Security::ScanProfile/sast",
        ],
        "profile_errors": {"gid://gitlab/Security::ScanProfile/12": [limit_error]},
        "scheduled_for_groups": False,
    }
    assert gitlab_client_mock.apost.call_count == 2
    attach_logs = [log for log in logs if log["event"].startswith("Security scan")]
    assert [(log["outcome"], log["reason"]) for log in attach_logs] == [
        ("partial", "attach_errors"),
        ("success", None),
        ("partial", "attach_errors"),
    ]


@pytest.mark.parametrize(
    "mode,project_ids,group_ids,expected_message",
    [
        (
            "FILL_SCAN_GAPS",
            ["1", "2"],
            ["42"],
            "Attach scan profiles sast, secret_detection (FILL_SCAN_GAPS) "
            "to 2 projects (1, 2) and 1 groups (42).",
        ),
        (
            "SET",
            ["1", "2", "3", "4", "5"],
            [],
            "Attach scan profiles sast, secret_detection (SET) "
            "to 5 projects (1, 2, 3 and 2 more). "
            "Removes other profiles of the same scan type from the targets.",
        ),
        (
            "REPLACE",
            [],
            ["42"],
            "Attach scan profiles sast, secret_detection (REPLACE) to 1 groups (42). "
            "Replaces existing profiles of the same scan type on the targets.",
        ),
    ],
    ids=["fill_gaps", "set", "replace"],
)
def test_attach_security_scan_profile_format_display_message(
    mode, project_ids, group_ids, expected_message
):
    tool = AttachSecurityScanProfile(metadata={})
    args = AttachSecurityScanProfileInput(
        security_scan_profile_ids=["sast", "secret_detection"],
        mode=mode,
        project_ids=project_ids,
        group_ids=group_ids,
    )

    assert tool.format_display_message(args) == expected_message


@pytest.mark.asyncio
async def test_link_vulnerability_to_issue(gitlab_client_mock, metadata):
    gitlab_client_mock.apost = AsyncMock(
        return_value={
            "data": {
                "vulnerabilityIssueLinkCreate": {
                    "errors": [],
                    "issueLinks": [
                        {
                            "id": "gid://gitlab/VulnerabilityIssueLink/1",
                            "issue": {
                                "id": "gid://gitlab/Issue/1",
                                "title": "Security Issue #1",
                                "name": "Security Issue #1",
                            },
                            "linkType": "RELATED",
                        }
                    ],
                }
            }
        }
    )

    tool = LinkVulnerabilityToIssue(metadata=metadata)

    input_data = {
        "issue_id": "gid://gitlab/Issue/1",
        "vulnerability_ids": [
            "gid://gitlab/Vulnerability/23",
            "gid://gitlab/Vulnerability/10",
        ],
    }

    response = await tool.arun(input_data)

    expected_response = json.dumps(
        {
            "issueLinks": [
                {
                    "id": "gid://gitlab/VulnerabilityIssueLink/1",
                    "issue": {
                        "id": "gid://gitlab/Issue/1",
                        "title": "Security Issue #1",
                        "name": "Security Issue #1",
                    },
                    "linkType": "RELATED",
                }
            ]
        }
    )
    assert response == expected_response

    # editorconfig-checker-disable
    expected_mutation = """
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

    gitlab_client_mock.apost.assert_called_once_with(
        path="/api/graphql",
        body=json.dumps(
            {
                "query": expected_mutation,
                "variables": {
                    "issueId": "gid://gitlab/Issue/1",
                    "vulnerabilityIds": [
                        "gid://gitlab/Vulnerability/23",
                        "gid://gitlab/Vulnerability/10",
                    ],
                },
            }
        ),
    )


@pytest.mark.asyncio
async def test_link_vulnerability_to_issue_with_numeric_ids(
    gitlab_client_mock, metadata
):
    gitlab_client_mock.apost = AsyncMock(
        return_value={
            "data": {
                "vulnerabilityIssueLinkCreate": {
                    "errors": [],
                    "issueLinks": [
                        {
                            "id": "gid://gitlab/VulnerabilityIssueLink/1",
                            "issue": {
                                "id": "gid://gitlab/Issue/1",
                                "title": "Security Issue #1",
                                "name": "Security Issue #1",
                            },
                            "linkType": "RELATED",
                        }
                    ],
                }
            }
        }
    )

    tool = LinkVulnerabilityToIssue(metadata=metadata)

    input_data = {
        "issue_id": "1",
        "vulnerability_ids": ["23", "gid://gitlab/Vulnerability/10"],
    }

    response = await tool.arun(input_data)

    gitlab_client_mock.apost.assert_called_once()
    call_args = gitlab_client_mock.apost.call_args
    body = json.loads(call_args[1]["body"])
    assert body["variables"]["issueId"] == "gid://gitlab/Issue/1"
    assert body["variables"]["vulnerabilityIds"] == [
        "gid://gitlab/Vulnerability/23",
        "gid://gitlab/Vulnerability/10",
    ]

    response_data = json.loads(response)
    assert "error" not in response_data
    assert "issueLinks" in response_data


@pytest.mark.asyncio
async def test_link_vulnerability_to_issue_with_api_errors(
    gitlab_client_mock, metadata
):
    gitlab_client_mock.apost = AsyncMock(
        return_value={
            "data": {
                "vulnerabilityIssueLinkCreate": {
                    "errors": ["Issue not found", "Vulnerability not found"],
                    "issueLinks": None,
                }
            }
        }
    )

    tool = LinkVulnerabilityToIssue(metadata=metadata)

    input_data = {
        "issue_id": "gid://gitlab/Issue/999",
        "vulnerability_ids": ["gid://gitlab/Vulnerability/999"],
    }

    with pytest.raises(ToolException) as exc_info:
        await tool.arun(input_data)

    assert "Mutation errors:" in str(exc_info.value)
    assert "Issue not found" in str(exc_info.value)
    assert "Vulnerability not found" in str(exc_info.value)


@pytest.mark.asyncio
async def test_link_vulnerability_to_issue_exception(gitlab_client_mock, metadata):
    gitlab_client_mock.apost = AsyncMock(side_effect=Exception("API Error"))

    tool = LinkVulnerabilityToIssue(metadata=metadata)

    input_data = {
        "issue_id": "1",
        "vulnerability_ids": ["23"],
    }

    with pytest.raises(Exception) as exc_info:
        await tool.arun(input_data)

    assert "API Error" in str(exc_info.value)


@pytest.mark.parametrize(
    "input_data,expected_message",
    [
        (
            LinkVulnerabilityToIssueInput(
                issue_id="gid://gitlab/Issue/1",
                vulnerability_ids=[
                    "gid://gitlab/Vulnerability/23",
                    "gid://gitlab/Vulnerability/10",
                ],
            ),
            "Link issue to vulnerability ['gid://gitlab/Vulnerability/23', 'gid://gitlab/Vulnerability/10']",
        ),
        (
            LinkVulnerabilityToIssueInput(issue_id="1", vulnerability_ids=["23"]),
            "Link issue to vulnerability ['23']",
        ),
    ],
)
def test_link_vulnerability_to_issue_format_display_message(
    input_data, expected_message
):
    tool = LinkVulnerabilityToIssue(metadata={})
    assert tool.format_display_message(input_data) == expected_message


@pytest.mark.asyncio
async def test_confirm_vulnerability(gitlab_client_mock, metadata):
    gitlab_client_mock.apost = AsyncMock(
        return_value={
            "data": {
                "vulnerabilityConfirm": {
                    "vulnerability": {
                        "id": "gid://gitlab/Vulnerability/123",
                        "state": "CONFIRMED",
                        "title": "Test Vulnerability",
                        "severity": "HIGH",
                        "reportType": "SAST",
                    },
                    "errors": [],
                }
            }
        }
    )

    tool = ConfirmVulnerability(metadata=metadata)

    input_data = {
        "vulnerability_id": "gid://gitlab/Vulnerability/123",
        "comment": "Verified as a real security issue",
    }

    response = await tool.arun(input_data)

    expected_response = json.dumps(
        {
            "vulnerability": {
                "id": "gid://gitlab/Vulnerability/123",
                "state": "CONFIRMED",
                "title": "Test Vulnerability",
                "severity": "HIGH",
                "reportType": "SAST",
            },
            "success": True,
            "message": "Vulnerability confirmed successfully",
        }
    )
    assert response == expected_response

    # editorconfig-checker-disable
    expected_mutation = """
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
    # editorconfig-checker-enable

    gitlab_client_mock.apost.assert_called_once_with(
        path="/api/graphql",
        body=json.dumps(
            {
                "query": expected_mutation,
                "variables": {
                    "vulnerabilityId": "gid://gitlab/Vulnerability/123",
                    "comment": "Verified as a real security issue",
                },
            }
        ),
    )


@pytest.mark.asyncio
async def test_confirm_vulnerability_without_comment(gitlab_client_mock, metadata):
    gitlab_client_mock.apost = AsyncMock(
        return_value={
            "data": {
                "vulnerabilityConfirm": {
                    "vulnerability": {
                        "id": "gid://gitlab/Vulnerability/123",
                        "state": "CONFIRMED",
                        "title": "Test Vulnerability",
                        "severity": "HIGH",
                        "reportType": "SAST",
                    },
                    "errors": [],
                }
            }
        }
    )

    tool = ConfirmVulnerability(metadata=metadata)

    input_data = {
        "vulnerability_id": "gid://gitlab/Vulnerability/123",
    }

    response = await tool.arun(input_data)

    expected_response = json.dumps(
        {
            "vulnerability": {
                "id": "gid://gitlab/Vulnerability/123",
                "state": "CONFIRMED",
                "title": "Test Vulnerability",
                "severity": "HIGH",
                "reportType": "SAST",
            },
            "success": True,
            "message": "Vulnerability confirmed successfully",
        }
    )
    assert response == expected_response

    # editorconfig-checker-disable
    expected_mutation = """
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
    # editorconfig-checker-enable

    gitlab_client_mock.apost.assert_called_once_with(
        path="/api/graphql",
        body=json.dumps(
            {
                "query": expected_mutation,
                "variables": {
                    "vulnerabilityId": "gid://gitlab/Vulnerability/123",
                    "comment": None,
                },
            }
        ),
    )


@pytest.mark.asyncio
async def test_confirm_vulnerability_with_numeric_id(gitlab_client_mock, metadata):
    gitlab_client_mock.apost = AsyncMock(
        return_value={
            "data": {
                "vulnerabilityConfirm": {
                    "vulnerability": {
                        "id": "gid://gitlab/Vulnerability/123",
                        "state": "CONFIRMED",
                        "title": "Test Vulnerability",
                        "severity": "HIGH",
                        "reportType": "SAST",
                    },
                    "errors": [],
                }
            }
        }
    )

    tool = ConfirmVulnerability(metadata=metadata)

    input_data = {
        "vulnerability_id": "123",  # Numeric ID
        "comment": "Verified as a real security issue",
    }

    response = await tool.arun(input_data)

    expected_response = json.dumps(
        {
            "vulnerability": {
                "id": "gid://gitlab/Vulnerability/123",
                "state": "CONFIRMED",
                "title": "Test Vulnerability",
                "severity": "HIGH",
                "reportType": "SAST",
            },
            "success": True,
            "message": "Vulnerability confirmed successfully",
        }
    )
    assert response == expected_response

    # editorconfig-checker-disable
    expected_mutation = """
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
    # editorconfig-checker-enable

    gitlab_client_mock.apost.assert_called_once_with(
        path="/api/graphql",
        body=json.dumps(
            {
                "query": expected_mutation,
                "variables": {
                    "vulnerabilityId": "gid://gitlab/Vulnerability/123",
                    "comment": "Verified as a real security issue",
                },
            }
        ),
    )


@pytest.mark.asyncio
async def test_confirm_vulnerability_with_graphql_errors(gitlab_client_mock, metadata):
    gitlab_client_mock.apost = AsyncMock(
        return_value={
            "data": {
                "vulnerabilityConfirm": {
                    "vulnerability": None,
                    "errors": ["Vulnerability not found"],
                }
            }
        }
    )

    tool = ConfirmVulnerability(metadata=metadata)

    with pytest.raises(ToolException) as exc_info:
        await tool.arun({"vulnerability_id": "gid://gitlab/Vulnerability/999"})

    assert "GraphQL errors:" in str(exc_info.value)
    assert "Vulnerability not found" in str(exc_info.value)


@pytest.mark.asyncio
async def test_confirm_vulnerability_exception(gitlab_client_mock, metadata):
    gitlab_client_mock.apost = AsyncMock(side_effect=Exception("API Error"))

    tool = ConfirmVulnerability(metadata=metadata)

    with pytest.raises(Exception, match="API Error"):
        await tool.arun({"vulnerability_id": "gid://gitlab/Vulnerability/123"})


@pytest.mark.parametrize(
    "input_data,expected_message",
    [
        (
            ConfirmVulnerabilityInput(vulnerability_id="123"),
            "Confirm vulnerability 123",
        ),
        (
            ConfirmVulnerabilityInput(
                vulnerability_id="gid://gitlab/Vulnerability/456"
            ),
            "Confirm vulnerability gid://gitlab/Vulnerability/456",
        ),
    ],
)
def test_confirm_vulnerability_format_display_message(input_data, expected_message):
    tool = ConfirmVulnerability(metadata={})
    assert tool.format_display_message(input_data) == expected_message


@pytest.mark.asyncio
async def test_revert_to_detected_vulnerability(gitlab_client_mock, metadata):
    gitlab_client_mock.apost = AsyncMock(
        return_value={
            "data": {
                "vulnerabilityRevertToDetected": {
                    "errors": [],
                    "vulnerability": {
                        "id": "gid://gitlab/Vulnerability/123",
                        "title": "SQL Injection",
                        "state": "DETECTED",
                        "severity": "HIGH",
                    },
                }
            }
        }
    )

    tool = RevertToDetectedVulnerability(metadata=metadata)

    input_data = {
        "vulnerability_id": "gid://gitlab/Vulnerability/123",
        "comment": "Reverting for re-assessment",
    }

    response = await tool.arun(input_data)

    expected_response = json.dumps(
        {
            "vulnerability": {
                "id": "gid://gitlab/Vulnerability/123",
                "title": "SQL Injection",
                "state": "DETECTED",
                "severity": "HIGH",
            },
            "status": "reverted_to_detected",
        }
    )
    assert response == expected_response

    # editorconfig-checker-disable
    expected_mutation = """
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

    gitlab_client_mock.apost.assert_called_once_with(
        path="/api/graphql",
        body=json.dumps(
            {
                "query": expected_mutation,
                "variables": {
                    "vulnerabilityId": "gid://gitlab/Vulnerability/123",
                    "comment": "Reverting for re-assessment",
                },
            }
        ),
    )


@pytest.mark.asyncio
async def test_revert_to_detected_vulnerability_exception(gitlab_client_mock, metadata):
    gitlab_client_mock.apost = AsyncMock(side_effect=Exception("API Error"))

    tool = RevertToDetectedVulnerability(metadata=metadata)

    with pytest.raises(Exception, match="API Error"):
        await tool.arun({"vulnerability_id": "gid://gitlab/Vulnerability/123"})


@pytest.mark.parametrize(
    "input_data,expected_message",
    [
        (
            RevertToDetectedVulnerabilityInput(
                vulnerability_id="gid://gitlab/Vulnerability/123"
            ),
            "Revert vulnerability gid://gitlab/Vulnerability/123 to detected state",
        ),
        (
            RevertToDetectedVulnerabilityInput(
                vulnerability_id="gid://gitlab/Vulnerability/456",
                comment="Reverting for re-assessment after code changes",
            ),
            "Revert vulnerability gid://gitlab/Vulnerability/456 to detected state - Reason: Reverting for re-assessment after code changes",
        ),
    ],
)
def test_revert_to_detected_vulnerability_format_display_message(
    input_data, expected_message
):
    tool = RevertToDetectedVulnerability(metadata={})
    assert tool.format_display_message(input_data) == expected_message


@pytest.fixture(name="vulnerability_ids")
def vulnerability_ids_fixture():
    return [
        "gid://gitlab/Vulnerability/542",
        "gid://gitlab/Vulnerability/543",
    ]


@pytest.fixture(name="input_data")
def input_data_fixture(vulnerability_ids):
    return {
        "project_full_path": "gitlab-duo/test",
        "vulnerability_ids": vulnerability_ids,
    }


@pytest.fixture(name="successful_project_response")
def successful_project_response_fixture():
    return {"data": {"project": {"id": "gid://gitlab/Project/1000000"}}}


@pytest.fixture(name="successful_issue_response")
def successful_issue_response_fixture():
    return {
        "data": {
            "vulnerabilitiesCreateIssue": {
                "issue": {
                    "id": "gid://gitlab/Issue/641",
                    "title": "Investigate vulnerabilities",
                    "name": "Investigate vulnerabilities",
                },
                "errors": [],
            }
        }
    }


@pytest.fixture(name="successful_mock_sequence")
def successful_mock_sequence_fixture(
    successful_project_response, successful_issue_response
):
    return [successful_project_response, successful_issue_response]


@pytest.fixture(name="expected_response")
def expected_response_fixture():
    return json.dumps(
        {
            "issue": {
                "id": "gid://gitlab/Issue/641",
                "title": "Investigate vulnerabilities",
                "name": "Investigate vulnerabilities",
            }
        }
    )


@pytest.mark.asyncio
async def test_create_vulnerability_issue(
    gitlab_client_mock,
    metadata,
    input_data,
    successful_mock_sequence,
    expected_response,
):
    gitlab_client_mock.apost = AsyncMock(side_effect=successful_mock_sequence)

    tool = CreateVulnerabilityIssue(metadata=metadata)
    response = await tool.arun(input_data)

    assert response == expected_response
    assert gitlab_client_mock.apost.call_count == 2

    first_call = gitlab_client_mock.apost.call_args_list[0]
    project_query_body = json.loads(first_call[1]["body"])
    assert "project(fullPath: $projectFullPath)" in project_query_body["query"]
    assert project_query_body["variables"]["projectFullPath"] == "gitlab-duo/test"

    second_call = gitlab_client_mock.apost.call_args_list[1]
    mutation_body = json.loads(second_call[1]["body"])
    assert "vulnerabilitiesCreateIssue" in mutation_body["query"]
    assert mutation_body["variables"]["projectId"] == "gid://gitlab/Project/1000000"
    assert mutation_body["variables"]["vulnerabilityIds"] == [
        "gid://gitlab/Vulnerability/542",
        "gid://gitlab/Vulnerability/543",
    ]


@pytest.mark.asyncio
async def test_create_vulnerability_issue_with_numeric_ids(
    gitlab_client_mock, metadata, successful_mock_sequence
):
    input_data = {
        "project_full_path": "gitlab-duo/test",
        "vulnerability_ids": ["542", "gid://gitlab/Vulnerability/543"],
    }

    gitlab_client_mock.apost = AsyncMock(side_effect=successful_mock_sequence)

    tool = CreateVulnerabilityIssue(metadata=metadata)
    response = await tool.arun(input_data)

    mutation_call = gitlab_client_mock.apost.call_args_list[1]
    mutation_body = json.loads(mutation_call[1]["body"])
    assert mutation_body["variables"]["vulnerabilityIds"] == [
        "gid://gitlab/Vulnerability/542",
        "gid://gitlab/Vulnerability/543",
    ]

    response_data = json.loads(response)
    assert "error" not in response_data
    assert "issue" in response_data


@pytest.mark.asyncio
async def test_create_vulnerability_issue_project_not_found(
    gitlab_client_mock, metadata
):
    input_data = {
        "project_full_path": "nonexistent/project",
        "vulnerability_ids": ["gid://gitlab/Vulnerability/542"],
    }

    gitlab_client_mock.apost = AsyncMock(return_value={"data": {"project": None}})

    tool = CreateVulnerabilityIssue(metadata=metadata)
    with pytest.raises(ToolException) as exc_info:
        await tool.arun(input_data)

    assert "Project not found or access denied: nonexistent/project" in str(
        exc_info.value
    )
    assert gitlab_client_mock.apost.call_count == 1


@pytest.mark.asyncio
async def test_create_vulnerability_issue_with_mutation_errors(
    gitlab_client_mock, metadata, input_data, successful_project_response
):
    error_issue_response = {
        "data": {
            "vulnerabilitiesCreateIssue": {
                "issue": None,
                "errors": [
                    "Vulnerability not found",
                    "Insufficient permissions",
                ],
            }
        }
    }

    gitlab_client_mock.apost = AsyncMock(
        side_effect=[successful_project_response, error_issue_response]
    )

    tool = CreateVulnerabilityIssue(metadata=metadata)
    test_input = {**input_data, "vulnerability_ids": ["gid://gitlab/Vulnerability/999"]}

    with pytest.raises(ToolException) as exc_info:
        await tool.arun(test_input)

    assert "Mutation errors:" in str(exc_info.value)
    assert "Vulnerability not found" in str(exc_info.value)
    assert "Insufficient permissions" in str(exc_info.value)


@pytest.mark.asyncio
async def test_create_vulnerability_issue_exception(
    gitlab_client_mock, metadata, input_data
):
    gitlab_client_mock.apost = AsyncMock(side_effect=Exception("API Error"))

    tool = CreateVulnerabilityIssue(metadata=metadata)

    with pytest.raises(Exception) as exc_info:
        await tool.arun(input_data)

    assert "API Error" in str(exc_info.value)


@pytest.mark.asyncio
async def test_create_vulnerability_issue_invalid_project_response(
    gitlab_client_mock, metadata, input_data
):
    gitlab_client_mock.apost = AsyncMock(return_value=None)

    tool = CreateVulnerabilityIssue(metadata=metadata)
    with pytest.raises(ToolException) as exc_info:
        await tool.arun(input_data)

    assert "Invalid GraphQL response for project: gitlab-duo/test" in str(
        exc_info.value
    )


@pytest.mark.asyncio
async def test_create_vulnerability_issue_project_response_missing_data(
    gitlab_client_mock, metadata, input_data
):
    gitlab_client_mock.apost = AsyncMock(return_value={"errors": ["Some error"]})

    tool = CreateVulnerabilityIssue(metadata=metadata)
    with pytest.raises(ToolException) as exc_info:
        await tool.arun(input_data)

    assert "Invalid GraphQL response for project: gitlab-duo/test" in str(
        exc_info.value
    )


@pytest.mark.asyncio
async def test_create_vulnerability_issue_invalid_mutation_response(
    gitlab_client_mock, metadata, input_data, successful_project_response
):
    gitlab_client_mock.apost = AsyncMock(
        side_effect=[successful_project_response, None]
    )

    tool = CreateVulnerabilityIssue(metadata=metadata)

    with pytest.raises(ToolException) as exc_info:
        await tool.arun(input_data)

    assert "Invalid GraphQL response" in str(exc_info.value)


@pytest.mark.asyncio
async def test_create_vulnerability_issue_mutation_response_missing_data(
    gitlab_client_mock, metadata, input_data, successful_project_response
):
    gitlab_client_mock.apost = AsyncMock(
        side_effect=[successful_project_response, {"errors": ["Some mutation error"]}]
    )

    tool = CreateVulnerabilityIssue(metadata=metadata)

    with pytest.raises(ToolException) as exc_info:
        await tool.arun(input_data)

    assert "Invalid GraphQL response" in str(exc_info.value)


@pytest.mark.asyncio
async def test_create_vulnerability_issue_mutation_response_missing_key(
    gitlab_client_mock, metadata, input_data, successful_project_response
):
    gitlab_client_mock.apost = AsyncMock(
        side_effect=[successful_project_response, {"data": {"someOtherField": "value"}}]
    )

    tool = CreateVulnerabilityIssue(metadata=metadata)

    with pytest.raises(ToolException) as exc_info:
        await tool.arun(input_data)

    assert "Invalid GraphQL response" in str(exc_info.value)


@pytest.mark.parametrize(
    "test_input_data,expected_message",
    [
        (
            CreateVulnerabilityIssueInput(
                project_full_path="gitlab-duo/test",
                vulnerability_ids=[
                    "gid://gitlab/Vulnerability/542",
                    "gid://gitlab/Vulnerability/543",
                ],
            ),
            "Create issue for vulnerabilities in project gitlab-duo/test",
        ),
        (
            CreateVulnerabilityIssueInput(
                project_full_path="namespace/project", vulnerability_ids=["542"]
            ),
            "Create issue for vulnerabilities in project namespace/project",
        ),
    ],
)
def test_create_vulnerability_issue_format_display_message(
    test_input_data, expected_message
):
    tool = CreateVulnerabilityIssue(metadata={})
    assert tool.format_display_message(test_input_data) == expected_message


@pytest.mark.parametrize(
    "vulnerability_ids,expected",
    [
        (
            '["gid://gitlab/Vulnerability/1", "gid://gitlab/Vulnerability/2"]',
            ["gid://gitlab/Vulnerability/1", "gid://gitlab/Vulnerability/2"],
        ),
        (
            ["gid://gitlab/Vulnerability/1"],
            ["gid://gitlab/Vulnerability/1"],
        ),
    ],
)
def test_create_vulnerability_issue_input_coerce_to_list(vulnerability_ids, expected):
    input_data = CreateVulnerabilityIssueInput(
        project_full_path="namespace/project",
        vulnerability_ids=vulnerability_ids,
    )
    assert input_data.vulnerability_ids == expected


@pytest.mark.parametrize(
    "vulnerability_ids,expected_error",
    [
        (
            "not valid json",
            "Invalid JSON string",
        ),
        (
            '"gid://gitlab/Vulnerability/1"',
            "Expected JSON string to deserialize to a list, got str",
        ),
        (
            "123",
            "Expected JSON string to deserialize to a list, got int",
        ),
        (
            "null",
            "Expected JSON string to deserialize to a list, got NoneType",
        ),
    ],
)
def test_create_vulnerability_issue_input_coerce_to_list_invalid(
    vulnerability_ids, expected_error
):
    with pytest.raises(ValidationError) as exc_info:
        CreateVulnerabilityIssueInput(
            project_full_path="namespace/project",
            vulnerability_ids=vulnerability_ids,
        )
    assert expected_error in str(exc_info.value)


@pytest.mark.asyncio
async def test_link_vulnerability_to_merge_request(gitlab_client_mock, metadata):
    with patch(
        "duo_workflow_service.tools.security.gitlab_version"
    ) as mock_gitlab_version:
        mock_gitlab_version.get.return_value = (
            "18.5.0"  # Version 18.5 or above should work
        )

        gitlab_client_mock.apost = AsyncMock(
            return_value={
                "data": {
                    "vulnerabilityLinkMergeRequest": {
                        "vulnerability": {
                            "id": "gid://gitlab/Vulnerability/123",
                            "mergeRequests": {
                                "nodes": [
                                    {
                                        "id": "gid://gitlab/MergeRequest/456",
                                        "title": "Fix security vulnerability",
                                    }
                                ]
                            },
                        },
                        "errors": [],
                    }
                }
            }
        )

        tool = LinkVulnerabilityToMergeRequest(metadata=metadata)

        test_input_data = {
            "vulnerability_id": "gid://gitlab/Vulnerability/123",
            "merge_request_id": "gid://gitlab/MergeRequest/456",
        }

        response = await tool.arun(test_input_data)

        expected_response_data = json.dumps(
            {
                "vulnerability": {
                    "id": "gid://gitlab/Vulnerability/123",
                    "mergeRequests": {
                        "nodes": [
                            {
                                "id": "gid://gitlab/MergeRequest/456",
                                "title": "Fix security vulnerability",
                            }
                        ]
                    },
                }
            }
        )
        assert response == expected_response_data

        gitlab_client_mock.apost.assert_called_once()
        call_args = gitlab_client_mock.apost.call_args
        body = json.loads(call_args.kwargs["body"])
        assert body["variables"]["vulnerabilityId"] == "gid://gitlab/Vulnerability/123"
        assert body["variables"]["mergeRequestId"] == "gid://gitlab/MergeRequest/456"


@pytest.mark.asyncio
async def test_link_vulnerability_to_merge_request_with_numeric_ids(
    gitlab_client_mock, metadata
):
    with patch(
        "duo_workflow_service.tools.security.gitlab_version"
    ) as mock_gitlab_version:
        mock_gitlab_version.get.return_value = (
            "18.5.0"  # Version 18.5 or above should work
        )

        gitlab_client_mock.apost = AsyncMock(
            return_value={
                "data": {
                    "vulnerabilityLinkMergeRequest": {
                        "vulnerability": {
                            "id": "gid://gitlab/Vulnerability/123",
                            "mergeRequests": {
                                "nodes": [
                                    {
                                        "id": "gid://gitlab/MergeRequest/456",
                                        "title": "Fix security vulnerability",
                                    }
                                ]
                            },
                        },
                        "errors": [],
                    }
                }
            }
        )

        tool = LinkVulnerabilityToMergeRequest(metadata=metadata)

        test_input_data = {
            "vulnerability_id": "123",  # Numeric ID without GraphQL prefix
            "merge_request_id": "456",  # Numeric ID without GraphQL prefix
        }

        response = await tool.arun(test_input_data)

        # Should automatically add the GraphQL prefixes
        gitlab_client_mock.apost.assert_called_once()
        call_args = gitlab_client_mock.apost.call_args
        body = json.loads(call_args.kwargs["body"])
        assert body["variables"]["vulnerabilityId"] == "gid://gitlab/Vulnerability/123"
        assert body["variables"]["mergeRequestId"] == "gid://gitlab/MergeRequest/456"

        response_data = json.loads(response)
        assert "error" not in response_data
        assert "vulnerability" in response_data


@pytest.mark.asyncio
async def test_link_vulnerability_to_merge_request_with_api_errors(
    gitlab_client_mock, metadata
):
    with patch(
        "duo_workflow_service.tools.security.gitlab_version"
    ) as mock_gitlab_version:
        mock_gitlab_version.get.return_value = (
            "18.5.0"  # Version 18.5 or above should work
        )

        gitlab_client_mock.apost = AsyncMock(
            return_value={
                "data": {
                    "vulnerabilityLinkMergeRequest": {
                        "vulnerability": None,
                        "errors": [
                            "Vulnerability not found",
                            "Merge request not found",
                        ],
                    }
                }
            }
        )

        tool = LinkVulnerabilityToMergeRequest(metadata=metadata)

        test_input_data = {
            "vulnerability_id": "gid://gitlab/Vulnerability/999",
            "merge_request_id": "gid://gitlab/MergeRequest/999",
        }

        with pytest.raises(ToolException) as exc_info:
            await tool.arun(test_input_data)

        assert "Mutation errors:" in str(exc_info.value)
        assert "Vulnerability not found" in str(exc_info.value)
        assert "Merge request not found" in str(exc_info.value)


@pytest.mark.asyncio
async def test_link_vulnerability_to_merge_request_unexpected_response_structure(
    gitlab_client_mock, metadata
):
    """Test handling of unexpected response structure that causes KeyError."""
    with patch(
        "duo_workflow_service.tools.security.gitlab_version"
    ) as mock_gitlab_version:
        mock_gitlab_version.get.return_value = (
            "18.5.0"  # Version 18.5 or above should work
        )

        gitlab_client_mock.apost = AsyncMock(
            return_value={"data": {"unexpectedField": {"someData": "value"}}}
        )
        gitlab_client_mock._process_http_response = lambda identifier, response: (
            response
        )

        tool = LinkVulnerabilityToMergeRequest(metadata=metadata)
        test_input_data = {
            "vulnerability_id": "gid://gitlab/Vulnerability/123",
            "merge_request_id": "gid://gitlab/MergeRequest/456",
        }

        # Now expects KeyError to propagate instead of returning JSON error
        with pytest.raises(KeyError, match="vulnerabilityLinkMergeRequest"):
            await tool.arun(test_input_data)


@pytest.mark.parametrize(
    "input_data,expected_message",
    [
        (
            LinkVulnerabilityToMergeRequestInput(
                vulnerability_id="gid://gitlab/Vulnerability/123",
                merge_request_id="gid://gitlab/MergeRequest/456",
            ),
            "Link vulnerability gid://gitlab/Vulnerability/123 to merge request gid://gitlab/MergeRequest/456",
        ),
        (
            LinkVulnerabilityToMergeRequestInput(
                vulnerability_id="123",
                merge_request_id="456",
            ),
            "Link vulnerability 123 to merge request 456",
        ),
    ],
)
def test_link_vulnerability_to_merge_request_format_display_message(
    input_data, expected_message
):
    tool = LinkVulnerabilityToMergeRequest(metadata={})
    assert tool.format_display_message(input_data) == expected_message


@pytest.mark.asyncio
async def test_link_vulnerability_to_merge_request_version_18_5_works(
    gitlab_client_mock, metadata
):
    """Test that the tool works normally when GitLab version is exactly 18.5."""
    with patch(
        "duo_workflow_service.tools.security.gitlab_version"
    ) as mock_gitlab_version:
        mock_gitlab_version.get.return_value = "18.5.0"

        gitlab_client_mock.apost = AsyncMock(
            return_value={
                "data": {
                    "vulnerabilityLinkMergeRequest": {
                        "vulnerability": {
                            "id": "gid://gitlab/Vulnerability/123",
                            "mergeRequests": {
                                "nodes": [
                                    {
                                        "id": "gid://gitlab/MergeRequest/456",
                                        "title": "Fix security vulnerability",
                                    }
                                ]
                            },
                        },
                        "errors": [],
                    }
                }
            }
        )

        tool = LinkVulnerabilityToMergeRequest(metadata=metadata)
        test_input = {
            "vulnerability_id": "gid://gitlab/Vulnerability/123",
            "merge_request_id": "gid://gitlab/MergeRequest/456",
        }

        response = await tool.arun(test_input)
        response_data = json.loads(response)

        # Should work normally for version 18.5
        assert "error" not in response_data
        assert "vulnerability" in response_data

        # Verify that API call was made
        gitlab_client_mock.apost.assert_called_once()


@pytest.mark.asyncio
async def test_link_vulnerability_to_merge_request_version_18_6_works(
    gitlab_client_mock, metadata
):
    """Test that the tool works normally when GitLab version is 18.6 or greater."""
    with patch(
        "duo_workflow_service.tools.security.gitlab_version"
    ) as mock_gitlab_version:
        mock_gitlab_version.get.return_value = "18.6.0"

        gitlab_client_mock.apost = AsyncMock(
            return_value={
                "data": {
                    "vulnerabilityLinkMergeRequest": {
                        "vulnerability": {
                            "id": "gid://gitlab/Vulnerability/123",
                            "mergeRequests": {
                                "nodes": [
                                    {
                                        "id": "gid://gitlab/MergeRequest/456",
                                        "title": "Fix security vulnerability",
                                    }
                                ]
                            },
                        },
                        "errors": [],
                    }
                }
            }
        )

        tool = LinkVulnerabilityToMergeRequest(metadata=metadata)
        test_input = {
            "vulnerability_id": "gid://gitlab/Vulnerability/123",
            "merge_request_id": "gid://gitlab/MergeRequest/456",
        }

        response = await tool.arun(test_input)
        response_data = json.loads(response)

        # Should work normally for version 18.6
        assert "error" not in response_data
        assert "vulnerability" in response_data

        # Verify that API call was made
        gitlab_client_mock.apost.assert_called_once()


@pytest.mark.asyncio
async def test_link_vulnerability_to_merge_request_version_below_18_5_fails(
    gitlab_client_mock, metadata
):
    """Test that the tool raises ToolException when GitLab version is below 18.5."""
    with patch(
        "duo_workflow_service.tools.security.gitlab_version"
    ) as mock_gitlab_version:
        mock_gitlab_version.get.return_value = "18.4.0"

        tool = LinkVulnerabilityToMergeRequest(metadata=metadata)
        test_input = {
            "vulnerability_id": "gid://gitlab/Vulnerability/123",
            "merge_request_id": "gid://gitlab/MergeRequest/456",
        }

        # Should raise ToolException for version below 18.5
        with pytest.raises(ToolException) as exc_info:
            await tool.arun(test_input)

        assert "This tool is not available" in str(exc_info.value)
        assert "requires GitLab 18.5 or later" in str(exc_info.value)

        # Verify that no API call was made
        gitlab_client_mock.apost.assert_not_called()


@pytest.mark.asyncio
async def test_link_vulnerability_to_merge_request_invalid_version_fails(
    gitlab_client_mock, metadata
):
    """Test that the tool propagates InvalidVersion exception when GitLab version is invalid."""
    with patch(
        "duo_workflow_service.tools.security.gitlab_version"
    ) as mock_gitlab_version:
        mock_gitlab_version.get.return_value = "invalid version"

        tool = LinkVulnerabilityToMergeRequest(metadata=metadata)
        test_input = {
            "vulnerability_id": "gid://gitlab/Vulnerability/123",
            "merge_request_id": "gid://gitlab/MergeRequest/456",
        }

        # Should propagate InvalidVersion exception
        with pytest.raises(InvalidVersion):
            await tool.arun(test_input)

        # Verify that no API call was made
        gitlab_client_mock.apost.assert_not_called()


_OVERSIZED_PROJECT_PATH = "g/" + "p" * MAX_PROJECT_FULL_PATH_LENGTH
_OVERSIZED_ID = "9" * (MAX_GITLAB_GLOBAL_ID_LENGTH + 1)
_TOO_MANY_VULNERABILITY_IDS = [str(i) for i in range(MAX_VULNERABILITY_IDS + 1)]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "tool_class,input_data,expected_error",
    [
        (
            ListVulnerabilities,
            {"project_full_path": _OVERSIZED_PROJECT_PATH},
            "project_full_path",
        ),
        (
            CreateVulnerabilityIssue,
            {
                "project_full_path": _OVERSIZED_PROJECT_PATH,
                "vulnerability_ids": ["1"],
            },
            "project_full_path",
        ),
        (
            CreateVulnerabilityIssue,
            {"project_full_path": "group/../project", "vulnerability_ids": ["1"]},
            "Invalid project path format",
        ),
        (
            CreateVulnerabilityIssue,
            {
                "project_full_path": "namespace/project",
                "vulnerability_ids": _TOO_MANY_VULNERABILITY_IDS,
            },
            "vulnerability_ids",
        ),
        (
            CreateVulnerabilityIssue,
            {
                "project_full_path": "namespace/project",
                "vulnerability_ids": json.dumps(_TOO_MANY_VULNERABILITY_IDS),
            },
            "vulnerability_ids",
        ),
        (
            CreateVulnerabilityIssue,
            {
                "project_full_path": "namespace/project",
                "vulnerability_ids": ["1", _OVERSIZED_ID],
            },
            "vulnerability_ids.1",
        ),
        (
            LinkVulnerabilityToIssue,
            {"issue_id": _OVERSIZED_ID, "vulnerability_ids": ["1"]},
            "issue_id",
        ),
        (
            LinkVulnerabilityToIssue,
            {"issue_id": "1", "vulnerability_ids": _TOO_MANY_VULNERABILITY_IDS},
            "vulnerability_ids",
        ),
        (
            LinkVulnerabilityToIssue,
            {"issue_id": "1", "vulnerability_ids": [_OVERSIZED_ID]},
            "vulnerability_ids.0",
        ),
        (
            LinkVulnerabilityToMergeRequest,
            {"vulnerability_id": _OVERSIZED_ID, "merge_request_id": "1"},
            "vulnerability_id",
        ),
        (
            LinkVulnerabilityToMergeRequest,
            {"vulnerability_id": "1", "merge_request_id": _OVERSIZED_ID},
            "merge_request_id",
        ),
        (
            LinkVulnerabilityToMergeRequest,
            {"vulnerability_id": "1", "merge_request_id": int(_OVERSIZED_ID)},
            "merge_request_id",
        ),
        (
            DismissVulnerability,
            {
                "vulnerability_id": _OVERSIZED_ID,
                "comment": "Not exploitable",
                "dismissal_reason": "FALSE_POSITIVE",
            },
            "vulnerability_id",
        ),
        (
            ConfirmVulnerability,
            {"vulnerability_id": _OVERSIZED_ID},
            "vulnerability_id",
        ),
        (
            RevertToDetectedVulnerability,
            {"vulnerability_id": _OVERSIZED_ID},
            "vulnerability_id",
        ),
    ],
)
async def test_oversized_inputs_rejected_before_api_call(
    gitlab_client_mock, metadata, tool_class, input_data, expected_error
):
    gitlab_client_mock.apost = AsyncMock()
    gitlab_client_mock.aget = AsyncMock()

    with patch("duo_workflow_service.tools.security.gitlab_version") as version:
        version.get.return_value = "18.5.0"
        tool = tool_class(metadata=metadata)

        with pytest.raises(ValidationError, match=expected_error):
            await tool.arun(input_data)

    gitlab_client_mock.apost.assert_not_called()
    gitlab_client_mock.aget.assert_not_called()


@pytest.mark.parametrize(
    "input_class,input_data",
    [
        (
            ListVulnerabilitiesInput,
            {"project_full_path": "g/" + "p" * (MAX_PROJECT_FULL_PATH_LENGTH - 2)},
        ),
        (
            CreateVulnerabilityIssueInput,
            {
                "project_full_path": "namespace/project",
                "vulnerability_ids": [str(i) for i in range(MAX_VULNERABILITY_IDS)],
            },
        ),
        (
            LinkVulnerabilityToIssueInput,
            {
                "issue_id": "9" * MAX_GITLAB_GLOBAL_ID_LENGTH,
                "vulnerability_ids": [str(i) for i in range(MAX_VULNERABILITY_IDS)],
            },
        ),
        (
            LinkVulnerabilityToMergeRequestInput,
            {
                "vulnerability_id": "9" * MAX_GITLAB_GLOBAL_ID_LENGTH,
                "merge_request_id": "9" * MAX_GITLAB_GLOBAL_ID_LENGTH,
            },
        ),
        (
            ConfirmVulnerabilityInput,
            {"vulnerability_id": "9" * MAX_GITLAB_GLOBAL_ID_LENGTH},
        ),
        (
            RevertToDetectedVulnerabilityInput,
            {"vulnerability_id": "9" * MAX_GITLAB_GLOBAL_ID_LENGTH},
        ),
    ],
)
def test_inputs_at_limit_accepted(input_class, input_data):
    input_class(**input_data)


@pytest.mark.parametrize(
    "input_class,field_name,expected_max_length",
    [
        (ListVulnerabilitiesInput, "project_full_path", MAX_PROJECT_FULL_PATH_LENGTH),
        (
            CreateVulnerabilityIssueInput,
            "project_full_path",
            MAX_PROJECT_FULL_PATH_LENGTH,
        ),
        (LinkVulnerabilityToIssueInput, "issue_id", MAX_GITLAB_GLOBAL_ID_LENGTH),
        (
            LinkVulnerabilityToMergeRequestInput,
            "merge_request_id",
            MAX_GITLAB_GLOBAL_ID_LENGTH,
        ),
        (DismissVulnerabilityInput, "vulnerability_id", MAX_GITLAB_GLOBAL_ID_LENGTH),
    ],
)
def test_limits_exposed_in_tool_schema(input_class, field_name, expected_max_length):
    field_schema = input_class.model_json_schema()["properties"][field_name]

    assert field_schema["maxLength"] == expected_max_length
    assert f"Maximum {expected_max_length} characters" in field_schema["description"]


@pytest.mark.parametrize(
    "input_class", [CreateVulnerabilityIssueInput, LinkVulnerabilityToIssueInput]
)
def test_vulnerability_ids_limit_exposed_in_tool_schema(input_class):
    field_schema = input_class.model_json_schema()["properties"]["vulnerability_ids"]

    assert field_schema["maxItems"] == MAX_VULNERABILITY_IDS
    assert field_schema["items"]["maxLength"] == MAX_GITLAB_GLOBAL_ID_LENGTH
    description = field_schema["description"]
    assert f"Up to {MAX_VULNERABILITY_IDS} can be provided" in description


def _group_status(analyzer_type, success, failure=0, stale=0, total=20):
    return {
        "analyzerType": analyzer_type,
        "success": success,
        "failure": failure,
        "stale": stale,
        "totalProjectsCount": total,
    }


def _scan_tool_args(tool_class):
    if tool_class is ListSecurityScanProfiles:
        return {"full_path": "security-scans-demo", "target_type": "group"}
    return {"full_path": "security-scans-demo"}


def _coverage_response(group=None, project=None):
    return {"data": {"group": group, "project": project}}


@pytest.mark.asyncio
@pytest.mark.usefixtures("mock_gitlab_version")
@pytest.mark.parametrize("gl_version", ["19.7.0"])
@pytest.mark.parametrize(
    "full_path,normalized_path",
    [
        ("security-scans-demo", "security-scans-demo"),
        ("/security-scans-demo/", "security-scans-demo"),
    ],
)
async def test_get_security_scan_coverage_group_with_gaps(
    gitlab_client_mock, metadata, full_path, normalized_path
):
    gitlab_client_mock.apost = AsyncMock(
        return_value=_coverage_response(
            group={
                "id": "gid://gitlab/Group/208",
                "name": "Security Scans Demo",
                "fullPath": "security-scans-demo",
                "analyzerStatuses": [
                    _group_status("SAST", 6, failure=3, stale=1),
                    _group_status("SECRET_DETECTION_PIPELINE_BASED", 4),
                    _group_status("SECRET_DETECTION_SECRET_PUSH_PROTECTION", 20),
                    _group_status("SECRET_DETECTION", 20),
                    _group_status("CONTAINER_SCANNING", 1, stale=1),
                    _group_status("DEPENDENCY_SCANNING_POST_PROCESSING", 5),
                    _group_status("SOME_NEW_SCANNER", 1),
                    _group_status("DAST", 0),
                    _group_status("SKILLGUARD", 2, failure=1),
                ],
            }
        )
    )
    tool = GetSecurityScanCoverage(metadata=metadata)

    response = await tool.arun({"full_path": full_path})

    assert json.loads(response) == {
        "target": {
            "type": "group",
            "id": "gid://gitlab/Group/208",
            "name": "Security Scans Demo",
            "full_path": "security-scans-demo",
        },
        "fully_covered": False,
        "scanners": [
            {
                "scan_type": "SAST",
                "name": "SAST",
                "covered_projects": 10,
                "failed_projects": 3,
                "stale_projects": 1,
                "total_projects": 20,
                "projects_without_coverage": 10,
                "percent_covered": 50,
            },
            {
                "scan_type": "SECRET_DETECTION",
                "name": "Secret Detection",
                "covered_projects": 20,
                "failed_projects": 0,
                "stale_projects": 0,
                "total_projects": 20,
                "projects_without_coverage": 0,
                "percent_covered": 100,
            },
            {
                "scan_type": "DEPENDENCY_SCANNING",
                "name": "Dependency Scanning",
                "covered_projects": 0,
                "failed_projects": 0,
                "stale_projects": 0,
                "total_projects": 20,
                "projects_without_coverage": 20,
                "percent_covered": 0,
            },
        ],
        "ai_scanners": [
            {
                "scan_type": "BUSINESS_LOGIC",
                "name": "Business Logic",
                "covered_projects": 0,
                "failed_projects": 0,
                "stale_projects": 0,
                "total_projects": 20,
                "projects_without_coverage": 20,
                "percent_covered": 0,
                "flow_name": "Business Logic Security Scan",
                "flow_enabled": None,
            },
            {
                "scan_type": "SKILL_ANALYZER",
                "name": "Skill Analyzer",
                "covered_projects": 3,
                "failed_projects": 1,
                "stale_projects": 0,
                "total_projects": 20,
                "projects_without_coverage": 17,
                "percent_covered": 15,
                "flow_name": "Skill Analyzer Security Scan",
                "flow_enabled": None,
            },
        ],
        "other_scanners": [
            {
                "scan_type": "SECRET_DETECTION_PIPELINE_BASED",
                "name": "Pipeline secret detection",
                "covered_projects": 4,
                "failed_projects": 0,
                "stale_projects": 0,
                "total_projects": 20,
                "projects_without_coverage": 16,
                "percent_covered": 20,
            },
            {
                "scan_type": "SECRET_DETECTION_SECRET_PUSH_PROTECTION",
                "name": "Secret push protection",
                "covered_projects": 20,
                "failed_projects": 0,
                "stale_projects": 0,
                "total_projects": 20,
                "projects_without_coverage": 0,
                "percent_covered": 100,
            },
            {
                "scan_type": "CONTAINER_SCANNING",
                "name": "Container Scanning",
                "covered_projects": 2,
                "failed_projects": 0,
                "stale_projects": 1,
                "total_projects": 20,
                "projects_without_coverage": 18,
                "percent_covered": 10,
            },
            {
                "scan_type": "SOME_NEW_SCANNER",
                "name": "Some New Scanner",
                "covered_projects": 1,
                "failed_projects": 0,
                "stale_projects": 0,
                "total_projects": 20,
                "projects_without_coverage": 19,
                "percent_covered": 5,
            },
        ],
        "triage": {
            "available": False,
            "reason": "Triage and remediation coverage is unavailable: requires GitLab 19.8 or later.",
        },
    }
    gitlab_client_mock.apost.assert_called_once()
    body = json.loads(gitlab_client_mock.apost.call_args.kwargs["body"])
    assert body["variables"] == {"fullPath": normalized_path}
    assert "analyzerStatuses" in body["query"]


@pytest.mark.asyncio
@pytest.mark.usefixtures("mock_gitlab_version")
@pytest.mark.parametrize("gl_version", ["19.7.0"])
@pytest.mark.parametrize(
    "statuses,percents,fully_covered",
    [
        (
            [
                _group_status("SAST", 20),
                _group_status("SECRET_DETECTION", 18, stale=2),
                _group_status("DEPENDENCY_SCANNING", 19, failure=1),
                _group_status("DAST", 0),
            ],
            [100, 100, 100],
            True,
        ),
        (
            [
                _group_status("SAST", 199, total=200),
                _group_status("SECRET_DETECTION", 200, total=200),
                _group_status("DEPENDENCY_SCANNING", 200, total=200),
            ],
            [99, 100, 100],
            False,
        ),
        ([], [0, 0, 0], False),
    ],
    ids=["fully_covered", "floors_percent", "no_projects"],
)
async def test_get_security_scan_coverage_group_totals(
    gitlab_client_mock, metadata, statuses, percents, fully_covered
):
    gitlab_client_mock.apost = AsyncMock(
        return_value=_coverage_response(
            group={
                "id": "gid://gitlab/Group/208",
                "fullPath": "security-scans-demo",
                "analyzerStatuses": statuses,
            }
        )
    )
    tool = GetSecurityScanCoverage(metadata=metadata)

    result = json.loads(await tool.arun({"full_path": "security-scans-demo"}))

    assert result["fully_covered"] is fully_covered
    assert [s["percent_covered"] for s in result["scanners"]] == percents
    assert result["other_scanners"] == []


@pytest.mark.asyncio
@pytest.mark.usefixtures("mock_gitlab_version")
@pytest.mark.parametrize("gl_version", ["19.7.0"])
@pytest.mark.parametrize(
    "response",
    [
        _coverage_response(
            group={
                "id": "gid://gitlab/Group/1",
                "fullPath": "g",
                "analyzerStatuses": None,
            }
        ),
        _coverage_response(
            project={
                "id": "gid://gitlab/Project/1",
                "fullPath": "g",
                "analyzerStatuses": None,
            }
        ),
    ],
    ids=["group", "project"],
)
async def test_get_security_scan_coverage_unavailable(
    gitlab_client_mock, metadata, response
):
    gitlab_client_mock.apost = AsyncMock(return_value=response)
    tool = GetSecurityScanCoverage(metadata=metadata)

    with pytest.raises(ToolException, match="Scan coverage is unavailable for g"):
        await tool.arun({"full_path": "g"})


@pytest.mark.asyncio
@pytest.mark.usefixtures("mock_gitlab_version")
@pytest.mark.parametrize(
    "gl_version,statuses,expected,expected_other,fully_covered",
    [
        (
            "19.7.0",
            [
                {"analyzerType": "SAST", "status": "SUCCESS"},
                {"analyzerType": "SECRET_DETECTION", "status": "FAILED"},
                {"analyzerType": "DEPENDENCY_SCANNING", "status": "STALE"},
            ],
            [(True, "SUCCESS"), (True, "FAILED"), (True, "STALE")],
            [],
            True,
        ),
        (
            "19.7.0",
            [
                {"analyzerType": "SAST", "status": "SUCCESS"},
                {
                    "analyzerType": "SECRET_DETECTION_PIPELINE_BASED",
                    "status": "NOT_CONFIGURED",
                },
                {"analyzerType": "CONTAINER_SCANNING", "status": "SUCCESS"},
                {"analyzerType": "SECRET_DETECTION", "status": "SUCCESS"},
                {"analyzerType": "DAST", "status": "NOT_CONFIGURED"},
                {"analyzerType": "SAST_IAC", "status": "FAILED"},
                {"analyzerType": "SKILL_ANALYZER", "status": "SUCCESS"},
                {"analyzerType": "BUSINESS_LOGIC", "status": "NOT_CONFIGURED"},
            ],
            [(True, "SUCCESS"), (True, "SUCCESS"), (False, "NOT_CONFIGURED")],
            [
                {
                    "scan_type": "CONTAINER_SCANNING",
                    "name": "Container Scanning",
                    "covered": True,
                    "status": "SUCCESS",
                },
                {
                    "scan_type": "SAST_IAC",
                    "name": "Infrastructure as Code scanning",
                    "covered": True,
                    "status": "FAILED",
                },
            ],
            False,
        ),
    ],
)
async def test_get_security_scan_coverage_project(
    gitlab_client_mock, metadata, statuses, expected, expected_other, fully_covered
):
    gitlab_client_mock.apost = AsyncMock(
        return_value=_coverage_response(
            project={
                "id": "gid://gitlab/Project/1",
                "name": "P",
                "fullPath": "g/p",
                "analyzerStatuses": statuses,
            }
        )
    )
    tool = GetSecurityScanCoverage(metadata=metadata)

    result = json.loads(await tool.arun({"full_path": "g/p"}))

    assert result["target"] == {
        "type": "project",
        "id": "gid://gitlab/Project/1",
        "name": "P",
        "full_path": "g/p",
    }
    assert result["fully_covered"] is fully_covered
    assert [s["scan_type"] for s in result["scanners"]] == [
        "SAST",
        "SECRET_DETECTION",
        "DEPENDENCY_SCANNING",
    ]
    assert [(s["covered"], s["status"]) for s in result["scanners"]] == expected
    assert result["other_scanners"] == expected_other
    assert [(s["scan_type"], s["name"]) for s in result["ai_scanners"]] == [
        ("BUSINESS_LOGIC", "Business Logic"),
        ("SKILL_ANALYZER", "Skill Analyzer"),
    ]


def _flow_status(trigger_type, flow_status, flow_name=None):
    return {
        "triggerType": trigger_type,
        "flowStatus": flow_status,
        "flowName": flow_name,
    }


_READY_FLOW_STATUSES = [
    _flow_status("SAST_FALSE_POSITIVE", "AVAILABLE", "SAST false positive detection"),
    _flow_status("VULNERABILITY_ENRICHMENT", "NOT_APPLICABLE"),
]
_EXPECTED_READY_FLOW_STATUSES = [
    {
        "trigger_type": "SAST_FALSE_POSITIVE",
        "flow_status": "AVAILABLE",
        "flow_name": "SAST false positive detection",
    },
    {
        "trigger_type": "VULNERABILITY_ENRICHMENT",
        "flow_status": "NOT_APPLICABLE",
        "flow_name": None,
    },
]


@pytest.mark.asyncio
@pytest.mark.usefixtures("mock_gitlab_version")
@pytest.mark.parametrize("gl_version", ["19.8.0"])
@pytest.mark.parametrize(
    "coverage,triage_data,expected_triage",
    [
        (
            _coverage_response(
                group={
                    "id": "gid://gitlab/Group/208",
                    "fullPath": "g",
                    "analyzerStatuses": [_group_status("BUSINESS_LOGIC", 5)],
                }
            ),
            {
                "group": {
                    "triageAndRemediationCoverageCounters": {
                        "enabledCount": 3,
                        "notEnabledCount": 15,
                        "needsAttentionCount": 2,
                        "flowMissingCount": 1,
                    },
                    "triageAndRemediationFlowStatuses": _READY_FLOW_STATUSES,
                }
            },
            {
                "available": True,
                "enabled_count": 3,
                "not_enabled_count": 15,
                "needs_attention_count": 2,
                "flow_missing_count": 1,
                "flow_statuses": _EXPECTED_READY_FLOW_STATUSES,
                "flows_ready": True,
            },
        ),
        (
            _coverage_response(
                project={
                    "id": "gid://gitlab/Project/1",
                    "fullPath": "g",
                    "analyzerStatuses": [
                        {"analyzerType": "SKILLGUARD", "status": "SUCCESS"}
                    ],
                }
            ),
            {
                "project": {
                    "triageAndRemediationCoverage": {
                        "capabilities": [
                            {
                                "triggerType": "SAST_FALSE_POSITIVE",
                                "enabled": True,
                                "runMode": "AUTO",
                                "flowStatus": "FLOW_NOT_ENABLED",
                            },
                            {
                                "triggerType": "SECRET_DETECTION_FALSE_POSITIVE",
                                "enabled": False,
                                "runMode": None,
                                "flowStatus": "AVAILABLE",
                            },
                        ]
                    },
                    "group": {
                        "triageAndRemediationFlowStatuses": [
                            _flow_status("SAST_FALSE_POSITIVE", "FLOW_NOT_ENABLED"),
                            _flow_status(
                                "SECRET_DETECTION_FALSE_POSITIVE", "AVAILABLE"
                            ),
                        ]
                    },
                }
            },
            {
                "available": True,
                "capabilities": [
                    {
                        "trigger_type": "SAST_FALSE_POSITIVE",
                        "enabled": True,
                        "run_mode": "AUTO",
                        "flow_status": "FLOW_NOT_ENABLED",
                    },
                    {
                        "trigger_type": "SECRET_DETECTION_FALSE_POSITIVE",
                        "enabled": False,
                        "run_mode": None,
                        "flow_status": "AVAILABLE",
                    },
                ],
                "flow_statuses": [
                    {
                        "trigger_type": "SAST_FALSE_POSITIVE",
                        "flow_status": "FLOW_NOT_ENABLED",
                        "flow_name": None,
                    },
                    {
                        "trigger_type": "SECRET_DETECTION_FALSE_POSITIVE",
                        "flow_status": "AVAILABLE",
                        "flow_name": None,
                    },
                ],
                "flows_ready": False,
            },
        ),
        (
            _coverage_response(
                group={
                    "id": "gid://gitlab/Group/208",
                    "fullPath": "g",
                    "analyzerStatuses": [],
                }
            ),
            {
                "group": {
                    "triageAndRemediationCoverageCounters": {
                        "enabledCount": 0,
                        "notEnabledCount": 0,
                        "needsAttentionCount": 0,
                        "flowMissingCount": 0,
                    },
                    "triageAndRemediationFlowStatuses": [],
                }
            },
            {
                "available": True,
                "enabled_count": 0,
                "not_enabled_count": 0,
                "needs_attention_count": 0,
                "flow_missing_count": 0,
                "flow_statuses": [],
                "flows_ready": False,
            },
        ),
    ],
    ids=["group", "project", "no_flow_statuses"],
)
async def test_get_security_scan_coverage_triage(
    gitlab_client_mock, metadata, coverage, triage_data, expected_triage
):
    gitlab_client_mock.apost = AsyncMock(
        side_effect=[coverage, {"data": {}}, {"data": triage_data}]
    )
    tool = GetSecurityScanCoverage(metadata=metadata)

    result = json.loads(await tool.arun({"full_path": "g"}))

    assert result["triage"] == expected_triage
    body = json.loads(gitlab_client_mock.apost.call_args_list[2].kwargs["body"])
    query = (
        _GET_GROUP_TRIAGE_COVERAGE_QUERY
        if result["target"]["type"] == "group"
        else _GET_PROJECT_TRIAGE_COVERAGE_QUERY
    )
    assert body == {"query": query, "variables": {"fullPath": "g"}}


@pytest.mark.asyncio
@pytest.mark.usefixtures("mock_gitlab_version")
@pytest.mark.parametrize(
    "gl_version,target_type,triage_response,reason",
    [
        (
            "19.8.0",
            "group",
            {
                "data": {"group": None},
                "errors": [
                    {
                        "message": "Field 'triageAndRemediationFlowStatuses' doesn't exist"
                    }
                ],
            },
            "Field 'triageAndRemediationFlowStatuses' doesn't exist",
        ),
        (
            "19.8.0",
            "group",
            {
                "data": {
                    "group": {
                        "triageAndRemediationCoverageCounters": None,
                        "triageAndRemediationFlowStatuses": _READY_FLOW_STATUSES,
                    }
                }
            },
            "not available for this group",
        ),
        (
            "19.8.0",
            "group",
            GitLabHttpResponse(status_code=500, body="Internal Server Error"),
            "the request failed",
        ),
        (
            "19.8.0",
            "project",
            {
                "data": {
                    "project": {
                        "triageAndRemediationCoverage": {"capabilities": []},
                        "group": None,
                    }
                }
            },
            "not available for this project",
        ),
        ("19.8.0", "group", "not json", "an unexpected error occurred"),
        (
            "19.8.0",
            "group",
            {
                "data": {
                    "group": {
                        "triageAndRemediationCoverageCounters": {"enabledCount": 3},
                        "triageAndRemediationFlowStatuses": [],
                    }
                }
            },
            "an unexpected error occurred",
        ),
        (
            "19.8.0",
            "group",
            httpx.ConnectError("connection refused"),
            "an unexpected error occurred",
        ),
    ],
    ids=[
        "graphql_errors",
        "null_fields",
        "http_error",
        "project_without_group",
        "non_json_body",
        "partial_counters",
        "request_raises",
    ],
)
async def test_get_security_scan_coverage_triage_unavailable(
    gitlab_client_mock, metadata, target_type, triage_response, reason
):
    coverage = _coverage_response(
        **{
            target_type: {
                "id": "gid://gitlab/Group/208",
                "fullPath": "g",
                "analyzerStatuses": [
                    {**_group_status("SAST", 20), "status": "SUCCESS"}
                ],
            }
        }
    )
    gitlab_client_mock.apost = AsyncMock(
        side_effect=[coverage, {"data": {}}, triage_response]
    )
    tool = GetSecurityScanCoverage(metadata=metadata)

    result = json.loads(await tool.arun({"full_path": "g"}))

    assert result["triage"]["available"] is False
    assert reason in result["triage"]["reason"]
    assert result["target"]["type"] == target_type
    assert result["scanners"][0]["scan_type"] == "SAST"
    assert gitlab_client_mock.apost.call_count == 3


@pytest.mark.asyncio
@pytest.mark.usefixtures("mock_gitlab_version")
@pytest.mark.parametrize(
    "gl_version,target_type,flows_response,expected",
    [
        (
            "19.8.0",
            "group",
            {
                "data": {
                    "group": {
                        "duoWorkflowStatusCheck": {
                            "foundationalFlowsEnabled": True,
                            "enabledFoundationalFlows": ["bl_security/experimental"],
                        }
                    }
                }
            },
            [True, False],
        ),
        (
            "19.8.0",
            "project",
            {
                "data": {
                    "project": {
                        "duoWorkflowStatusCheck": {
                            "foundationalFlowsEnabled": True,
                            "enabledFoundationalFlows": ["skillguard_scan/v1"],
                        }
                    }
                }
            },
            [False, True],
        ),
        (
            "19.8.0",
            "group",
            {
                "data": {
                    "group": {
                        "duoWorkflowStatusCheck": {
                            "foundationalFlowsEnabled": False,
                            "enabledFoundationalFlows": [
                                "bl_security/experimental",
                                "skillguard_scan/v1",
                            ],
                        }
                    }
                }
            },
            [False, False],
        ),
        (
            "19.8.0",
            "group",
            {
                "data": {"group": None},
                "errors": [{"message": "Field 'duoWorkflowStatusCheck' doesn't exist"}],
            },
            [None, None],
        ),
        (
            "19.8.0",
            "group",
            {"data": {"group": {"duoWorkflowStatusCheck": None}}},
            [None, None],
        ),
        (
            "19.8.0",
            "group",
            GitLabHttpResponse(status_code=500, body="Internal Server Error"),
            [None, None],
        ),
        (
            "19.8.0",
            "project",
            {
                "data": {
                    "project": {
                        "duoWorkflowStatusCheck": {
                            "foundationalFlowsEnabled": None,
                            "enabledFoundationalFlows": ["skillguard_scan/v1"],
                        }
                    }
                }
            },
            [None, None],
        ),
        (
            "19.8.0",
            "group",
            {
                "data": {
                    "group": {
                        "duoWorkflowStatusCheck": {
                            "foundationalFlowsEnabled": True,
                            "enabledFoundationalFlows": None,
                        }
                    }
                }
            },
            [False, False],
        ),
        (
            "19.8.0",
            "project",
            {
                "data": {
                    "project": {
                        "duoWorkflowStatusCheck": {
                            "foundationalFlowsEnabled": True,
                            "enabledFoundationalFlows": ["skill_analyzer/v1"],
                        }
                    }
                }
            },
            [False, True],
        ),
        ("19.8.0", "group", "not json", [None, None]),
        ("19.8.0", "group", httpx.ConnectError("connection refused"), [None, None]),
    ],
    ids=[
        "group_business_logic_enabled",
        "project_skillguard_enabled",
        "foundational_flows_disabled",
        "graphql_errors",
        "null_status",
        "http_error",
        "null_flows_enabled",
        "null_enabled_flows",
        "renamed_skill_analyzer_flow",
        "non_json_body",
        "connection_error",
    ],
)
async def test_get_security_scan_coverage_ai_scanner_flows(
    gitlab_client_mock, metadata, target_type, flows_response, expected
):
    coverage = _coverage_response(
        **{
            target_type: {
                "id": "gid://gitlab/Group/208",
                "fullPath": "g",
                "analyzerStatuses": [],
            }
        }
    )
    gitlab_client_mock.apost = AsyncMock(
        side_effect=[coverage, flows_response, {"data": {}}]
    )
    tool = GetSecurityScanCoverage(metadata=metadata)

    result = json.loads(await tool.arun({"full_path": "g"}))

    assert [(s["flow_name"], s["flow_enabled"]) for s in result["ai_scanners"]] == list(
        zip(["Business Logic Security Scan", "Skill Analyzer Security Scan"], expected)
    )
    body = json.loads(gitlab_client_mock.apost.call_args_list[1].kwargs["body"])
    assert body == {
        "query": (
            _GET_GROUP_FOUNDATIONAL_FLOWS_QUERY
            if target_type == "group"
            else _GET_PROJECT_FOUNDATIONAL_FLOWS_QUERY
        ),
        "variables": {"fullPath": "g"},
    }


@pytest.mark.asyncio
@pytest.mark.usefixtures("mock_gitlab_version")
@pytest.mark.parametrize("gl_version", ["19.7.0"])
async def test_get_security_scan_coverage_before_19_8_skips_flows_and_triage(
    gitlab_client_mock, metadata
):
    coverage = _coverage_response(
        group={
            "id": "gid://gitlab/Group/208",
            "fullPath": "g",
            "analyzerStatuses": [],
        }
    )
    gitlab_client_mock.apost = AsyncMock(return_value=coverage)
    tool = GetSecurityScanCoverage(metadata=metadata)

    result = json.loads(await tool.arun({"full_path": "g"}))

    assert [s["flow_enabled"] for s in result["ai_scanners"]] == [None, None]
    assert result["triage"]["available"] is False
    assert "requires GitLab 19.8 or later" in result["triage"]["reason"]
    gitlab_client_mock.apost.assert_called_once()


def _profiles_group(profiles):
    return {
        "fullPath": "security-scans-demo",
        "availableSecurityScanProfiles": profiles,
    }


@pytest.mark.asyncio
@pytest.mark.usefixtures("mock_gitlab_version")
@pytest.mark.parametrize("gl_version", ["19.7.0"])
@pytest.mark.parametrize(
    "tool_class,response,empty_key",
    [
        (
            ListSecurityScanProfiles,
            {"data": {"group": _profiles_group([])}},
            "profiles",
        ),
        (
            GetSecurityScanCoverage,
            _coverage_response(
                group={
                    "id": "gid://gitlab/Group/1",
                    "fullPath": "security-scans-demo",
                    "analyzerStatuses": [_group_status("SAST", 1)],
                }
            ),
            "other_scanners",
        ),
    ],
    ids=["list_profiles", "coverage"],
)
async def test_security_scan_tools_empty_result_skips_tier_check(
    gitlab_client_mock, metadata, tool_class, response, empty_key
):
    gitlab_client_mock.apost = AsyncMock(return_value=response)
    tool = tool_class(
        metadata={
            **metadata,
            "project": {"web_url": "https://gitlab.com/group/session-project"},
        }
    )

    with patch(
        "duo_workflow_service.tools.tier_access_checker.supports_licensed_feature_availability",
        return_value=True,
    ):
        result = json.loads(await tool.arun(_scan_tool_args(tool_class)))

    assert result[empty_key] == []
    gitlab_client_mock.apost.assert_called_once()


@pytest.mark.asyncio
@pytest.mark.usefixtures("mock_gitlab_version")
@pytest.mark.parametrize("gl_version", ["19.7.0"])
@pytest.mark.parametrize(
    "full_path,target_type,normalized_path",
    [
        ("security-scans-demo/sub", "group", "security-scans-demo/sub"),
        ("/security-scans-demo/sub/", "group", "security-scans-demo/sub"),
        (
            "security-scans-demo/sub/project",
            "project",
            "security-scans-demo/sub/project",
        ),
    ],
)
async def test_list_security_scan_profiles(
    gitlab_client_mock, metadata, full_path, target_type, normalized_path
):
    group = _profiles_group(
        [
            {
                "id": "gid://gitlab/Security::ScanProfile/sast",
                "name": "SAST default",
                "description": "Default SAST",
                "scanType": "SAST",
                "gitlabRecommended": True,
            },
            {
                "id": "gid://gitlab/Security::ScanProfile/12",
                "name": "Strict secrets",
                "description": None,
                "scanType": "SECRET_DETECTION",
                "gitlabRecommended": False,
            },
            {
                "id": "gid://gitlab/Security::ScanProfile/skillguard",
                "name": "Skill Analyzer",
                "description": None,
                "scanType": "SKILLGUARD",
                "gitlabRecommended": None,
            },
            {
                "id": "gid://gitlab/Security::ScanProfile/triage_and_remediation_standard",
                "name": "Triage",
                "description": "Triage",
                "scanType": "TRIAGE_AND_REMEDIATION",
                "gitlabRecommended": True,
            },
            {
                "id": "gid://gitlab/Security::ScanProfile/dependency_scanning_post_processing",
                "name": "Dependency Scanning post-processing",
                "description": None,
                "scanType": "DEPENDENCY_SCANNING_POST_PROCESSING",
                "gitlabRecommended": True,
            },
        ]
    )
    data = {"group": group} if target_type == "group" else {"project": {"group": group}}
    gitlab_client_mock.apost = AsyncMock(return_value={"data": data})
    tool = ListSecurityScanProfiles(metadata=metadata)

    response = await tool.arun({"full_path": full_path, "target_type": target_type})

    assert json.loads(response) == {
        "profiles": [
            {
                "id": "gid://gitlab/Security::ScanProfile/sast",
                "name": "SAST default",
                "scan_type": "SAST",
                "gitlab_recommended": True,
                "description": "Default SAST",
            },
            {
                "id": "gid://gitlab/Security::ScanProfile/12",
                "name": "Strict secrets",
                "scan_type": "SECRET_DETECTION",
                "gitlab_recommended": False,
                "description": None,
            },
            {
                "id": "gid://gitlab/Security::ScanProfile/skillguard",
                "name": "Skill Analyzer",
                "scan_type": "SKILL_ANALYZER",
                "gitlab_recommended": False,
                "description": None,
            },
            {
                "id": "gid://gitlab/Security::ScanProfile/triage_and_remediation_standard",
                "name": "Triage",
                "scan_type": "TRIAGE_AND_REMEDIATION",
                "gitlab_recommended": True,
                "description": "Triage",
            },
        ]
    }
    gitlab_client_mock.apost.assert_called_once()
    body = json.loads(gitlab_client_mock.apost.call_args.kwargs["body"])
    assert body["variables"] == {"fullPath": normalized_path}
    assert body["query"].split("{", 1)[1].lstrip().startswith(f"{target_type}(")


@pytest.mark.asyncio
@pytest.mark.usefixtures("mock_gitlab_version")
@pytest.mark.parametrize("gl_version", ["19.7.0"])
@pytest.mark.parametrize(
    "target_type,data",
    [
        ("group", {"group": None}),
        ("project", {"project": None}),
        ("project", {"project": {"group": None}}),
    ],
    ids=["group_missing", "project_missing", "project_without_group"],
)
async def test_list_security_scan_profiles_not_found(
    gitlab_client_mock, metadata, target_type, data
):
    gitlab_client_mock.apost = AsyncMock(return_value={"data": data})
    tool = ListSecurityScanProfiles(metadata=metadata)

    with pytest.raises(
        ToolException,
        match=f"No group found for {target_type} g/p, or you do not have access to it.",
    ):
        await tool.arun({"full_path": "g/p", "target_type": target_type})


@pytest.mark.asyncio
@pytest.mark.usefixtures("mock_gitlab_version")
@pytest.mark.parametrize("gl_version", ["19.7.0"])
async def test_list_security_scan_profiles_without_profile_access(
    gitlab_client_mock, metadata
):
    gitlab_client_mock.apost = AsyncMock(
        return_value={"data": {"group": _profiles_group(None)}}
    )
    tool = ListSecurityScanProfiles(metadata=metadata)

    with pytest.raises(
        ToolException,
        match="You do not have access to the security scan profiles of security-scans-demo.",
    ):
        await tool.arun({"full_path": "security-scans-demo", "target_type": "group"})


@pytest.mark.parametrize("target_type", [None, "namespace"])
def test_list_security_scan_profiles_input_rejects_invalid_target_type(target_type):
    with pytest.raises(ValidationError):
        ListSecurityScanProfilesInput(full_path="g", target_type=target_type)


@pytest.mark.asyncio
@pytest.mark.usefixtures("mock_gitlab_version")
@pytest.mark.parametrize("gl_version", ["19.7.0"])
async def test_get_security_scan_coverage_not_found(gitlab_client_mock, metadata):
    gitlab_client_mock.apost = AsyncMock(return_value=_coverage_response())
    tool = GetSecurityScanCoverage(metadata=metadata)

    with pytest.raises(
        ToolException,
        match="No group or project found at missing/project, or you do not have access to it.",
    ):
        await tool.arun({"full_path": "missing/project"})


@pytest.mark.asyncio
@pytest.mark.usefixtures("mock_gitlab_version")
@pytest.mark.parametrize("gl_version", ["19.7.0"])
@pytest.mark.parametrize(
    "tool_class", [GetSecurityScanCoverage, ListSecurityScanProfiles]
)
async def test_security_scan_tools_graphql_errors(
    gitlab_client_mock, metadata, tool_class
):
    gitlab_client_mock.apost = AsyncMock(
        return_value={
            "data": {"group": None, "project": None},
            "errors": [
                {"message": "Insufficient scope"},
                {"message": "Field is not accessible"},
            ],
        }
    )
    tool = tool_class(metadata=metadata)

    with pytest.raises(
        ToolException,
        match="GraphQL errors: Insufficient scope; Field is not accessible",
    ):
        await tool.arun(_scan_tool_args(tool_class))


@pytest.mark.asyncio
@pytest.mark.usefixtures("mock_gitlab_version")
@pytest.mark.parametrize("gl_version", ["19.7.0"])
@pytest.mark.parametrize(
    "tool_class", [GetSecurityScanCoverage, ListSecurityScanProfiles]
)
async def test_security_scan_tools_http_error(gitlab_client_mock, metadata, tool_class):
    gitlab_client_mock.apost = AsyncMock(
        return_value=GitLabHttpResponse(status_code=500, body="Internal Server Error")
    )
    tool = tool_class(metadata=metadata)

    with pytest.raises(ToolException, match="HTTP 500: Internal Server Error"):
        await tool.arun(_scan_tool_args(tool_class))


@pytest.mark.parametrize(
    "full_path",
    ["https://gitlab.com/my-group", "my-group/../other", "/", ""],
)
def test_security_scan_full_path_input_rejects_invalid_paths(full_path):
    with pytest.raises(ValidationError):
        SecurityScanFullPathInput(full_path=full_path)


@pytest.mark.asyncio
@pytest.mark.usefixtures("mock_gitlab_version")
@pytest.mark.parametrize("gl_version", ["19.6.9"])
@pytest.mark.parametrize(
    "tool_class", [GetSecurityScanCoverage, ListSecurityScanProfiles]
)
async def test_security_scan_tools_version_gate(
    gitlab_client_mock, metadata, tool_class
):
    gitlab_client_mock.apost = AsyncMock()
    tool = tool_class(metadata=metadata)

    with pytest.raises(ToolException, match="requires GitLab 19.7 or later"):
        await tool.arun(_scan_tool_args(tool_class))

    gitlab_client_mock.apost.assert_not_called()


@pytest.mark.parametrize(
    "tool_class,expected",
    [
        (GetSecurityScanCoverage, "Get security scan coverage for g/p"),
        (ListSecurityScanProfiles, "List security scan profiles for g/p"),
    ],
)
def test_security_scan_tools_format_display_message(tool_class, expected):
    tool = tool_class(metadata={})

    assert (
        tool.format_display_message(SecurityScanFullPathInput(full_path="g/p"))
        == expected
    )
