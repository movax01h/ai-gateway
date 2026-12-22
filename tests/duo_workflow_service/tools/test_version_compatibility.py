"""Tests for version compatibility utilities."""

from unittest.mock import patch

import pytest
from packaging.version import Version

from duo_workflow_service.tools.version_compatibility import (
    AGENT_PLAN_READINESS_VERSION,
    AGENT_PLAN_WIDGET_VERSION,
    BASE_DISCUSSION_ID_FIELD_VERSION,
    CHAT_TOOL_CALL_LIMITS_VERSION,
    CREATE_DISCUSSION_AI_WORKFLOWS_SCOPE_VERSION,
    DEFAULT_FALLBACK_VERSION,
    DEVELOPMENT_WIDGET_VERSION,
    GLQL_SCHEMA_ENDPOINT_VERSION,
    GROUP_LEVEL_CUSTOM_INSTRUCTIONS_VERSION,
    HIERARCHY_WIDGET_VERSION,
    LICENSED_FEATURE_AVAILABILITY_VERSION,
    NOTE_RESOLVABLE_AND_RESOLVED_FIELDS_VERSION,
    SECURITY_SCAN_COVERAGE_TOOLS_VERSION,
    SECURITY_SCAN_PROFILE_ATTACH_MODES_VERSION,
    SECURITY_TRIAGE_COVERAGE_VERSION,
    VULNERABILITY_TRACKED_REF_VERSION,
    get_gitlab_version,
    strips_client_mcp_trust,
    supports_agent_plan_readiness,
    supports_agent_plan_widget,
    supports_ascp_security_boundary,
    supports_chat_tool_call_limits,
    supports_create_discussion_mutation,
    supports_development_widget,
    supports_discussion_id_field,
    supports_glql_schema_endpoint,
    supports_group_level_custom_instructions,
    supports_hierarchy_widget,
    supports_labels_by_name,
    supports_licensed_feature_availability,
    supports_note_resolved_and_resolvable_fields,
    supports_project_vulnerabilities_rest_scope,
    supports_security_scan_coverage_tools,
    supports_security_scan_profile_attach_modes,
    supports_security_triage_coverage,
    supports_tool_access_policies_field,
    supports_vulnerability_tracked_ref,
)


class TestGetGitLabVersion:
    """Tests for get_gitlab_version function."""

    @patch("duo_workflow_service.tools.version_compatibility.gitlab_version")
    def test_get_gitlab_version_with_valid_version(self, mock_gitlab_version):
        """Test getting GitLab version when valid version is available."""
        mock_gitlab_version.get.return_value = "18.7.0"

        result = get_gitlab_version()

        assert result == Version("18.7.0")
        mock_gitlab_version.get.assert_called_once()

    @patch("duo_workflow_service.tools.version_compatibility.gitlab_version")
    def test_get_gitlab_version_with_patch_version(self, mock_gitlab_version):
        """Test getting GitLab version with patch version."""
        mock_gitlab_version.get.return_value = "18.7.1"

        result = get_gitlab_version()

        assert result == Version("18.7.1")

    @patch("duo_workflow_service.tools.version_compatibility.gitlab_version")
    def test_get_gitlab_version_with_older_version(self, mock_gitlab_version):
        """Test getting GitLab version with older version."""
        mock_gitlab_version.get.return_value = "18.6.0"

        result = get_gitlab_version()

        assert result == Version("18.6.0")

    @patch("duo_workflow_service.tools.version_compatibility.gitlab_version")
    def test_get_gitlab_version_when_none(self, mock_gitlab_version):
        """Test fallback when version is None."""
        mock_gitlab_version.get.return_value = None

        result = get_gitlab_version()

        assert result == DEFAULT_FALLBACK_VERSION
        mock_gitlab_version.get.assert_called_once()

    @patch("duo_workflow_service.tools.version_compatibility.gitlab_version")
    def test_get_gitlab_version_with_invalid_version(self, mock_gitlab_version):
        """Test fallback when version string is invalid."""
        mock_gitlab_version.get.return_value = "invalid-version"

        result = get_gitlab_version()

        assert result == DEFAULT_FALLBACK_VERSION

    @pytest.mark.parametrize(
        "reported,parsed",
        [
            # A GDK reports a sha suffix PEP 440 cannot read; the leading
            # X.Y.Z still can be.
            ("19.3.0-pre-g1234abcd", "19.3.0"),
            ("19.3-custom build", "19.3"),
        ],
    )
    @patch("duo_workflow_service.tools.version_compatibility.gitlab_version")
    def test_get_gitlab_version_salvages_a_numeric_prefix(
        self, mock_gitlab_version, reported, parsed
    ):
        """A non-PEP 440 string with a leading X.Y(.Z) parses to that prefix."""
        mock_gitlab_version.get.return_value = reported

        assert get_gitlab_version() == Version(parsed)

    @patch("duo_workflow_service.tools.version_compatibility.gitlab_version")
    def test_get_gitlab_version_with_type_error(self, mock_gitlab_version):
        """Test fallback when TypeError is raised."""
        mock_gitlab_version.get.side_effect = TypeError("Invalid type")

        result = get_gitlab_version()

        assert result == DEFAULT_FALLBACK_VERSION


class TestVersionCompatibilityFunctions:
    """Tests for version compatibility functions."""

    @patch("duo_workflow_service.tools.version_compatibility.get_gitlab_version")
    @pytest.mark.parametrize(
        "compatibility_func,gitlab_version,expected_result",
        [
            # supports_discussion_id_field (threshold: 18.9.0)
            (supports_discussion_id_field, "18.9.0", True),
            (supports_discussion_id_field, "18.10.0", True),
            (supports_discussion_id_field, "18.9.1", True),
            (supports_discussion_id_field, "18.8.0", False),
            # supports_note_resolved_and_resolvable_fields (threshold: 18.9.0)
            (supports_note_resolved_and_resolvable_fields, "18.9.0", True),
            (supports_note_resolved_and_resolvable_fields, "18.10.0", True),
            (supports_note_resolved_and_resolvable_fields, "18.9.1", True),
            (supports_note_resolved_and_resolvable_fields, "18.8.0", False),
            # supports_development_widget (threshold: 18.9.0)
            (supports_development_widget, "18.9.0", True),
            (supports_development_widget, "18.10.0", True),
            (supports_development_widget, "18.9.1", True),
            (supports_development_widget, "18.8.0", False),
            # supports_hierarchy_widget (threshold: 18.7.0)
            (supports_hierarchy_widget, "18.7.0", True),
            (supports_hierarchy_widget, "18.8.0", True),
            (supports_hierarchy_widget, "18.7.1", True),
            (supports_hierarchy_widget, "18.6.0", False),
            (supports_hierarchy_widget, "17.0.0", False),
            (supports_hierarchy_widget, "18.6.9", False),
            # supports_licensed_feature_availability (threshold: 18.11.0)
            (supports_licensed_feature_availability, "18.11.0", True),
            (supports_licensed_feature_availability, "19.0.0", True),
            (supports_licensed_feature_availability, "18.10.0", False),
            # supports_vulnerability_tracked_ref (threshold: 19.5.0)
            (supports_vulnerability_tracked_ref, "19.5.0", True),
            (supports_vulnerability_tracked_ref, "19.5.1", True),
            (supports_vulnerability_tracked_ref, "20.0.0", True),
            # Two components pad to (19, 5, 0), meeting the floor exactly.
            (supports_vulnerability_tracked_ref, "19.5", True),
            (supports_vulnerability_tracked_ref, "19.4.0", False),
            (supports_vulnerability_tracked_ref, "19.4.9", False),
            (supports_vulnerability_tracked_ref, "18.10.0", False),
            (supports_vulnerability_tracked_ref, "18.6.0", False),
            # supports_ascp_security_boundary (threshold: 19.5.0)
            (supports_ascp_security_boundary, "19.5.0", True),
            (supports_ascp_security_boundary, "19.4.1", False),
            (supports_ascp_security_boundary, "18.6.0", False),
            # supports_security_scan_coverage_tools (threshold: 19.7.0)
            (supports_security_scan_coverage_tools, "19.7.0", True),
            (supports_security_scan_coverage_tools, "19.7", True),
            (supports_security_scan_coverage_tools, "20.0.0", True),
            (supports_security_scan_coverage_tools, "19.6.9", False),
            # supports_security_triage_coverage (threshold: 19.8.0)
            (supports_security_triage_coverage, "19.8.0", True),
            (supports_security_triage_coverage, "19.8.0-pre", True),
            (supports_security_triage_coverage, "19.7.9", False),
            # supports_project_vulnerabilities_rest_scope (threshold: 19.0.0)
            (supports_project_vulnerabilities_rest_scope, "19.0.0", True),
            (supports_project_vulnerabilities_rest_scope, "19.1.0", True),
            (supports_project_vulnerabilities_rest_scope, "18.11.0", False),
            # supports_group_level_custom_instructions (threshold: 19.0.0)
            (supports_group_level_custom_instructions, "19.0.0", True),
            (supports_group_level_custom_instructions, "19.1.0", True),
            (supports_group_level_custom_instructions, "20.0.0", True),
            (supports_group_level_custom_instructions, "18.11.0", False),
            (supports_group_level_custom_instructions, "18.0.0", False),
            # supports_agent_plan_widget (threshold: 19.0.0)
            (supports_agent_plan_widget, "19.0.0", True),
            (supports_agent_plan_widget, "19.1.0", True),
            (supports_agent_plan_widget, "19.0.1", True),
            (supports_agent_plan_widget, "18.11.0", False),
            (supports_agent_plan_widget, "18.6.0", False),
            # supports_agent_plan_readiness (threshold: 19.4.0)
            (supports_agent_plan_readiness, "19.4.0", True),
            (supports_agent_plan_readiness, "19.5.0", True),
            (supports_agent_plan_readiness, "19.4.1", True),
            (supports_agent_plan_readiness, "19.3.0", False),
            (supports_agent_plan_readiness, "19.0.0", False),
            # supports_glql_schema_endpoint (threshold: 19.3.0)
            (supports_glql_schema_endpoint, "19.3.0", True),
            (supports_glql_schema_endpoint, "19.3.1", True),
            (supports_glql_schema_endpoint, "19.4.0", True),
            # Two components pad to (19, 3, 0), meeting the floor exactly.
            (supports_glql_schema_endpoint, "19.3", True),
            (supports_glql_schema_endpoint, "19.2.0", False),
            (supports_glql_schema_endpoint, "19.2.9", False),
            (supports_glql_schema_endpoint, "18.6.0", False),
            # supports_security_scan_profile_attach_modes (threshold: 19.6.0)
            (supports_security_scan_profile_attach_modes, "19.6.0", True),
            (supports_security_scan_profile_attach_modes, "19.6", True),
            (supports_security_scan_profile_attach_modes, "20.0.0", True),
            (supports_security_scan_profile_attach_modes, "19.5.9", False),
            # supports_tool_access_policies_field (threshold: 19.6.0)
            (supports_tool_access_policies_field, "19.6.0", True),
            # A GDK or GitLab.com pre-release build already serves the field.
            (supports_tool_access_policies_field, "19.6.0-pre", True),
            (supports_tool_access_policies_field, "19.5.9", False),
            (supports_tool_access_policies_field, "18.6.0", False),
        ],
    )
    def test_version_compatibility(
        self, mock_get_version, compatibility_func, gitlab_version, expected_result
    ):
        """Test version compatibility functions with various versions."""
        mock_get_version.return_value = Version(gitlab_version)
        assert compatibility_func() is expected_result

    @pytest.mark.parametrize(
        "reported,expected",
        [
            # The raw string a GDK reports; parsing salvages the X.Y.Z prefix.
            ("19.3.0-pre-g1234abcd", True),
            ("19.2.9-pre-g1234abcd", False),
            # No numeric prefix to salvage: falls back to 18.6.0, rejected.
            ("garbage", False),
        ],
    )
    @patch("duo_workflow_service.tools.version_compatibility.gitlab_version")
    def test_glql_schema_endpoint_reads_raw_version_strings(
        self, mock_gitlab_version, reported, expected
    ):
        """End to end from the header string, without mocking the parser."""
        mock_gitlab_version.get.return_value = reported
        assert supports_glql_schema_endpoint() is expected

    @pytest.mark.parametrize(
        "reported,expected",
        [
            ("19.4.0", True),
            ("19.4.0-pre-g1234abcd", True),
            ("19.3.0", False),
            (None, True),
            ("", True),
        ],
    )
    @patch("duo_workflow_service.tools.version_compatibility.gitlab_version")
    def test_labels_by_name_reads_raw_version_strings(
        self, mock_gitlab_version, reported, expected
    ):
        mock_gitlab_version.get.return_value = reported
        assert supports_labels_by_name() is expected

    @pytest.mark.parametrize(
        "reported,expected",
        [
            ("19.5.0", True),
            ("19.5.0-pre-g1234abcd", True),
            ("19.4.0", False),
            # No version: falls back to 18.6.0, below the floor, so the field is
            # dropped and callers fall back to the default branch.
            (None, False),
            ("", False),
            ("garbage", False),
        ],
    )
    @patch("duo_workflow_service.tools.version_compatibility.gitlab_version")
    def test_vulnerability_tracked_ref_reads_raw_version_strings(
        self, mock_gitlab_version, reported, expected
    ):
        """End to end from the header string, without mocking the parser."""
        mock_gitlab_version.get.return_value = reported
        assert supports_vulnerability_tracked_ref() is expected

    @pytest.mark.parametrize(
        "reported,expected",
        [
            ("19.6.0", True),
            ("19.6.0-pre", True),
            ("19.5.9", False),
            (None, False),
            ("", False),
            ("garbage", False),
        ],
    )
    @patch("duo_workflow_service.tools.version_compatibility.gitlab_version")
    def test_tool_access_policies_field_reads_raw_version_strings(
        self, mock_gitlab_version, reported, expected
    ):
        mock_gitlab_version.get.return_value = reported
        assert supports_tool_access_policies_field() is expected

    @pytest.mark.parametrize(
        "reported,expected",
        [
            ("19.6.0-pre", True),
            ("19.7.0-pre", True),
            ("19.6.0-pre-g1234abcd", True),
            ("19.5.0", False),
            (None, False),
        ],
    )
    @patch("duo_workflow_service.tools.version_compatibility.gitlab_version")
    def test_security_scan_profile_attach_modes_reads_raw_version_strings(
        self, mock_gitlab_version, reported, expected
    ):
        mock_gitlab_version.get.return_value = reported
        assert supports_security_scan_profile_attach_modes() is expected

    @pytest.mark.parametrize(
        "reported,expected",
        [
            ("19.5.0", True),
            ("19.5", True),
            ("19.6.0-pre", True),
            ("19.10.0", True),
            ("20.0.0", True),
            ("19.5.0-pre", False),
            ("19.4.3", True),
            ("19.4.3-pre", False),
            ("19.4.2", False),
            ("19.4", False),
            ("19.3.6", True),
            ("19.3.6-internal0", True),
            ("19.3.5", False),
            ("19.3.3", False),
            ("19.3", False),
            ("19.2.9", False),
            (None, False),
        ],
    )
    @patch("duo_workflow_service.tools.version_compatibility.gitlab_version")
    def test_strips_client_mcp_trust_reads_raw_version_strings(
        self, mock_gitlab_version, reported, expected
    ):
        mock_gitlab_version.get.return_value = reported
        assert strips_client_mcp_trust() is expected

    @pytest.mark.parametrize(
        "reported,expected",
        [
            ("19.4.0", True),
            ("19.4.0-pre-g1234abcd", True),
            ("19.3.0", False),
            # Unknown version fails closed here, unlike the other scope gates.
            (None, False),
            ("", False),
        ],
    )
    @patch("duo_workflow_service.tools.version_compatibility.gitlab_version")
    def test_create_discussion_reads_raw_version_strings(
        self, mock_gitlab_version, reported, expected
    ):
        mock_gitlab_version.get.return_value = reported
        assert supports_create_discussion_mutation() is expected

    @pytest.mark.parametrize(
        "reported,expected",
        [
            ("19.6.0", True),
            ("19.7.1", True),
            # Pre-release builds, as GitLab.com reports them, pass the floor.
            ("19.6.0-pre", True),
            ("19.6.0-pre-g1234abcd", True),
            ("19.5.3", False),
            # Unknown version fails closed.
            (None, False),
            ("", False),
        ],
    )
    @patch("duo_workflow_service.tools.version_compatibility.gitlab_version")
    def test_chat_tool_call_limits_reads_raw_version_strings(
        self, mock_gitlab_version, reported, expected
    ):
        mock_gitlab_version.get.return_value = reported
        assert supports_chat_tool_call_limits() is expected

    @pytest.mark.parametrize(
        "reported,expected",
        [
            ("19.7.0-pre", True),
            ("19.8.0-pre", True),
            ("19.7.0-pre-g1234abcd", True),
            ("19.6.0", False),
            (None, False),
        ],
    )
    @patch("duo_workflow_service.tools.version_compatibility.gitlab_version")
    def test_security_scan_coverage_tools_reads_raw_version_strings(
        self, mock_gitlab_version, reported, expected
    ):
        mock_gitlab_version.get.return_value = reported
        assert supports_security_scan_coverage_tools() is expected


class TestVersionConstants:
    """Tests for version constants."""

    def test_hierarchy_widget_version_constant(self):
        """Test that HIERARCHY_WIDGET_VERSION is set correctly."""
        assert HIERARCHY_WIDGET_VERSION == Version("18.7.0")

    def test_note_resolvable_and_resolved_version_constant(self):
        """Test that NOTE_RESOLVABLE_AND_RESOLVED_FIELDS_VERSION is set correctly."""
        assert NOTE_RESOLVABLE_AND_RESOLVED_FIELDS_VERSION == Version("18.9.0")

    def test_discussion_id_version_constant(self):
        """Test that BASE_DISCUSSION_ID_FIELD_VERSION is set correctly."""
        assert BASE_DISCUSSION_ID_FIELD_VERSION == Version("18.9.0")

    def test_development_widget_version_constant(self):
        """Test that DEVELOPMENT_WIDGET_VERSION is set correctly."""
        assert DEVELOPMENT_WIDGET_VERSION == Version("18.9.0")

    def test_default_fallback_version_constant(self):
        """Test that DEFAULT_FALLBACK_VERSION is set correctly."""
        assert DEFAULT_FALLBACK_VERSION == Version("18.6.0")

    def test_glql_schema_endpoint_version_constant(self):
        """Test that GLQL_SCHEMA_ENDPOINT_VERSION is set correctly."""
        assert GLQL_SCHEMA_ENDPOINT_VERSION == Version("19.3.0")

    def test_fallback_version_is_below_glql_schema_endpoint_threshold(self):
        """A version the helper cannot read must not pass the endpoint check."""
        assert DEFAULT_FALLBACK_VERSION.release < GLQL_SCHEMA_ENDPOINT_VERSION.release

    def test_fallback_version_is_below_hierarchy_threshold(self):
        """Test that fallback version is below hierarchy widget threshold."""
        assert DEFAULT_FALLBACK_VERSION < HIERARCHY_WIDGET_VERSION

    def test_licensed_feature_availability_version_constant(self):
        """Test that LICENSED_FEATURE_AVAILABILITY_VERSION is set correctly."""
        assert LICENSED_FEATURE_AVAILABILITY_VERSION == Version("18.11.0")

    def test_security_scan_profile_attach_modes_version_constant(self):
        """Test that SECURITY_SCAN_PROFILE_ATTACH_MODES_VERSION is set correctly."""
        assert SECURITY_SCAN_PROFILE_ATTACH_MODES_VERSION == Version("19.6.0")

    def test_vulnerability_tracked_ref_version_constant(self):
        """Test that VULNERABILITY_TRACKED_REF_VERSION is set correctly."""
        assert VULNERABILITY_TRACKED_REF_VERSION == Version("19.5.0")

    def test_security_scan_coverage_tools_version_constant(self):
        """Test that SECURITY_SCAN_COVERAGE_TOOLS_VERSION is set correctly."""
        assert SECURITY_SCAN_COVERAGE_TOOLS_VERSION == Version("19.7.0")

    def test_security_triage_coverage_version_constant(self):
        """Test that SECURITY_TRIAGE_COVERAGE_VERSION is set correctly."""
        assert SECURITY_TRIAGE_COVERAGE_VERSION == Version("19.8.0")

    def test_group_level_custom_instructions_version_constant(self):
        """Test that GROUP_LEVEL_CUSTOM_INSTRUCTIONS_VERSION is set correctly."""
        assert GROUP_LEVEL_CUSTOM_INSTRUCTIONS_VERSION == Version("19.0.0")

    def test_agent_plan_widget_version_constant(self):
        """Test that AGENT_PLAN_WIDGET_VERSION is set correctly."""
        assert AGENT_PLAN_WIDGET_VERSION == Version("19.0.0")

    def test_fallback_version_is_below_agent_plan_widget_threshold(self):
        """Test that fallback version is below agent plan widget threshold."""
        assert DEFAULT_FALLBACK_VERSION < AGENT_PLAN_WIDGET_VERSION

    def test_agent_plan_readiness_version_constant(self):
        """Test that AGENT_PLAN_READINESS_VERSION is set correctly."""
        assert AGENT_PLAN_READINESS_VERSION == Version("19.4.0")

    def test_readiness_threshold_is_above_agent_plan_widget_threshold(self):
        """The readiness fields shipped later than the widget, so their floor is higher."""
        assert AGENT_PLAN_READINESS_VERSION > AGENT_PLAN_WIDGET_VERSION

    def test_fallback_version_is_below_agent_plan_readiness_threshold(self):
        """An instance that reports no version must not be sent readiness fields."""
        assert DEFAULT_FALLBACK_VERSION < AGENT_PLAN_READINESS_VERSION

    def test_create_discussion_ai_workflows_scope_version_constant(self):
        """The scope landed in gitlab!250861, milestone 19.4."""
        assert CREATE_DISCUSSION_AI_WORKFLOWS_SCOPE_VERSION == Version("19.4.0")

    def test_chat_tool_call_limits_version_constant(self):
        """The Rails decode fix, gitlab!267049, is in milestone 19.6."""
        assert CHAT_TOOL_CALL_LIMITS_VERSION == Version("19.6.0")
