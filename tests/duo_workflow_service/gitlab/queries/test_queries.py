# pylint: disable=file-naming-for-tests
from itertools import pairwise
from unittest.mock import patch

import pytest
from packaging.version import Version

from duo_workflow_service.gitlab.queries import _QUERIES, fetch_query_for_version

_VERSIONS = sorted(version for version, _ in _QUERIES)

# Lines a versioned query drops on purpose, keyed by the version that drops them.
_REMOVED_ON_PURPOSE = {
    "18.8.0": {"firstCheckpoint {"},
    "19.0.0": {"checkpoint"},
    "19.7.0": {
        'toolAccessPolicies(projectId: $projectId) @gl_introduced(version: "19.6.0")'
    },
}


def _query_lines(version: Version) -> set[tuple[str, ...]]:
    """Each line with the blocks around it, so a field in two places counts twice."""
    lines = [
        line.strip() for line in dict(_QUERIES)[version].splitlines() if line.strip()
    ]
    start = next(i for i, line in enumerate(lines) if line.endswith("{")) + 1
    paths: set[tuple[str, ...]] = {
        (line,) for line in lines[:start] if not line.startswith("query")
    }
    parents: list[str] = []
    for line in lines[start:]:
        if line == "}":
            parents = parents[:-1]
            continue
        paths.add((*parents, line))
        if line.endswith("{"):
            parents.append(line)
    return paths


class TestQueryVersionSelection:
    """Test fetch_query_for_version returns correct query per GitLab version."""

    def test_query_selection_gitlab_below_18_3(self):
        """GitLab < 18.3 returns the 18.2 query (no namespace, no aiSettings)."""
        with patch("duo_workflow_service.gitlab.queries.log_exception") as _mock_log:
            result = fetch_query_for_version("18.2.0")

        assert "aiSettings" not in result
        assert "namespaceId" not in result
        assert "firstCheckpoint" in result
        assert "latestCheckpoint" not in result

    def test_query_selection_gitlab_18_3_or_above(self):
        """GitLab >= 18.3 returns a query with namespace but no aiSettings."""
        result = fetch_query_for_version("18.7.0")

        assert "aiSettings" not in result
        assert "namespaceId" in result
        assert "firstCheckpoint" in result
        assert "latestCheckpoint" not in result

    def test_query_selection_gitlab_18_8_or_above(self):
        """GitLab >= 18.8 returns a query with aiSettings."""
        result = fetch_query_for_version("18.8.0")

        assert "aiSettings" in result
        assert "latestCheckpoint" in result
        assert "compressedCheckpoint" not in result
        assert "incrementalCheckpointsEnabled" not in result

    def test_query_selection_gitlab_18_9_or_above(self):
        """GitLab >= 18.9 returns a query with aiSettings (per-session tool approvals)."""
        result = fetch_query_for_version("18.9.0")

        assert "aiSettings" in result
        assert "latestCheckpoint" in result
        assert "compressedCheckpoint" not in result
        assert "incrementalCheckpointsEnabled" not in result

    def test_query_selection_gitlab_19_0_or_above(self):
        """GitLab >= 19.0 returns a query with compressedCheckpoint."""
        result = fetch_query_for_version("19.0.0")

        assert "compressedCheckpoint" in result
        assert "incrementalCheckpointsEnabled" not in result

    def test_query_selection_gitlab_19_2_or_above(self):
        """GitLab >= 19.2 returns a query with incrementalCheckpointsEnabled."""
        result = fetch_query_for_version("19.2.0")

        assert "incrementalCheckpointsEnabled" in result
        assert "compressedCheckpoint" in result
        assert "duoWorkflowStatusCheck" in result

    def test_query_selection_gitlab_19_3_or_above(self):
        """GitLab >= 19.3 selects currentThread tagged with its milestone.

        A 19.3 backend strips the tagged field and returns null for it; a 19.4 backend resolves it when present, so a
        resume restores the compaction group.
        """
        result = fetch_query_for_version("19.3.0")

        assert "incrementalCheckpointsEnabled" in result
        assert 'currentThread @gl_introduced(version: "19.4.0")' in result

    def test_query_selection_gitlab_19_4_or_above(self):
        """GitLab >= 19.4 gets the same query; the backend resolves the tagged field."""
        result = fetch_query_for_version("19.4.0")

        assert "currentThread" in result
        assert "incrementalCheckpointsEnabled" in result
        assert "compressedCheckpoint" in result

    @pytest.mark.parametrize(
        "version",
        [
            pytest.param("19.4.0", id="release"),
            pytest.param("19.4.0-pre", id="gitlab_com_pre_release"),
            pytest.param("19.4.0-rc1", id="release_candidate"),
            pytest.param("19.4.1", id="patch"),
        ],
    )
    def test_pre_release_gets_its_own_milestone_query(self, version: str):
        """A pre-release carries merged master code, so it must not fall back a milestone.

        PEP 440 sorts 19.4.0-pre below 19.4.0. GitLab.com reports exactly that, so comparing full versions would keep it
        on the 19.3 query indefinitely.
        """
        assert "currentThread" in fetch_query_for_version(version)

    def test_pre_release_does_not_reach_forward(self):
        """19.3.0-pre gets 19.4 fields only with the @gl_introduced tag.

        The 19.3 backend strips the tagged field, so the query stays valid there and the field resolves to null.
        """
        result = fetch_query_for_version("19.3.0-pre")

        assert 'currentThread @gl_introduced(version: "19.4.0")' in result

    def test_query_selection_unknown_version_returns_fallback(self):
        """Unknown/unparsable version returns the fallback (oldest) query."""
        result = fetch_query_for_version(None)

        # Fallback is the 18.2 query — no aiSettings, no namespace
        assert "aiSettings" not in result
        assert "namespaceId" not in result

    def test_query_selection_invalid_version_string_returns_fallback(self):
        """Invalid version string returns the fallback (oldest) query."""
        result = fetch_query_for_version("not-a-version")

        assert "aiSettings" not in result
        assert "namespaceId" not in result

    def test_query_selection_very_old_version_returns_fallback(self):
        """Version older than 18.2 returns the fallback (oldest) query."""
        result = fetch_query_for_version("17.0.0")

        assert "aiSettings" not in result
        assert "namespaceId" not in result

    def test_query_selection_future_version_returns_latest(self):
        """A future version returns the newest available query."""
        result = fetch_query_for_version("99.0.0")

        assert "incrementalCheckpointsEnabled" in result
        assert "compressedCheckpoint" in result
        assert "currentThread" in result

    @pytest.mark.parametrize(
        "version, expected_feature",
        [
            pytest.param("18.2.0", "firstCheckpoint", id="18.2_has_firstCheckpoint"),
            pytest.param("18.3.0", "archived", id="18.3_has_archived"),
            pytest.param("18.8.0", "aiSettings", id="18.8_has_aiSettings"),
            pytest.param(
                "19.0.0",
                "compressedCheckpoint",
                id="19.0_has_compressedCheckpoint",
            ),
            pytest.param(
                "19.2.0",
                "incrementalCheckpointsEnabled",
                id="19.2_has_incrementalCheckpointsEnabled",
            ),
            pytest.param("19.4.0", "currentThread", id="19.4_has_currentThread"),
            pytest.param("19.4.0", "sourceType", id="19.4_has_sourceType"),
            pytest.param(
                "19.6.0", "toolAccessPolicies", id="19.6_has_toolAccessPolicies"
            ),
            pytest.param(
                "19.6.0",
                'webSearchAllowed @gl_introduced(version: "19.6.0")',
                id="19.6_has_webSearchAllowed",
            ),
            pytest.param(
                "19.7.0",
                'toolAccessPolicy(projectId: $projectId) @gl_introduced(version: "19.7.0")',
                id="19.7_has_toolAccessPolicy",
            ),
            pytest.param(
                "19.7.0",
                'webSearchDeniedDomains @gl_introduced(version: "19.7.0")',
                id="19.7_has_webSearchDeniedDomains",
            ),
        ],
    )
    def test_version_gate_features(self, version: str, expected_feature: str):
        """Each version gate introduces a specific feature in the query."""
        result = fetch_query_for_version(version)

        assert expected_feature in result

    @pytest.mark.parametrize("version", ["19.7.0", "19.7.0-pre"])
    def test_query_selection_from_19_7_reads_the_typed_policy(self, version: str):
        """The JSON field goes once DWS reads the typed one, so 19.7 stops selecting it."""
        result = fetch_query_for_version(version)

        assert "toolAccessPolicy(" in result
        assert "toolAccessPolicies" not in result

    def test_query_selection_on_19_6_keeps_the_json_policy(self):
        """19.6 instances have only the JSON field."""
        result = fetch_query_for_version("19.6.0")

        assert "toolAccessPolicies(" in result
        assert "toolAccessPolicy(" not in result

    def test_query_selection_before_19_6_has_no_tool_access_policies(self):
        """Older instances keep a query without the policy variables."""
        result = fetch_query_for_version("19.5.0")

        assert "toolAccessPolicies" not in result
        assert "$projectId" not in result

    def test_query_selection_before_19_6_has_no_web_search_allowed(self):
        """Older instances get no resolved grant, so DWS falls back to the group setting."""
        assert "webSearchAllowed" not in fetch_query_for_version("19.5.0")

    @pytest.mark.parametrize(("older", "newer"), list(pairwise(_VERSIONS)), ids=str)
    def test_query_keeps_every_line_of_the_previous_version(
        self, older: Version, newer: Version
    ):
        """Each versioned query starts as a copy of the one before it.

        A field added to an older file only would silently go missing on newer instances, and git reports no conflict.
        """
        removed_on_purpose = _REMOVED_ON_PURPOSE.get(str(newer), set())

        missing = {
            path
            for path in _query_lines(older) - _query_lines(newer)
            if not removed_on_purpose.intersection(path)
        }

        assert not missing, (
            f"{newer} drops lines that {older} asks for: {sorted(missing)}. "
            f"If {newer} drops them on purpose, add them to _REMOVED_ON_PURPOSE."
        )


@pytest.mark.parametrize("version", _VERSIONS, ids=str)
def test_query_requests_full_path_of_project_and_namespace(version: Version):
    """The relative URL root is derived from ``fullPath``, so no version may drop it, nor gate it on a version."""
    paths = _query_lines(version)
    workflow = (
        "duoWorkflowWorkflows(workflowId: $workflowId) {",
        "nodes {",
    )

    for container in ("project {", "namespace {"):
        full_path = (*workflow, container, "fullPath")
        if any(path[: len(workflow) + 1] == (*workflow, container) for path in paths):
            assert full_path in paths, f"{version} lacks fullPath on {container}"
