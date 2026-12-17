import json
import logging
import uuid
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from langchain_core.tools import ToolException
from langchain_core.utils.function_calling import convert_to_openai_tool

from duo_workflow_service.gitlab.gitlab_api import Project
from duo_workflow_service.tools import filesystem, search_system
from duo_workflow_service.tools.filesystem import SEARCH_SKIPPED_PATHS_NOTE
from duo_workflow_service.tools.search_system import (
    ExtractLinesFromText,
    ExtractLinesFromTextInput,
    Grep,
    GrepInput,
    GrepLiteral,
    GrepLiteralInput,
)
from lib.context import gitlab_user_id, language_server_version
from lib.language_server import LanguageServerVersion
from tests.duo_workflow_service.tools.conftest import (
    create_mock_client_event_with_response,
)


@pytest.fixture(name="lsp_version")
def lsp_version_fixture(request):
    version = request.param and LanguageServerVersion.from_string(request.param)
    token = language_server_version.set(version)
    yield
    language_server_version.reset(token)


class TestGrep:
    valid_test_cases = [
        # Basic recursive search
        pytest.param(
            {
                "keywords": "test",
                "search_directory": ".",
                "case_insensitive": False,
            },
            "test.py:10:test line",
            "-r test",
            id="basic_recursive_grep",
        ),
        # Test with directory
        pytest.param(
            {
                "keywords": "test",
                "search_directory": "src",
                "case_insensitive": False,
            },
            "src/test.py:10:test line",
            "test -- src",
            id="with_directory",
        ),
        # Test with case_insensitive
        pytest.param(
            {"keywords": "test", "search_directory": ".", "case_insensitive": True},
            "test.py:10:TEST line",
            "-i test",
            id="ignore_case",
        ),
    ]

    no_matches_test_cases = [
        # Test empty string response
        pytest.param(
            {
                "keywords": "nonexistent",
                "search_directory": ".",
                "case_insensitive": False,
            },
            "",
            "No matches found for pattern 'nonexistent' in '.'.",
            id="empty_string_response",
        ),
        # Test "No such file or directory" response
        pytest.param(
            {
                "keywords": "test",
                "search_directory": "nonexistent_dir",
                "case_insensitive": False,
            },
            "No such file or directory",
            "No matches found for pattern 'test' in 'nonexistent_dir'.",
            id="no_such_file_or_directory",
        ),
        # Test "exit status 1" response
        pytest.param(
            {
                "keywords": "test",
                "search_directory": ".",
                "case_insensitive": False,
            },
            "exit status 1",
            "No matches found for pattern 'test' in '.'.",
            id="exit_status_1",
        ),
    ]

    def _setup_grep_tool_with_mocks(
        self, mock_response: str, tool_class: type[Grep] = Grep
    ) -> Grep:
        """Helper method to set up Grep tool with mocked outbox.

        Args:
            mock_response: The response string to return from the mocked outbox

        Returns:
            Configured Grep tool instance with mocked dependencies
        """
        mock_outbox = MagicMock()
        mock_outbox.put_action_and_wait_for_response = AsyncMock(
            return_value=create_mock_client_event_with_response(mock_response)
        )

        metadata = {"outbox": mock_outbox}
        grep_tool = tool_class()
        grep_tool.metadata = metadata

        return grep_tool

    @pytest.mark.asyncio
    @pytest.mark.parametrize("params,expected_output,expected_args", valid_test_cases)
    async def test_grep_arun(
        self,
        params,
        expected_output,
        expected_args,  # pylint: disable=unused-argument  # parametrize value
    ):
        grep_tool = self._setup_grep_tool_with_mocks(expected_output)

        result = await grep_tool._arun(
            keywords=params["keywords"],
            search_directory=params["search_directory"],
            case_insensitive=params["case_insensitive"],
        )

        assert result == expected_output

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "params,mock_response,expected_output", no_matches_test_cases
    )
    async def test_grep_no_matches_handling(
        self, params, mock_response, expected_output
    ):
        """Test that various 'no matches' responses are properly formatted."""
        grep_tool = self._setup_grep_tool_with_mocks(mock_response)

        result = await grep_tool._arun(
            keywords=params["keywords"],
            search_directory=params["search_directory"],
            case_insensitive=params["case_insensitive"],
        )

        assert result == expected_output

    def _setup_grep_tool_with_error(self, error: str) -> Grep:
        event = create_mock_client_event_with_response("")
        event.actionResponse.plainTextResponse.error = error
        mock_outbox = MagicMock()
        mock_outbox.put_action_and_wait_for_response = AsyncMock(return_value=event)
        grep_tool = Grep()
        grep_tool.metadata = {"outbox": mock_outbox}
        return grep_tool

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "error",
        [
            "ripgrep failed: RangeError [ERR_CHILD_PROCESS_STDIO_MAXBUFFER]:"
            " stdout maxBuffer length exceeded",
            "ripgrep failed: stdout maxBuffer length exceeded",
        ],
    )
    async def test_grep_output_overflow_raises_guidance(self, error):
        grep_tool = self._setup_grep_tool_with_error(error)

        with pytest.raises(ToolException) as exc_info:
            await grep_tool._arun(keywords="end")

        assert str(exc_info.value) == (
            "Too many matches to return. Retry with a more distinctive search term,"
            " or set `search_directory` to a narrower directory."
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "error",
        [
            "ripgrep failed: spawn rg ENOENT",
            "ripgrep failed: RangeError [ERR_CHILD_PROCESS_STDIO_MAXBUFFER]:"
            " stderr maxBuffer length exceeded",
        ],
    )
    async def test_grep_other_action_errors_still_raise(self, error):
        grep_tool = self._setup_grep_tool_with_error(error)

        with pytest.raises(ToolException, match="ripgrep failed"):
            await grep_tool._arun(keywords="end")

    @staticmethod
    def _project(exclusion_rules):
        return Project(
            id=1,
            name="test-project",
            description="Test project",
            http_url_to_repo="http://example.com/repo.git",
            web_url="http://example.com/repo",
            languages=[],
            exclusion_rules=exclusion_rules,
        )

    def _setup_grep_tool_with_project(self, mock_response, exclusion_rules):
        grep_tool = self._setup_grep_tool_with_mocks(mock_response)
        grep_tool.metadata["project"] = self._project(exclusion_rules)
        return grep_tool

    # Shaped like the node executor's formatter (gitlab-lsp workflow_executor grep.ts).
    snippet_output = (
        "Found 4 matches across 4 files\n"
        "src/app.py:3_4\n"
        "token = load()\n"
        "ratio = 1:16_9\n"
        "secrets/key.pem:1_1\n"
        "token: abc:12_30\n"
        "docs/internal/notes.md:2_2\n"
        "token here\n"
        "lib/util.py:7_7\n"
        "return token\n"
    )
    hidden_note = (
        "Some matches are hidden by the project's file exclusion settings;"
        " searching again will not return them.\n"
    )
    unfilterable = (
        "Grep results from this client cannot be checked against the project's file exclusion"
        " settings. Use find_files and read_file instead."
    )

    @pytest.mark.asyncio
    @pytest.mark.parametrize("tool_class", [Grep, GrepLiteral])
    async def test_grep_drops_snippets_of_excluded_files(self, tool_class):
        grep_tool = self._setup_grep_tool_with_mocks(self.snippet_output, tool_class)
        grep_tool.metadata["project"] = self._project(["secrets/", "docs/internal/"])

        result = await grep_tool._arun(keywords="token")

        assert result == (
            "Found 4 matches across 4 files\n"
            "src/app.py:3_4\n"
            "token = load()\n"
            "ratio = 1:16_9\n"
            "lib/util.py:7_7\n"
            "return token\n" + self.hidden_note
        )

    @pytest.mark.asyncio
    async def test_grep_drops_default_exclusions_without_project_rules(self):
        output = (
            "Found 2 matches across 2 files\n"
            ".gitlab/duo/flows.yml:1_1\n"
            "token\n"
            ".gitlab/ci.yml:2_2\n"
            "token\n"
        )
        grep_tool = self._setup_grep_tool_with_project(output, None)

        result = await grep_tool._arun(keywords="token", search_directory=".gitlab")

        assert result == (
            "Found 2 matches across 2 files\n.gitlab/ci.yml:2_2\ntoken\n"
            + self.hidden_note
        )

    @pytest.mark.asyncio
    async def test_grep_ends_a_snippet_only_where_the_executor_trimmed(self):
        long_line = "x" * 5000 + "... (trimmed)"
        output = (
            "Found 3 matches across 3 files (showing first 2)\n"
            f"secrets/a.pem:1_3\n{long_line}\n"
            "src/b.py:4_5\n"
            "log(... (trimmed)\n"
            "ok\n"
            "(Results truncated: showing 2 of 3 matches (1 hidden).)\n"
        )
        grep_tool = self._setup_grep_tool_with_project(output, ["secrets/"])

        result = await grep_tool._arun(keywords="token")

        assert result == (
            "Found 3 matches across 3 files (showing first 2)\n"
            "src/b.py:4_5\n"
            "log(... (trimmed)\n"
            "ok\n"
            "(Results truncated: showing 2 of 3 matches (1 hidden).)\n"
            + self.hidden_note
        )

    @pytest.mark.asyncio
    async def test_grep_keeps_lines_ending_like_the_trim_note_as_content(self):
        output = (
            "Found 2 matches across 2 files\n"
            "secrets/a.pem:1_3\n"
            "log(... (trimmed)\n"
            "SECRET=abc\n"
            "more\n"
            "src/b.py:4_4\n"
            "ok\n"
        )
        grep_tool = self._setup_grep_tool_with_project(output, ["secrets/"])

        result = await grep_tool._arun(keywords="token")

        assert result == (
            "Found 2 matches across 2 files\nsrc/b.py:4_4\nok\n" + self.hidden_note
        )

    @pytest.mark.asyncio
    async def test_grep_handles_output_that_ends_inside_a_snippet(self):
        output = (
            "Found 2 matches across 2 files\nsrc/b.py:4_4\nok\nsecrets/a.pem:1_3\nkey"
        )
        grep_tool = self._setup_grep_tool_with_project(output, ["secrets/"])

        result = await grep_tool._arun(keywords="token")

        assert result == (
            "Found 2 matches across 2 files\nsrc/b.py:4_4\nok\n" + self.hidden_note
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "output",
        [
            pytest.param("src/a.py:token\nconfig/x.secret:token", id="path_preview"),
            pytest.param(
                "src/a.py:1_5\nconfig/x.secret:token", id="path_preview_header_like"
            ),
            pytest.param(
                "Snippet: config/x.secret?start_line=1&end_line=1\ntoken",
                id="go_executor",
            ),
        ],
    )
    async def test_grep_refuses_other_formats_when_the_project_has_rules(self, output):
        grep_tool = self._setup_grep_tool_with_project(output, ["*.secret"])

        result = await grep_tool._arun(keywords="token")

        assert result == self.unfilterable

    @pytest.mark.asyncio
    async def test_grep_refuses_other_formats_that_name_a_default_exclusion(self):
        grep_tool = self._setup_grep_tool_with_project(
            "src/a.py:token\n.ssh/id_rsa:token", None
        )

        result = await grep_tool._arun(keywords="token")

        assert result == self.unfilterable

    @pytest.mark.asyncio
    async def test_grep_passes_no_matches_through_when_the_project_has_rules(self):
        grep_tool = self._setup_grep_tool_with_project(
            "No matches found.\n", ["secrets/"]
        )

        result = await grep_tool._arun(keywords="token")

        assert result == "No matches found.\n"

    @pytest.mark.asyncio
    @pytest.mark.parametrize("exclusion_rules", [None, []])
    async def test_grep_without_exclusion_rules_keeps_non_sensitive_output(
        self, exclusion_rules
    ):
        output = "Found 1 match across 1 file\nsrc/app.py:3_3\ntoken = load()\n"
        grep_tool = self._setup_grep_tool_with_project(output, exclusion_rules)

        result = await grep_tool._arun(keywords="token")

        assert result == output

    @pytest.mark.parametrize(
        "lsp_version", ["8.51.0", "8.60.0", "8.76.0"], indirect=True
    )
    @pytest.mark.asyncio
    @pytest.mark.parametrize("exclusion_rules", [None, []])
    @pytest.mark.parametrize(
        "output",
        [
            "src/app.js:3_3\n// token here\n",
            "src/app.ts:7_7\n  emit(...tokens)\n",
            "src/app.rb:2_2\n  (1..token).each\n",
        ],
    )
    async def test_grep_keeps_snippets_without_a_result_header(
        self, lsp_version, output, exclusion_rules
    ):
        grep_tool = self._setup_grep_tool_with_project(output, exclusion_rules)

        result = await grep_tool._arun(keywords="token")

        assert result == output

    @pytest.mark.parametrize(
        "lsp_version", ["8.51.0", "8.60.0", "8.76.0"], indirect=True
    )
    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "output,expected",
        [
            pytest.param(
                "src/app.js:3_3\nconst token = 1\nsecrets/key.pem:1_1\ntoken=abc\n",
                "src/app.js:3_3\nconst token = 1\n",
                id="some_hidden",
            ),
            pytest.param("secrets/key.pem:1_1\ntoken=abc\n", "", id="all_hidden"),
        ],
    )
    async def test_grep_drops_excluded_snippets_without_a_result_header(
        self, lsp_version, output, expected
    ):
        grep_tool = self._setup_grep_tool_with_project(output, ["secrets/"])

        result = await grep_tool._arun(keywords="token")

        assert result == expected + self.hidden_note

    @pytest.mark.asyncio
    @pytest.mark.parametrize("lsp_version", [None, "8.50.0"], indirect=True)
    @pytest.mark.parametrize(
        "output,exclusion_rules",
        [
            ("cfg/app.yml:  timeout:30_000\nsecrets/key.pem:token=abc\n", ["secrets/"]),
            ("src/a.py:1_000\nsecrets/key.pem:token=abc\n", ["secrets/"]),
            ("src/a.py:2_5\nsecrets/key.pem:token=abc\n", ["secrets/"]),
            ("src/a.py:1_000\n.ssh/id_rsa:token\n", None),
            ("src/a.py:1_1\nhome/.ssh/id_rsa:token", None),
            ("src/a.py:1_1\nhome/.ssh/id_rsa:token\n", None),
            ("a.txt:x:1_1\nconfig/x.secret:token\n", ["*.secret"]),
            (
                "Found 1 match across 1 file:token\n"
                "Found 1 match across 1 file:token:1_99999\n"
                "secrets/key.pem:token=abc\n",
                ["secrets/"],
            ),
        ],
    )
    async def test_grep_refuses_match_rows_that_look_like_a_snippet_header(
        self, lsp_version, output, exclusion_rules
    ):
        grep_tool = self._setup_grep_tool_with_project(output, exclusion_rules)

        result = await grep_tool._arun(keywords="token")

        assert result == self.unfilterable

    @pytest.mark.asyncio
    @pytest.mark.parametrize("lsp_version", [None, "8.77.0", "8.80.0"], indirect=True)
    async def test_grep_refuses_headerless_snippets_from_other_clients(
        self, lsp_version
    ):
        grep_tool = self._setup_grep_tool_with_project(
            "src/app.js:3_3\nconst token = 1\n", ["secrets/"]
        )

        result = await grep_tool._arun(keywords="token")

        assert result == self.unfilterable

    @pytest.mark.parametrize("lsp_version", ["8.60.0"], indirect=True)
    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "output",
        [
            pytest.param(
                "Found 2 matches across 2 files\nsrc/a.py:1_1\nok\nconfig/x.secret:token\n",
                id="result_header",
            ),
            pytest.param("src/a.py:1_1\nok\nconfig/x.secret:token\n", id="headerless"),
            pytest.param(
                "a.txt:x:1_1\nsrc/b.py:token\nconfig/x.secret:token\n",
                id="match_rows_with_a_header_like_first_row",
            ),
            pytest.param(
                "Found 2 matches across 2 files\nsrc/a.py:1_1\nok\n\nconfig/x.secret:token\n",
                id="empty_line_between_snippets",
            ),
            pytest.param(
                "Found 2 matches across 2 files (showing first 1)\nsrc/a.py:1_1\nok\n"
                "(Results truncated: showing 1 of 2 matches (1 hidden).)\nconfig/x.secret:token\n",
                id="lines_after_the_truncation_footer",
            ),
            pytest.param(
                "src/a.py:1_1\nok\n(Results truncated: showing 1 of 2 matches (1 hidden).)\n",
                id="truncation_footer_without_a_result_header",
            ),
        ],
    )
    async def test_grep_refuses_lines_outside_snippet_blocks(self, lsp_version, output):
        grep_tool = self._setup_grep_tool_with_project(output, ["*.secret"])

        result = await grep_tool._arun(keywords="token")

        assert result == self.unfilterable

    @pytest.mark.asyncio
    @pytest.mark.parametrize("exclusion_rules", [None, ["secrets/"]])
    async def test_grep_keeps_the_truncation_footer_after_the_last_snippet(
        self, exclusion_rules
    ):
        output = (
            "Found 2 matches across 2 files (showing first 1)\nsrc/a.py:1_1\nok\n"
            "(Results truncated: showing 1 of 2 matches (1 hidden).)\n"
        )
        grep_tool = self._setup_grep_tool_with_project(output, exclusion_rules)

        result = await grep_tool._arun(keywords="token")

        assert result == output

    @pytest.mark.asyncio
    async def test_grep_refuses_an_absolute_search_directory(self):
        grep_tool = self._setup_grep_tool_with_project("unused", None)

        with pytest.raises(ToolException):
            await grep_tool._arun(keywords="token", search_directory="/etc")

        grep_tool.metadata[
            "outbox"
        ].put_action_and_wait_for_response.assert_not_called()

    @pytest.mark.asyncio
    async def test_grep_searches_the_root_when_no_directory_is_given(self):
        grep_tool = self._setup_grep_tool_with_project("No matches found.\n", None)

        result = await grep_tool._arun(keywords="token", search_directory=None)

        assert result == "No matches found.\n"

    @pytest.mark.asyncio
    async def test_grep_refuses_an_excluded_search_directory(self):
        grep_tool = self._setup_grep_tool_with_project("unused", ["secrets/"])

        result = await grep_tool._arun(keywords="token", search_directory="secrets")

        assert result == (
            "Files excluded due to policy, continue without files:\nsecrets"
        )
        grep_tool.metadata[
            "outbox"
        ].put_action_and_wait_for_response.assert_not_called()

    @pytest.mark.asyncio
    async def test_grep_refuses_a_sensitive_search_directory(self):
        grep_tool = self._setup_grep_tool_with_project("unused", None)

        with pytest.raises(ToolException, match="Duo Context Exclusion"):
            await grep_tool._arun(keywords="token", search_directory=".ssh")

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "rules,output,directory,reason,hidden,event_type",
        [
            pytest.param(
                ["secrets/"],
                "unused",
                "secrets",
                "excluded_directory",
                0,
                "security.policy_violation.search_excluded_path",
                id="excluded_dir",
            ),
            pytest.param(
                None,
                "unused",
                ".ssh",
                "denylisted_directory",
                0,
                "security.policy_violation.search_excluded_path",
                id="denylisted_dir",
            ),
            pytest.param(
                None,
                "unused",
                "/etc",
                "denylisted_directory",
                0,
                "security.policy_violation.search_excluded_path",
                id="absolute_dir",
            ),
            pytest.param(
                ["*.secret"],
                "src/a.py:token",
                ".",
                "unfilterable_output",
                0,
                "security.control.search_unfilterable_output",
                id="unfilterable_root",
            ),
            pytest.param(
                ["*.secret"],
                "src/a.py:token",
                "src",
                "unfilterable_output",
                0,
                "security.control.search_unfilterable_output",
                id="unfilterable_dir",
            ),
            pytest.param(
                None,
                "src/a.py:token\n.env:TOKEN=abc\n",
                ".",
                "unfilterable_output",
                0,
                "security.policy_violation.search_excluded_path",
                id="unfilterable_denylisted_file_no_rules",
            ),
            pytest.param(
                None,
                "src/a.py:token\n./.env:TOKEN=abc\n",
                ".",
                "unfilterable_output",
                0,
                "security.policy_violation.search_excluded_path",
                id="unfilterable_denylisted_file_dot_slash_no_rules",
            ),
            pytest.param(
                None,
                "src/a.py:token\n.ENV:TOKEN=abc\n",
                ".",
                "unfilterable_output",
                0,
                "security.policy_violation.search_excluded_path",
                id="unfilterable_denylisted_file_uppercase_no_rules",
            ),
            pytest.param(
                None,
                "src/a.py:1_000\n.env:TOKEN=abc\n",
                ".",
                "unfilterable_output",
                0,
                "security.policy_violation.search_excluded_path",
                id="unfilterable_denylisted_file_after_header_like_row_no_rules",
            ),
            pytest.param(
                ["*.secret"],
                "src/a.py:token\n.env:TOKEN=abc\n",
                ".",
                "unfilterable_output",
                0,
                "security.control.search_unfilterable_output",
                id="unfilterable_denylisted_file_with_rules",
            ),
            pytest.param(
                None,
                "Snippet: .gitignore?start_line=3&end_line=3\n.env\n",
                ".",
                "unfilterable_output",
                0,
                "security.control.search_unfilterable_output",
                id="unfilterable_snippet_content_line_no_rules",
            ),
            pytest.param(
                None,
                "Found 1 match across 1 file\n.gitignore:3_3\n.env\nstray\n",
                ".",
                "unfilterable_output",
                0,
                "security.control.search_unfilterable_output",
                id="unfilterable_snippet_header_content_line_no_rules",
            ),
            pytest.param(
                None,
                "src/a.js:1\nimport x from '../lib';\n",
                ".",
                "unfilterable_output",
                0,
                "security.control.search_unfilterable_output",
                id="unfilterable_traversal_in_content_no_rules",
            ),
            pytest.param(
                None,
                "src/a.js:1\n/usr/bin/env node\n",
                ".",
                "unfilterable_output",
                0,
                "security.control.search_unfilterable_output",
                id="unfilterable_absolute_path_in_content_no_rules",
            ),
            pytest.param(
                ["secrets/", "docs/internal/"],
                snippet_output,
                ".",
                "excluded_matches_hidden",
                2,
                "security.policy_violation.search_excluded_path",
                id="hidden_root",
            ),
            pytest.param(
                ["secrets/", "docs/internal/"],
                snippet_output,
                "src",
                "excluded_matches_hidden",
                2,
                "security.policy_violation.search_excluded_path",
                id="hidden_dir",
            ),
        ],
    )
    async def test_grep_logs_each_refusal_as_a_security_event(
        self, rules, output, directory, reason, hidden, event_type
    ):
        grep_tool = self._setup_grep_tool_with_project(output, rules)

        user_token = gitlab_user_id.set("42")
        try:
            with patch(
                "duo_workflow_service.tools.search_system._security_log"
            ) as security_log:
                try:
                    await grep_tool._arun(keywords="token", search_directory=directory)
                except ToolException:
                    pass
        finally:
            gitlab_user_id.reset(user_token)

        security_log.info.assert_called_once()
        _, fields = security_log.info.call_args
        assert fields["author_id"] == 42
        assert fields["event_type"] == event_type
        assert uuid.UUID(fields["id"])
        assert fields["entity_type"] == "Project"
        assert fields["entity_id"] == 1
        assert fields["entity_path"] == "repo"
        assert fields["target_type"] == "directory"
        assert fields["target_details"] == (None if directory == "." else directory)
        assert fields["gitlab"] == {
            "control_name": "duo_context_exclusions",
            "control_type": "policy",
        }
        assert fields["details"] == {
            "outcome": "failure",
            "provider": "duo_workflow_service",
            "reason": reason,
            "hidden_matches": hidden,
        }
        # Metadata only: no matched paths or file contents.
        leaks = ("key.pem", "notes", "abc", "src/app.py", "lib/util.py", "token")
        # Skip the random uuid `id`: its hex digits can contain "abc" by chance.
        fields_text = str({k: v for k, v in fields.items() if k != "id"})
        assert not any(text in fields_text for text in leaks)
        reserved = set(logging.LogRecord("n", 20, "p", 1, "m", None, None).__dict__)
        reserved |= {"message", "asctime"}
        assert not set(fields) & reserved

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "output",
        [
            pytest.param(
                "Found 1 match across 1 file\nsrc/app.py:3_3\ntoken\n", id="parsed"
            ),
            pytest.param("No matches found.\n", id="unparsed_allowed"),
        ],
    )
    async def test_grep_logs_nothing_for_an_unfiltered_search(self, output):
        grep_tool = self._setup_grep_tool_with_project(output, ["secrets/"])

        with patch(
            "duo_workflow_service.tools.search_system._security_log"
        ) as security_log:
            await grep_tool._arun(keywords="token", search_directory="src")

        security_log.info.assert_not_called()

    @pytest.mark.asyncio
    async def test_grep_security_check(self):
        grep_tool = Grep()
        result = await grep_tool._arun(
            keywords="test",
            search_directory="../parent",
        )

        assert result == "Searching above the current directory is not allowed"

    @pytest.mark.asyncio
    @pytest.mark.parametrize("tool_class", [Grep, GrepLiteral])
    @pytest.mark.parametrize(
        "keywords,expected_pattern",
        [
            pytest.param("foo,", "foo", id="trailing_comma"),
            pytest.param("a,,b", "a,b", id="double_comma"),
            pytest.param("a, b", "a,b", id="space_after_comma"),
            pytest.param(" foo bar , baz ", "foo bar,baz", id="internal_space_kept"),
            pytest.param("foo  bar,baz", "foo  bar,baz", id="inner_double_space_kept"),
        ],
    )
    async def test_grep_normalizes_search_terms(
        self, tool_class, keywords, expected_pattern
    ):
        grep_tool = self._setup_grep_tool_with_mocks("test.py:1:foo", tool_class)

        await grep_tool._arun(keywords=keywords)

        outbox = grep_tool.metadata["outbox"]
        action = outbox.put_action_and_wait_for_response.call_args[0][0]
        assert action.grep.pattern == expected_pattern

    @pytest.mark.asyncio
    @pytest.mark.parametrize("tool_class", [Grep, GrepLiteral])
    @pytest.mark.parametrize("keywords", ["", ",", " , ,"])
    async def test_grep_rejects_empty_search_terms(self, tool_class, keywords):
        grep_tool = self._setup_grep_tool_with_mocks("test.py:1:foo", tool_class)

        result = await grep_tool._arun(keywords=keywords)

        assert result == "No search terms given"
        outbox = grep_tool.metadata["outbox"]
        outbox.put_action_and_wait_for_response.assert_not_called()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("tool_class", [Grep, GrepLiteral])
    async def test_grep_no_matches_message_shows_cleaned_terms(self, tool_class):
        grep_tool = self._setup_grep_tool_with_mocks("", tool_class)

        result = await grep_tool._arun(keywords="a, b")

        assert result == "No matches found for pattern 'a,b' in '.'."


def test_grep_format_display_message():
    tool = Grep(description="Grep description")

    # Basic test with directory
    input_data = GrepInput(keywords="TODO", search_directory="./src")
    message = tool.format_display_message(input_data)
    expected_message = "Search for 'TODO' in files in './src'"
    assert message == expected_message

    # Test with options
    input_data = GrepInput(
        keywords="TODO", search_directory="./src", case_insensitive=True
    )
    message = tool.format_display_message(input_data)
    expected_message = "Search for 'TODO' in files in './src'"
    assert message == expected_message

    # Test with all options
    input_data = GrepInput(
        keywords="TODO",
        search_directory="./src",
        case_insensitive=True,
    )
    message = tool.format_display_message(input_data)
    expected_message = "Search for 'TODO' in files in './src'"
    assert message == expected_message


def test_grep_format_display_message_no_directory():
    tool = Grep(description="Grep description")

    # Basic test with no directory
    input_data = GrepInput(keywords="TODO", search_directory=None)
    message = tool.format_display_message(input_data)
    expected_message = "Search for 'TODO' in files in 'directory'"
    assert message == expected_message

    # Test with options and no directory
    input_data = GrepInput(
        keywords="TODO", search_directory=None, case_insensitive=True
    )
    message = tool.format_display_message(input_data)
    expected_message = "Search for 'TODO' in files in 'directory'"
    assert message == expected_message


class TestGrepLiteral:
    def test_supersedes_grep(self):
        assert GrepLiteral.supersedes is Grep

    def test_required_capability(self):
        assert GrepLiteral.required_capability == frozenset({"grep_fixed_strings"})

    def test_shares_tool_name_with_grep(self):
        assert GrepLiteral.model_fields["name"].default == "grep"

    def test_only_literal_variant_says_punctuation_is_fine(self):
        literal = GrepLiteralInput.model_fields["keywords"].description
        base = GrepInput.model_fields["keywords"].description

        assert "punctuation is fine" in literal
        assert "Do NOT provide regex expressions" in base
        assert "punctuation" not in base


class TestExtractLinesFromText:
    valid_test_cases = [
        # Single line extraction
        pytest.param(
            {
                "content": "line1\nline2\nline3\nline4\nline5",
                "start_line": 3,
                "end_line": None,
            },
            {
                "lines": "line3",
                "start_line": 3,
                "end_line": 3,
                "total_lines_extracted": 1,
            },
            id="single_line_extraction",
        ),
        # Range extraction
        pytest.param(
            {
                "content": "line1\nline2\nline3\nline4\nline5",
                "start_line": 2,
                "end_line": 4,
            },
            {
                "lines": "line2\nline3\nline4",
                "start_line": 2,
                "end_line": 4,
                "total_lines_extracted": 3,
            },
            id="range_extraction",
        ),
        # Handle content with leading/trailing whitespace
        pytest.param(
            {
                "content": "  line1  \n  line2  \n  line3  ",
                "start_line": 1,
                "end_line": 2,
            },
            {
                "lines": "  line1\n  line2",
                "start_line": 1,
                "end_line": 2,
                "total_lines_extracted": 2,
            },
            id="whitespace_handling",
        ),
    ]

    error_test_cases = [
        # start_line out of range
        pytest.param(
            {
                "content": "line1\nline2\nline3",
                "start_line": 5,
                "end_line": None,
            },
            "start_line 5 is out of range. Content has 3 lines.",
            id="start_line_out_of_range",
        ),
        # end_line out of range
        pytest.param(
            {
                "content": "line1\nline2\nline3",
                "start_line": 1,
                "end_line": 5,
            },
            "end_line 5 is out of range. Content has 3 lines.",
            id="end_line_out_of_range",
        ),
        # end_line less than start_line
        pytest.param(
            {
                "content": "line1\nline2\nline3",
                "start_line": 3,
                "end_line": 1,
            },
            "end_line 1 cannot be less than start_line 3.",
            id="end_line_less_than_start_line",
        ),
        # start_line zero
        pytest.param(
            {
                "content": "line1\nline2\nline3",
                "start_line": 0,
                "end_line": None,
            },
            "start_line 0 is out of range. Content has 3 lines.",
            id="start_line_zero",
        ),
        pytest.param(
            {
                "content": "",
                "start_line": 0,
                "end_line": None,
            },
            "start_line 0 is out of range. Content has 1 lines.",
            id="empty_content",
        ),
    ]

    def _setup_extract_lines_from_text_tool(self) -> ExtractLinesFromText:
        """Helper method to set up ExtractLinesFromText tool.

        Returns:
            Configured ExtractLinesFromText tool instance
        """
        extract_lines_from_text_tool = ExtractLinesFromText()
        extract_lines_from_text_tool.metadata = {}
        return extract_lines_from_text_tool

    @pytest.mark.asyncio
    @pytest.mark.parametrize("params,expected_output", valid_test_cases)
    async def test_extract_lines_from_text_arun_valid(self, params, expected_output):
        """Test valid line extraction scenarios."""
        extract_lines_from_text_tool = self._setup_extract_lines_from_text_tool()

        result = await extract_lines_from_text_tool._arun(**params)

        result_dict = json.loads(result)

        assert result_dict == expected_output

    @pytest.mark.asyncio
    @pytest.mark.parametrize("params,expected_error", error_test_cases)
    async def test_extract_lines_from_text_error_handling(self, params, expected_error):
        """Test error handling for invalid inputs."""
        extract_lines_from_text_tool = self._setup_extract_lines_from_text_tool()

        with pytest.raises(ToolException) as exc_info:
            await extract_lines_from_text_tool._arun(**params)

        assert str(exc_info.value) == expected_error


def test_extract_lines_from_text_format_display_message():
    """Test the display message formatting."""
    tool = ExtractLinesFromText()

    # Test single line extraction message
    input_data = ExtractLinesFromTextInput(content="test content", start_line=5)
    message = tool.format_display_message(input_data)
    expected_message = "Extract line 5 from content"
    assert message == expected_message

    # Test range extraction message
    input_data = ExtractLinesFromTextInput(
        content="test content", start_line=3, end_line=7
    )
    message = tool.format_display_message(input_data)
    expected_message = "Extract lines 3-7 from content"
    assert message == expected_message


@pytest.mark.parametrize("tool_cls", [Grep, GrepLiteral])
def test_grep_does_not_claim_gitignore_is_always_respected(tool_cls):
    description = tool_cls().description
    assert SEARCH_SKIPPED_PATHS_NOTE in description
    assert "respecting .gitignore rules" not in description


class TestGrepClientOwnsPathPolicy:
    """DWS skips its path checks for a client declaring `file_access_policy`."""

    snippets = (
        "Found 2 matches across 2 files\n"
        "/home/u/other/.env:1_1\ntoken=1\n"
        "src/a.py:2_2\ntoken\n"
    )

    @staticmethod
    def _tool(tool_class, response, exclusion_rules=None):
        outbox = MagicMock()
        outbox.put_action_and_wait_for_response = AsyncMock(
            return_value=create_mock_client_event_with_response(response)
        )
        tool = tool_class()
        tool.metadata = {
            "outbox": outbox,
            "project": Project(
                id=1,
                name="p",
                description="p",
                http_url_to_repo="http://example.com/repo.git",
                web_url="http://example.com/repo",
                languages=[],
                exclusion_rules=exclusion_rules,
            ),
        }
        return tool

    @staticmethod
    def _sent_directory(tool):
        call = tool.metadata["outbox"].put_action_and_wait_for_response.call_args
        return call[0][0].grep.search_directory

    @pytest.mark.asyncio
    @pytest.mark.usefixtures("client_owns_path_policy")
    @pytest.mark.parametrize("tool_class", [Grep, GrepLiteral])
    @pytest.mark.parametrize(
        "directory", ["../other", "src/..", "/home/u/other", ".ssh", "src"]
    )
    async def test_on_sends_directory_verbatim_and_logs_nothing(
        self, tool_class, directory
    ):
        tool = self._tool(tool_class, "src/a.py:1_1\ntoken\n")

        with (
            patch.object(search_system, "_security_log") as grep_log,
            patch.object(filesystem, "_security_log") as file_log,
        ):
            await tool._arun(keywords="token", search_directory=directory)

        assert self._sent_directory(tool) == directory
        grep_log.info.assert_not_called()
        file_log.info.assert_not_called()

    @pytest.mark.asyncio
    @pytest.mark.usefixtures("client_owns_path_policy")
    @pytest.mark.parametrize("tool_class", [Grep, GrepLiteral])
    @pytest.mark.parametrize("directory", ["../other", "src/..", "/home/u/../other"])
    async def test_on_dotdot_works_with_project_exclusions(self, tool_class, directory):
        output = (
            "Found 3 matches across 3 files\n"
            "../other/a.py:1_1\ntoken\n"
            "../other/key.pem:2_2\ntoken\n"
            "src/../secrets/b.py:3_3\ntoken\n"
        )
        tool = self._tool(tool_class, output, ["secrets/**", "*.pem"])

        result = await tool._arun(keywords="token", search_directory=directory)

        assert self._sent_directory(tool) == directory
        assert "../other/a.py" in result
        assert "key.pem" not in result
        assert "secrets/b.py" not in result
        assert search_system._HIDDEN_NOTE in result

    @pytest.mark.asyncio
    @pytest.mark.parametrize("tool_class", [Grep, GrepLiteral])
    async def test_off_refuses_dotdot(self, tool_class):
        tool = self._tool(tool_class, "")

        result = await tool._arun(keywords="token", search_directory="../other")

        assert result == "Searching above the current directory is not allowed"
        tool.metadata["outbox"].put_action_and_wait_for_response.assert_not_called()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("tool_class", [Grep, GrepLiteral])
    async def test_off_refuses_absolute_directory(self, tool_class):
        tool = self._tool(tool_class, "")

        with pytest.raises(ToolException, match="Not accessing invalid path"):
            await tool._arun(keywords="token", search_directory="/home/u/other")

        tool.metadata["outbox"].put_action_and_wait_for_response.assert_not_called()

    @pytest.mark.asyncio
    @pytest.mark.usefixtures("client_owns_path_policy")
    @pytest.mark.parametrize("tool_class", [Grep, GrepLiteral])
    async def test_on_keeps_outside_snippets(self, tool_class):
        tool = self._tool(tool_class, self.snippets)

        result = await tool._arun(keywords="token", search_directory="/home/u/other")

        assert result == self.snippets
        assert search_system._HIDDEN_NOTE not in result

    @pytest.mark.asyncio
    @pytest.mark.parametrize("tool_class", [Grep, GrepLiteral])
    async def test_off_drops_outside_snippets(self, tool_class):
        tool = self._tool(tool_class, self.snippets)

        result = await tool._arun(keywords="token")

        assert "/home/u/other/.env" not in result
        assert search_system._HIDDEN_NOTE in result

    unparsed_output = "src/a.py:1_000\n/home/u/other/b.py:token\n"

    @pytest.mark.asyncio
    @pytest.mark.usefixtures("client_owns_path_policy")
    @pytest.mark.parametrize("tool_class", [Grep, GrepLiteral])
    @pytest.mark.parametrize("lsp_version", [None], indirect=True)
    async def test_on_keeps_unparsed_output_with_absolute_path(
        self, lsp_version, tool_class
    ):
        tool = self._tool(tool_class, self.unparsed_output)

        result = await tool._arun(keywords="token")

        assert result == self.unparsed_output

    @pytest.mark.asyncio
    @pytest.mark.parametrize("tool_class", [Grep, GrepLiteral])
    @pytest.mark.parametrize("lsp_version", [None], indirect=True)
    async def test_off_refuses_unparsed_output_with_absolute_path(
        self, lsp_version, tool_class
    ):
        tool = self._tool(tool_class, self.unparsed_output)

        result = await tool._arun(keywords="token")

        assert result == search_system._UNFILTERABLE_MESSAGE

    @pytest.mark.asyncio
    @pytest.mark.usefixtures("client_owns_path_policy")
    @pytest.mark.parametrize("tool_class", [Grep, GrepLiteral])
    async def test_on_project_exclusions_still_apply(self, tool_class):
        output = (
            "Found 2 matches across 2 files\n"
            "/home/u/other/key.pem:1_1\ntoken\n"
            "src/a.py:2_2\ntoken\n"
        )
        tool = self._tool(tool_class, output, ["*.pem"])

        result = await tool._arun(keywords="token")

        assert "key.pem" not in result
        assert "src/a.py" in result
        assert search_system._HIDDEN_NOTE in result

    @pytest.mark.usefixtures("client_owns_path_policy")
    @pytest.mark.parametrize("tool_class", [Grep, GrepLiteral])
    def test_on_description_is_swapped(self, tool_class):
        description = tool_class().description

        assert "`search_directory` may be absolute or relative" in description
        assert "in the given directory.\n" not in description

    @pytest.mark.parametrize("tool_class", [Grep, GrepLiteral])
    def test_off_description_is_unchanged(self, tool_class):
        description = tool_class().description

        assert "through the files in the given directory.\n" in description
        assert "may be absolute" not in description

    _FIELD_OLD = "The relative path of directory in which to search."
    _FIELD_NEW = (
        "The directory in which to search, absolute or relative to the workspace."
    )

    @staticmethod
    def _search_directory_description(tool):
        parameters = convert_to_openai_tool(tool)["function"]["parameters"]
        return parameters["properties"]["search_directory"]["description"]

    @pytest.mark.usefixtures("client_owns_path_policy")
    @pytest.mark.parametrize(
        "tool_class,schema", [(Grep, GrepInput), (GrepLiteral, GrepLiteralInput)]
    )
    def test_on_field_description_is_swapped(self, tool_class, schema):
        description = self._search_directory_description(tool_class())

        assert self._FIELD_NEW in description
        assert self._FIELD_OLD not in description
        assert self._FIELD_OLD in schema.model_fields["search_directory"].description

    @pytest.mark.parametrize("tool_class", [Grep, GrepLiteral])
    def test_off_field_description_is_unchanged(self, tool_class):
        description = self._search_directory_description(tool_class())

        assert self._FIELD_OLD in description
        assert self._FIELD_NEW not in description
