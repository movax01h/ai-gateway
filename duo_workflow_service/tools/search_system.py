import json
import re
import uuid
from typing import Any, ClassVar, Optional, Type

import gitmatch
import structlog
from langchain_core.tools import ToolException
from packaging.version import Version
from pydantic import BaseModel, Field, model_validator

from contract import contract_pb2
from duo_workflow_service.client_capabilities import client_owns_path_policy
from duo_workflow_service.executor.action import _execute_action
from duo_workflow_service.gitlab.url_parser import GitLabUrlParser
from duo_workflow_service.policies.file_exclusion_policy import FileExclusionPolicy
from duo_workflow_service.policies.tool_call_policy import (
    as_directory,
    file_tool_calls,
)
from duo_workflow_service.tools.duo_base_tool import DuoBaseTool
from duo_workflow_service.tools.filesystem import (
    DEFAULT_CONTEXT_EXCLUSIONS,
    SEARCH_SKIPPED_PATHS_NOTE,
    _author_id,
    _format_no_matches_message,
    apply_client_path_policy_texts,
    validate_file_tool_path,
)
from lib.context import language_server_version

_security_log = structlog.stdlib.get_logger("security")

_OUTPUT_OVERFLOW_MARKER = "stdout maxBuffer length exceeded"
_OUTPUT_OVERFLOW_MESSAGE = (
    "Too many matches to return. Retry with a more distinctive search term,"
    " or set `search_directory` to a narrower directory."
)
# The node executor's result: a "Found N matches" line, then per snippet a `path:start_end` header and its lines.
_RESULT_HEADER = re.compile(
    r"^Found \d+ match(?:es)? across \d+ files?(?: \(showing first \d+\))?$"
)
_SNIPPET_PREFIX = "Snippet: "
_SNIPPET_HEADER = re.compile(r"^(?P<path>.+):(?P<start>\d+)_(?P<end>\d+)$")
# gitlab-lsp in this range sends the snippets without the "Found N matches" line;
# earlier versions send one `path:matched-line` row per match, which can look like a header.
_HEADERLESS_SNIPPETS_FROM = Version("8.51.0")
_HEADERLESS_SNIPPETS_BEFORE = Version("8.77.0")
# The executor cuts a snippet's text at this many UTF-16 units and appends the suffix.
_MAX_SNIPPET_LENGTH = 5000
_TRIMMED_SUFFIX = "... (trimmed)"
_TRUNCATED_FOOTER = "(Results truncated: "
_HIDDEN_NOTE = (
    "Some matches are hidden by the project's file exclusion settings;"
    " searching again will not return them."
)
_UNFILTERABLE_MESSAGE = (
    "Grep results from this client cannot be checked against the project's file exclusion"
    " settings. Use find_files and read_file instead."
)


class GrepInput(BaseModel):
    search_directory: Optional[str] = Field(
        default=".",
        description="The relative path of directory in which to search. Scope this to a specific subdirectory "
        "(e.g. 'src/api', 'pkg/controller') whenever possible instead of '.' to reduce irrelevant results and token usage."
        " A directory that does not exist is reported as an error, but a directory that exists and does not"
        " hold the code returns no matches, which looks the same as the code not existing.",
    )
    keywords: str = Field(
        description="A comma-separated list of keywords for searching relevant snippets."
        " Do NOT provide regex expressions."
        " Every keyword should be either camel-case or snake-case."
        " Examples: 'authentication,login,user_session' or 'LoginComponent,LogoutComponent,Dashboard'"
    )
    case_insensitive: bool = Field(
        default=True,
        description="Whether to ignore letter case. Set false when case distinguishes the thing you"
        " are looking for, such as a constant from a local of the same name.",
    )


_GREP_DIRECTORY_SENTENCE = "in the given directory."
_GREP_CLIENT_POLICY_SENTENCE = "in the given directory. `search_directory` may be absolute or relative to the workspace."


class Grep(DuoBaseTool):
    name: str = "grep"
    description: str = f"""Search code and text content within files across the codebase.

    This tool searches, recursively, through the files {_GREP_DIRECTORY_SENTENCE}
    {SEARCH_SKIPPED_PATHS_NOTE}

    **Primary use cases:**
    Use this search tool for finding:
    - Function definitions, class names, variable usage
    - Code patterns, imports, API calls
    - Error messages, comments, configuration values

    **How to use:**
    - Always scope `search_directory` to a specific subdirectory rather than the repository root '.' whenever known.
    - Provide 3-5 specific keywords per search to maximize precision and minimize irrelevant results.
    - Avoid long iterative trial-and-error grep chains; use `find_files` to locate relevant files or directories first.
    - Terms in one call are pooled and ranked together, so group terms that answer the same question.
    - Call this tool in parallel when you have several independent questions; do not spend a turn on
        each one in sequence.

    **Output structure:**
    - Matches are ranked for relevance across the whole result set and the top 100 snippets are returned,
        so a rare term outweighs a common one and results are not grouped by file
    - At most 5 matches per file survive to ranking, so a file that uses a term heavily is represented
        by a sample of its matches rather than all of them; read the file when the snippets do not settle it
    - Snippets include start and end line numbers for each match, where the first line of a file is line 1

    **Don't use this for:**
    - Finding files by name patterns (use find_files instead)
    - Listing directory contents (use list_dir instead)
    """
    args_schema: Type[BaseModel] = GrepInput

    @model_validator(mode="after")
    def _gate_client_path_policy_description(self) -> "Grep":
        apply_client_path_policy_texts(
            self,
            (_GREP_DIRECTORY_SENTENCE, _GREP_CLIENT_POLICY_SENTENCE),
            field_swaps={
                "search_directory": (
                    "The relative path of directory in which to search.",
                    "The directory in which to search, absolute or relative to the workspace.",
                )
            },
        )
        return self

    def _tool_call_descriptions(self, kwargs: dict[str, Any]) -> list[dict[str, Any]]:
        path = as_directory(kwargs.get("search_directory") or ".")

        return file_tool_calls(self.name, "read", [path])

    async def _execute(
        self,
        keywords: str,
        search_directory: str = ".",
        case_insensitive: bool = True,
    ) -> str:
        """Execute the standard grep command with the specified parameters."""
        search_directory = search_directory or "."
        if ".." in search_directory and not client_owns_path_policy():
            return "Searching above the current directory is not allowed"

        if search_directory not in ("", ".", "./"):
            policy = FileExclusionPolicy(self.project)
            # Directory rules such as `secrets/` match the files under it, not the bare name.
            child = search_directory.rstrip("/") + "/_"
            if not (policy.is_allowed(search_directory) and policy.is_allowed(child)):
                self._log_refusal("excluded_directory", search_directory)
                return FileExclusionPolicy.format_llm_exclusion_message(
                    [search_directory]
                )
            try:
                validate_file_tool_path(search_directory)
            except ToolException:
                # Without file_access_policy only; the denylist also rejects every absolute path.
                self._log_refusal("denylisted_directory", search_directory)
                raise

        # Executors split on ","; an empty term matches every line, and not all trim.
        terms = [term.strip() for term in keywords.split(",")]
        keywords = ",".join(term for term in terms if term)
        if not keywords:
            return "No search terms given"

        try:
            result = await _execute_action(
                self.metadata,  # type: ignore
                contract_pb2.Action(
                    grep=contract_pb2.Grep(
                        pattern=keywords,
                        search_directory=search_directory,
                        case_insensitive=case_insensitive,
                    )
                ),
            )
        except ToolException as e:
            # The executor fails the whole search when ripgrep's output exceeds its buffer.
            if _OUTPUT_OVERFLOW_MARKER in str(e):
                raise ToolException(_OUTPUT_OVERFLOW_MESSAGE) from e
            raise

        if (
            "No such file or directory" in result
            or "exit status 1" in result
            or result == ""
        ):
            return _format_no_matches_message(keywords, search_directory)

        # The repository root is reported as no directory in security events.
        directory = None if search_directory in ("", ".", "./") else search_directory
        return self._drop_excluded(result, directory)

    def _drop_excluded(self, result: str, directory: Optional[str] = None) -> str:
        """Drop snippets of files excluded by the project's Duo context exclusions or the defaults."""
        lines = result.split("\n")
        start = 1 if _RESULT_HEADER.match(lines[0]) else 0
        if not start and not (
            _sends_headerless_snippets() and _SNIPPET_HEADER.match(lines[0])
        ):
            return self._unparsed(result, lines, directory)
        policy = FileExclusionPolicy(self.project)
        kept, hidden, i = lines[:start], 0, start
        while i < len(lines):
            match = _SNIPPET_HEADER.match(lines[i])
            if not match and not _is_tail(lines[i:], start):
                return self._unparsed(result, lines, directory)
            block = [lines[i]]
            if match:
                for _ in range(int(match["end"]) - int(match["start"]) + 1):
                    if i + len(block) >= len(lines):
                        break
                    block.append(lines[i + len(block)])
                    if _is_trimmed("\n".join(block[1:])):
                        break
            i += len(block)
            if match and not self._is_allowed(policy, match["path"]):
                hidden += 1
                continue
            kept.extend(block)
        if not hidden:
            return result
        self._log_refusal("excluded_matches_hidden", directory, hidden=hidden)
        body = "\n".join(kept).rstrip("\n")
        return f"{body}\n{_HIDDEN_NOTE}\n".lstrip("\n")

    def _unparsed(
        self, result: str, lines: list[str], directory: Optional[str] = None
    ) -> str:
        allowed, denylisted = self._unparsed_allowed(lines)
        if allowed:
            return result
        self._log_refusal("unfilterable_output", directory, denylisted=denylisted)
        return _UNFILTERABLE_MESSAGE

    def _log_refusal(
        self,
        reason: str,
        directory: Optional[str] = None,
        hidden: int = 0,
        denylisted: bool = False,
    ) -> None:
        """Security event for a refused or filtered search; no contents or matched paths.

        Under ``file_access_policy`` the path checks are skipped, so ``denylisted_directory`` never
        fires and ``unfilterable_output`` is always a ``security.control`` event.

        Same shape as ``_log_write_denied_outside_allowlist``; the ``event_type`` values
        are provisional, pending a taxonomy agreed with Security Logging.

        ``unfilterable_output`` is a ``security.policy_violation`` only when a real
        denylisted path caused it: ``denylisted`` is ``True`` when a path line of the output
        (see ``_unparsed_allowed``; content lines of a snippet don't count) matches
        ``DEFAULT_CONTEXT_EXCLUSIONS`` itself, such as ``.env``. Every other
        ``unfilterable_output`` refusal is a ``security.control`` event: every refusal in a
        project with ``exclusion_rules`` (Grep can't check the client's output format against
        them), and a refusal without rules where a content line merely fails the path checks,
        for example ``import x from '../lib'`` with its ``..`` or a leading ``/``.
        """
        web_url = self.project.get("web_url") if self.project else None
        event_type = (
            "security.control.search_unfilterable_output"
            if reason == "unfilterable_output" and not denylisted
            else "security.policy_violation.search_excluded_path"
        )
        _security_log.info(
            "Grep refused or hid results under file exclusions",
            id=str(uuid.uuid4()),
            event_type=event_type,
            author_id=_author_id(),
            entity_type="Project",
            entity_id=self.project.get("id") if self.project else None,
            entity_path=(
                GitLabUrlParser.project_path_from_web_url(
                    web_url, self.gitlab_relative_url_root
                )
                if web_url
                else None
            ),
            target_type="directory",
            target_details=directory,
            details={
                "outcome": "failure",
                "provider": "duo_workflow_service",
                "reason": reason,
                "hidden_matches": hidden,
            },
            gitlab={"control_name": "duo_context_exclusions", "control_type": "policy"},
        )

    def _unparsed_allowed(self, lines: list[str]) -> tuple[bool, bool]:
        """Output in another format passes only when no exclusion can apply to it.

        Returns ``(allowed, denylisted)``. ``allowed`` is checked on every line.
        ``denylisted`` is computed only on refusal, and is ``True`` only when, without
        ``exclusion_rules``, the path of a path line matches ``DEFAULT_CONTEXT_EXCLUSIONS``
        itself; traversal or absolute-path failures alone don't count. Path lines are:

        - the ``Snippet: `` lines, if any line starts with it (Go executor format);
        - else the ``_SNIPPET_HEADER`` lines, if any line matches it and the output is in
        the snippet format (``_RESULT_HEADER`` on the first line, or a language server
        version that sends headerless snippets; partial-parse fallback);
        - else every line (plain ``path:matched-line`` rows, where a row can merely look
        like a snippet header, for example ``timeout:30_000``).

        Content lines of a snippet, such as the ``.env`` line of a ``.gitignore`` snippet,
        are not paths and can't make the refusal a denylist violation.
        """
        if lines[0].startswith("No matches found"):
            return True, False
        if self.project and self.project.get("exclusion_rules"):
            return False, False
        # Older formats start each line with the path (`path:text`, `Snippet: path?...`).
        paths = self._leading_paths(lines)
        if all(_passes_default_exclusions(p) for p in paths):
            return True, False
        path_lines = [line for line in lines if line.startswith(_SNIPPET_PREFIX)]
        if not path_lines and (
            _RESULT_HEADER.match(lines[0]) or _sends_headerless_snippets()
        ):
            path_lines = [line for line in lines if _SNIPPET_HEADER.match(line)]
        path_lines = path_lines or lines
        denylisted = any(
            _matches_default_denylist(p) for p in self._leading_paths(path_lines)
        )
        return False, denylisted

    @staticmethod
    def _leading_paths(lines: list[str]) -> list[str]:
        leading = (
            re.split(r"[:?]", line.removeprefix(_SNIPPET_PREFIX))[0] for line in lines
        )
        return [p for p in leading if p]

    @staticmethod
    def _is_allowed(policy: FileExclusionPolicy, path: str) -> bool:
        return _passes_default_exclusions(path) and policy.is_allowed(path)

    def format_display_message(
        self, args: GrepInput, _tool_response: Any = None
    ) -> str:
        if not (search_dir := args.search_directory):
            search_dir = "directory"
        message = f"Search for '{args.keywords}' in files in '{search_dir}'"
        return message


def _is_tail(rest: list[str], has_result_header: int) -> bool:
    """The final empty line, or the truncation footer the executor adds after the last snippet."""
    if rest == [""]:
        return True
    return (
        bool(has_result_header)
        and rest[0].startswith(_TRUNCATED_FOOTER)
        and rest[1:] in ([], [""])
    )


def _sends_headerless_snippets() -> bool:
    lsp_version = language_server_version.get()
    return lsp_version is not None and (
        _HEADERLESS_SNIPPETS_FROM <= lsp_version.version < _HEADERLESS_SNIPPETS_BEFORE
    )


def _passes_default_exclusions(path: str) -> bool:
    # Always True under file_access_policy: the client owns path policy.
    try:
        validate_file_tool_path(path)
    except ToolException:
        return False
    return True


def _matches_default_denylist(path: str) -> bool:
    """True when the path itself matches the denylist, not when it only fails the path checks."""
    path = path.replace("\\", "/")
    while path.startswith("./"):
        path = path.replace("./", "", 1)
    try:
        return any(
            bool(DEFAULT_CONTEXT_EXCLUSIONS.match(candidate))
            for candidate in (path, path.lower())
        )
    except gitmatch.InvalidPathError:
        return False


def _is_trimmed(content: str) -> bool:
    """True only where the executor trimmed: the suffix right after the length limit."""
    text = content.removesuffix(_TRIMMED_SUFFIX)
    return text != content and len(text.encode("utf-16-le")) // 2 >= _MAX_SNIPPET_LENGTH


class GrepLiteralInput(GrepInput):
    keywords: str = Field(
        description="A comma-separated list of literal strings to search for. Each one is matched"
        " literally, so punctuation is fine and no escaping is needed, but a comma cannot appear"
        " inside a term because it separates them. Spaces around each term are ignored."
        " Results pool every term together, so use one call for terms you want ranked against each other and separate parallel calls for unrelated"
        " questions. Examples: 'authentication,login,user_session' or 'LoginComponent,Dashboard'"
    )


class GrepLiteral(Grep):
    """Grep for clients whose executor matches terms literally.

    Older executors pass each term to ripgrep as a regex, so telling the model punctuation is safe would make a term
    like `foo(` fail the whole call on them.
    """

    args_schema: Type[BaseModel] = GrepLiteralInput
    supersedes: ClassVar[Optional[Type[DuoBaseTool]]] = Grep
    required_capability: ClassVar[frozenset[str]] = frozenset({"grep_fixed_strings"})


class ExtractLinesFromTextInput(BaseModel):
    content: str = Field(description="The content string separated by '\\n' characters")
    start_line: int = Field(description="The starting line number (1-indexed)")
    end_line: Optional[int] = Field(
        default=None,
        description="The ending line number (1-indexed). If None, only returns the start_line",
    )


class ExtractLinesFromText(DuoBaseTool):
    name: str = "extract_lines_from_text"
    description: str = """Extract specific lines from a text content.

    The tool extracts lines from a large string content that is separated by '\\n' characters.
    It returns the exact block of lines starting from start_line and ending at end_line.

    Line numbers are 1-indexed (first line is line 1).

    For example:
    - Get a single line (line 5):
        extract_lines_from_text(
            content="line1\\nline2\\nline3\\nline4\\nline5\\nline6",
            start_line=5
        )

    - Get a range of lines (lines 3 to 5):
        extract_lines_from_text(
            content="line1\\nline2\\nline3\\nline4\\nline5\\nline6",
            start_line=3,
            end_line=5
        )
    """
    args_schema: Type[BaseModel] = ExtractLinesFromTextInput

    async def _execute(self, **kwargs: Any) -> str:
        content = kwargs.pop("content")
        start_line = kwargs.pop("start_line")
        end_line = kwargs.pop("end_line", None)

        lines = content.split("\n")
        total_lines = len(lines)

        if start_line < 1 or start_line > total_lines:
            raise ToolException(
                f"start_line {start_line} is out of range. Content has {total_lines} lines."
            )

        # If end_line is not provided, just return the start_line
        if end_line is None:
            result_lines = [lines[start_line - 1]]
        else:
            if end_line < 1 or end_line > total_lines:
                raise ToolException(
                    f"end_line {end_line} is out of range. Content has {total_lines} lines."
                )

            if end_line < start_line:
                raise ToolException(
                    f"end_line {end_line} cannot be less than start_line {start_line}."
                )

            result_lines = lines[start_line - 1 : end_line]

        result_lines = [line.rstrip() for line in result_lines]

        extracted_snippet = "\n".join(result_lines)

        return json.dumps(
            {
                "lines": extracted_snippet,
                "start_line": start_line,
                "end_line": end_line if end_line else start_line,
                "total_lines_extracted": len(result_lines),
            }
        )

    def format_display_message(
        self, args: ExtractLinesFromTextInput, _tool_response: Any = None
    ) -> str:
        if args.end_line:
            return f"Extract lines {args.start_line}-{args.end_line} from content"
        return f"Extract line {args.start_line} from content"
