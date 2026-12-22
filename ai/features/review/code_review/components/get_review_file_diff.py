"""Fetch changed files' diffs from a merge request, for a reviewer that is not given the diffs up front."""

import asyncio
import html
import re
from typing import Any, ClassVar, List, Mapping, Optional, Type

from langchain_core.tools import ToolException
from pydantic import BaseModel, Field, PrivateAttr

from ai.features.review.code_review.components.build_review_merge_request_context import (
    BuildReviewMergeRequestContext,
)
from ai.features.review.code_review.components.diff_format import (
    format_plain_file_diffs,
)
from duo_workflow_service.tools.gitlab_resource_input import ProjectResourceInput

__all__ = ["GetReviewFileDiff", "GetReviewFileDiffInput"]


class GetReviewFileDiffInput(ProjectResourceInput):
    """Input schema for fetching the diffs of changed files."""

    merge_request_iid: Optional[int] = Field(
        default=None, description="The internal ID of the project merge request."
    )
    paths: List[str] = Field(
        description="Paths of changed files, as listed in `<changed_files>`. Pass several per call."
    )


# Well below the inherited 1 MiB tool output limit, so a batch is never cut mid-diff by output truncation.
_BATCH_BUDGET_BYTES = 150 * 1024
_MAX_LISTED_LEFT = 10
_MAX_LISTED_UNREAD = 100
# Objections before the review is let through anyway, so a merge request too big to read in full still gets a review.
# Kept below AgentNode._MAX_ANSWER_REJECTIONS: a reviewer that resubmits without reading must get a review, not get
# stuck.
_MAX_OBJECTIONS = 2
# Diff content the reviewer may be required to read. Past it, requiring more would push the context towards its limit,
# so the review is accepted with whatever coverage it has. A 571 KB merge request peaked at 294K tokens.
_DIFF_BUDGET_BYTES = 1200 * 1024
_CHANGED_FILES = re.compile(r"<changed_files>\n(.*?)\n</changed_files>", re.S)


def _changed_files(variables: Mapping[str, Any]) -> list[str]:
    """The paths in the `<changed_files>` list of the merge request context the reviewer was given."""
    value = variables.get("mr_data")
    text = (
        "\n".join(map(str, value))
        if isinstance(value, (list, tuple))
        else str(value or "")
    )
    if "<changed_files>\\n" in text:
        text = text.replace("\\n", "\n")
    block = _CHANGED_FILES.search(text)
    if not block:
        return []
    return [
        html.unescape(line[2:].strip())
        for line in block[1].split("\n")
        if line.startswith("- ")
    ]


class GetReviewFileDiff(BuildReviewMergeRequestContext):
    """Return the diffs of changed files as plain unified diffs.

    Reuses the context tool's fetching and filtering, so a file it would have left out of the context is left out here
    too.
    """

    name: str = "get_review_file_diff"
    allowed_flows: ClassVar[Optional[frozenset[str]]] = frozenset(
        {"standard_code_review"}
    )
    description: str = (
        "Fetch the diffs of files changed in the merge request, as plain unified diffs.\n"
        "Pass several paths from `<changed_files>` per call. Paths that don't fit in one response are listed at\n"
        "the end: fetch them in another call. Each response ends with how many changed files you have left to read.\n"
        "Example: get_review_file_diff(project_id=13, merge_request_iid=9, paths=['app/models/user.rb', 'lib/a.rb'])"
    )
    args_schema: Type[BaseModel] = GetReviewFileDiffInput

    # Paths answered so far in this review, for the progress line. A tool instance lives for one workflow.
    _answered_paths: set[str] = PrivateAttr(default_factory=set)
    # Each merge request's diffs, fetched once per review: every call would otherwise page through all of them.
    _diffs_data: dict[tuple, List[dict]] = PrivateAttr(default_factory=dict)
    # Calls sent in one turn run concurrently: the later ones wait for the first fetch instead of repeating it.
    _diffs_lock: asyncio.Lock = PrivateAttr(default_factory=asyncio.Lock)
    _returned_bytes: int = PrivateAttr(default=0)
    _objections: int = PrivateAttr(default=0)

    async def _execute(self, **kwargs: Any) -> str:
        paths = list(dict.fromkeys(kwargs.get("paths") or []))
        validation_result = self._validate_merge_request_url(
            None, kwargs.get("project_id"), kwargs.get("merge_request_iid")
        )
        if validation_result.errors:
            raise ToolException("; ".join(validation_result.errors))

        key = (validation_result.project_id, validation_result.merge_request_iid)
        async with self._diffs_lock:
            if key not in self._diffs_data:
                self._diffs_data[key] = await self._fetch_mr_diffs(validation_result)
        diffs_data = self._diffs_data[key]
        diffs_and_paths, _ = self._process_filtered_diffs(diffs_data)
        # The same list the context step prints as `<changed_files>`: pure renames have no diff.
        changed_paths = dict.fromkeys(
            [
                *diffs_and_paths,
                *(d.get("new_path") for d in diffs_data if d.get("renamed_file")),
            ]
        )

        parts: List[str] = []
        deferred: List[str] = []
        used = 0
        for path in paths:
            if path not in diffs_and_paths:
                parts.append(
                    f"No reviewable diff for {path}: it is not changed in this merge request, or it is binary, "
                    "generated or excluded."
                )
                self._answered_paths.add(path)
                continue
            block = format_plain_file_diffs({path: diffs_and_paths[path]})
            size = len(block.encode("utf-8"))
            # The first diff is always returned, so one huge file can't block the batch.
            if parts and used + size > _BATCH_BUDGET_BYTES:
                deferred.append(path)
                continue
            parts.append(block)
            used += size
            self._returned_bytes += size
            self._answered_paths.add(path)

        if deferred:
            listed = "\n".join(f"- {path}" for path in deferred)
            parts.append(
                f"Not included, to keep this response within its size limit. Fetch these in another call:\n{listed}"
            )
        parts.append(self._progress(changed_paths))
        return "\n\n".join(parts)

    def _progress(self, changed_paths: dict) -> str:
        left = [path for path in changed_paths if path not in self._answered_paths]
        total = len(changed_paths)
        if not left:
            return f"All {total} changed files read."
        listed = "\n".join(f"- {path}" for path in left[:_MAX_LISTED_LEFT])
        more = (
            f"\n- and {len(left) - _MAX_LISTED_LEFT} more"
            if len(left) > _MAX_LISTED_LEFT
            else ""
        )
        return (
            f"{total - len(left)} of {total} changed files read. {len(left)} left to read before you submit, "
            f"including:\n{listed}{more}"
        )

    def completion_objection(self, variables: Mapping[str, Any]) -> Optional[str]:
        """Hold back a review that hasn't fetched the diff of every file on the `<changed_files>` list.

        The agent calls this when the reviewer submits its findings. Returns the message sent back to the reviewer, or
        ``None`` to accept the review. It accepts anyway after a few objections or once the diff budget is spent.
        """
        required = _changed_files(variables)
        if (
            not required
            or self._objections >= _MAX_OBJECTIONS
            or self._returned_bytes >= _DIFF_BUDGET_BYTES
        ):
            return None
        missing = [path for path in required if path not in self._answered_paths]
        if not missing:
            return None

        self._objections += 1
        listed = "\n".join(f"- {path}" for path in missing[:_MAX_LISTED_UNREAD])
        more = (
            f"\n- and {len(missing) - _MAX_LISTED_UNREAD} more"
            if len(missing) > _MAX_LISTED_UNREAD
            else ""
        )
        return (
            f"Coverage check: you have not read the diff of {len(missing)} of the {len(required)} changed files. "
            f"Fetch them with `{self.name}`, several paths per call, and review them as carefully as the files you "
            f"have already read: investigate what looks wrong before you submit again. Don't fetch files you have "
            f"already read again:\n{listed}{more}"
        )

    def format_display_message(self, args: Any, tool_response: Any = None) -> str:
        return f"Read the diffs of {len(args.paths)} files"
