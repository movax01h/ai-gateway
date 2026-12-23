"""Fetch changed files' diffs from a merge request, for a reviewer that is not given the diffs up front."""

import asyncio
import re
from dataclasses import dataclass, field
from typing import (
    Annotated,
    Any,
    ClassVar,
    Dict,
    Iterable,
    List,
    Mapping,
    Optional,
    Sequence,
    Type,
)

import structlog
from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
from langchain_core.tools import InjectedToolArg, ToolException
from pydantic import BaseModel, Field, PrivateAttr

from ai.features.review.code_review.components.build_review_merge_request_context import (
    BuildReviewMergeRequestContext,
)
from ai.features.review.code_review.components.diff_format import (
    format_plain_file_diffs,
)
from duo_workflow_service.tools.gitlab_resource_input import ProjectResourceInput

logger = structlog.stdlib.get_logger(__name__)

__all__ = ["GetReviewFileDiff", "GetReviewFileDiffInput"]


class GetReviewFileDiffInput(ProjectResourceInput):
    """Input schema for fetching the diffs of changed files."""

    merge_request_iid: Optional[int] = Field(
        default=None, description="The internal ID of the project merge request."
    )
    paths: List[str] = Field(
        default_factory=list,
        description="Paths of changed files, as listed in `<changed_files>`. Pass several per call.",
    )
    # Set by the flow's step after the review, never by the reviewer.
    coverage_report: Annotated[bool, InjectedToolArg] = Field(
        default=False,
        description="If True, return which changed files were not read in this review instead of any diffs.",
    )
    # The reviewer's conversation, which the flow's step passes with `coverage_report`.
    review_history: Annotated[Optional[List[Any]], InjectedToolArg] = Field(
        default=None,
        description="The reviewer's messages, to count the diffs it fetched before a reconnect.",
    )


# Well below the inherited 1 MiB tool output limit, so a batch is never cut mid-diff by output truncation.
_BATCH_BUDGET_BYTES = 150 * 1024
_MAX_LISTED_LEFT = 10
_MAX_LISTED_UNREAD = 100
# Unread paths handed to the publish step, which names them in the review.
_MAX_REPORTED_UNREAD = 20
# Objections before the review is let through anyway, so a merge request too big to read in full still gets a review.
# Kept below AgentNode._MAX_ANSWER_REJECTIONS: a reviewer that resubmits without reading must get a review, not get
# stuck.
_MAX_OBJECTIONS = 2
# Diff content the reviewer may be required to read. Past it, requiring more would push the context towards its limit,
# so the review is accepted with whatever coverage it has. A 571 KB merge request peaked at 294K tokens.
_DIFF_BUDGET_BYTES = 1200 * 1024


# Every response that returned diffs ends with a progress line. A failed call has none.
_PROGRESS = re.compile(r"(?:All \d+|\d+ of \d+) changed files read\.")
_OBJECTION_PREFIX = "Coverage check:"


@dataclass(frozen=True)
class _ReviewFiles:
    """A merge request's changed files, sorted once per review."""

    # The reviewable diffs, by path.
    diffs: Dict[str, str]
    # The files the reviewer has to read: the list the context step prints as `<changed_files>`.
    required: List[str]


@dataclass(frozen=True)
class _Batch:
    """What one call returns for the paths it was asked for."""

    parts: List[str]
    answered: List[str]
    # Diff content only, which is what counts towards the diff budget.
    diff_bytes: int


@dataclass
class _Tally:
    """What a review has read so far, and how often the coverage check held it back."""

    read: set[str] = field(default_factory=set)
    # Diff content only, which is what counts towards the diff budget.
    returned_bytes: int = 0
    objections: int = 0


def _plan_batch(paths: Iterable[str], diffs: Mapping[str, str]) -> _Batch:
    """Decide what a call for these paths returns.

    A call's response is built from this, and the coverage report runs it again for each call in the reviewer's
    conversation, so both count the same paths and bytes without reading a response back.
    """
    parts: List[str] = []
    answered: List[str] = []
    deferred: List[str] = []
    diff_bytes = 0
    for path in dict.fromkeys(paths):
        if path not in diffs:
            parts.append(
                f"No reviewable diff for {path}: it is not changed in this merge request, or it is binary, "
                "generated or excluded."
            )
            answered.append(path)
            continue
        block = format_plain_file_diffs({path: diffs[path]})
        size = len(block.encode("utf-8"))
        # The first diff is always returned, so one huge file can't block the batch.
        if parts and diff_bytes + size > _BATCH_BUDGET_BYTES:
            deferred.append(path)
            continue
        parts.append(block)
        diff_bytes += size
        answered.append(path)

    if deferred:
        listed = "\n".join(f"- {path}" for path in deferred)
        parts.append(
            "Not included, to keep this response within its size limit. Fetch these in another call:\n"
            f"{listed}"
        )
    return _Batch(parts=parts, answered=answered, diff_bytes=diff_bytes)


# An empty list as the context step prints it. A step's response can reach the prompt inputs with its newlines escaped.
_NO_CHANGED_FILES = re.compile(r"<changed_files>(?:\s|\\n)*</changed_files>")


def _lists_no_changed_files(variables: Mapping[str, Any]) -> bool:
    """Whether the merge request context the reviewer was given says no file is there to review."""
    value = variables.get("mr_data")
    text = (
        "\n".join(map(str, value))
        if isinstance(value, (list, tuple))
        else str(value or "")
    )
    return bool(_NO_CHANGED_FILES.search(text))


def _review_key(project_id: Any, merge_request_iid: Any) -> tuple[str, str]:
    # The flow passes a merge request's ids as strings and the reviewer as numbers.
    return str(project_id), str(merge_request_iid)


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

    # Each merge request's tally, for the check made when the reviewer submits. The reviewer's toolset holds a copy
    # of this tool that shares this dict, so the flow's step sees the same tallies. A review that reconnects goes on
    # with empty ones, and a long conversation is compacted, so the coverage report takes whichever of the tally
    # and the reviewer's conversation shows more.
    _tallies: dict[tuple, _Tally] = PrivateAttr(default_factory=dict)
    # Each merge request's files, fetched once per review: every call would otherwise page through all the diffs.
    _files: dict[tuple, _ReviewFiles] = PrivateAttr(default_factory=dict)
    # Calls sent in one turn run concurrently: the later ones wait for the first fetch instead of repeating it.
    _files_lock: asyncio.Lock = PrivateAttr(default_factory=asyncio.Lock)

    async def _execute(self, **kwargs: Any) -> Any:
        validation_result = self._validate_merge_request_url(
            None, kwargs.get("project_id"), kwargs.get("merge_request_iid")
        )
        if validation_result.errors:
            raise ToolException("; ".join(validation_result.errors))

        key = _review_key(
            validation_result.project_id, validation_result.merge_request_iid
        )
        async with self._files_lock:
            if key not in self._files:
                self._files[key] = self._sort_files(
                    await self._fetch_mr_diffs(validation_result)
                )
        if kwargs.get("coverage_report"):
            return self._coverage_report(key, kwargs.get("review_history") or [])

        batch = _plan_batch(kwargs.get("paths") or [], self._files[key].diffs)
        tally = self._tallies.setdefault(key, _Tally())
        tally.read.update(batch.answered)
        tally.returned_bytes += batch.diff_bytes
        return "\n\n".join([*batch.parts, self._progress(key)])

    def _sort_files(self, diffs_data: List[dict]) -> _ReviewFiles:
        diffs, _ = self._process_filtered_diffs(diffs_data)
        # Pure renames have no diff, and are on the changed-files list all the same.
        renamed = [
            d["new_path"]
            for d in diffs_data
            if d.get("renamed_file") and d.get("new_path")
        ]
        return _ReviewFiles(
            diffs=diffs, required=list(dict.fromkeys([*diffs, *renamed]))
        )

    def _count_from_history(self, history: Sequence[BaseMessage], key: tuple) -> _Tally:
        """The tally that the reviewer's conversation shows."""
        requested: dict[Optional[str], Any] = {}
        seen = _Tally()
        for message in history:
            if isinstance(message, AIMessage):
                for call in message.tool_calls:
                    args = call.get("args") or {}
                    # The flow pins the reviewer's calls to this merge request's project, whatever project it passed.
                    if (
                        call["name"] == self.name
                        and str(args.get("merge_request_iid")) == key[1]
                    ):
                        requested[call.get("id")] = args.get("paths") or []
            elif isinstance(message, ToolMessage):
                text = str(message.content)
                if text.startswith(_OBJECTION_PREFIX):
                    seen.objections += 1
                elif message.tool_call_id in requested and _PROGRESS.search(text):
                    batch = _plan_batch(
                        requested[message.tool_call_id], self._files[key].diffs
                    )
                    seen.read.update(batch.answered)
                    seen.returned_bytes += batch.diff_bytes
        return seen

    def _unread(self, key: tuple) -> List[str]:
        read = self._tallies.get(key, _Tally()).read
        return [path for path in self._files[key].required if path not in read]

    def _progress(self, key: tuple) -> str:
        left = self._unread(key)
        total = len(self._files[key].required)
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
        """Hold back a review that hasn't fetched the diff of every changed file.

        The agent calls this when the reviewer submits its findings. Returns the message sent back to the reviewer, or
        ``None`` to accept the review. It accepts anyway after a few objections or once the diff budget is spent.
        """
        project_id = variables.get("project_id")
        merge_request_iid = variables.get("merge_request_iid")
        if project_id is None or merge_request_iid is None:
            logger.warning(
                "Review coverage check skipped: the reviewer's inputs don't name the merge request",
                missing_inputs=[
                    name
                    for name in ("project_id", "merge_request_iid")
                    if variables.get(name) is None
                ],
            )
            return None
        key = _review_key(project_id, merge_request_iid)
        tally = self._tallies.setdefault(key, _Tally())
        if (
            tally.objections >= _MAX_OBJECTIONS
            or tally.returned_bytes >= _DIFF_BUDGET_BYTES
        ):
            return None

        if key not in self._files:
            # With nothing on the list the reviewer has no diff to fetch. Any other context gets the objection, so
            # a list this can't read holds the review back instead of letting it through.
            if _lists_no_changed_files(variables):
                return None
            tally.objections += 1
            return (
                f"{_OBJECTION_PREFIX} you have not read the diff of any changed file. Fetch the files on the "
                f"`<changed_files>` list with `{self.name}`, with project_id={project_id} and "
                f"merge_request_iid={merge_request_iid} and several paths per call, and review them before you "
                "submit again."
            )
        missing = self._unread(key)
        if not missing:
            return None

        tally.objections += 1
        listed = "\n".join(f"- {path}" for path in missing[:_MAX_LISTED_UNREAD])
        more = (
            f"\n- and {len(missing) - _MAX_LISTED_UNREAD} more"
            if len(missing) > _MAX_LISTED_UNREAD
            else ""
        )
        return (
            f"{_OBJECTION_PREFIX} you have not read the diff of {len(missing)} of the "
            f"{len(self._files[key].required)} changed files. "
            f"Fetch them with `{self.name}`, several paths per call, and review them as carefully as the files you "
            f"have already read: investigate what looks wrong before you submit again. Don't fetch files you have "
            f"already read again:\n{listed}{more}"
        )

    def _coverage_report(
        self, key: tuple, history: Sequence[BaseMessage]
    ) -> Dict[str, Any]:
        """Which changed files the finished review did not read, for the publish step and the logs."""
        seen = self._count_from_history(history, key)
        held = self._tallies.get(key, _Tally())
        read = seen.read | held.read
        returned_bytes = max(seen.returned_bytes, held.returned_bytes)
        objections = max(seen.objections, held.objections)
        required = self._files[key].required
        total = len(required)
        unread = [path for path in required if path not in read]
        if not unread:
            stop_reason = "complete"
        elif returned_bytes >= _DIFF_BUDGET_BYTES:
            stop_reason = "size_budget"
        elif objections >= _MAX_OBJECTIONS:
            stop_reason = "objection_limit"
        else:
            # The reviewer ended on a turn the coverage check doesn't hold back, such as a wrap-up.
            stop_reason = "not_enforced"

        logger.info(
            "Review coverage",
            project_id=key[0],
            merge_request_iid=key[1],
            files_total=total,
            files_read=total - len(unread),
            objections=objections,
            returned_bytes=returned_bytes,
            stop_reason=stop_reason,
        )
        return {
            "partial": bool(unread),
            "total_files": total,
            "unread_count": len(unread),
            "unread_files": unread[:_MAX_REPORTED_UNREAD],
            "stop_reason": stop_reason,
        }

    def format_display_message(self, args: Any, tool_response: Any = None) -> str:
        if args.coverage_report:
            return "Check that every changed file was read"
        return f"Read the diffs of {len(args.paths)} files"
