#!/usr/bin/env python
"""Check that a merge request can merge on one of its MR pipelines.

The merge train runs `feature-tests` and this check instead of the full suite.
It passes when any MR pipeline in this project that is not a merge train pipeline
is a merged results pipeline built from the MR's current head, succeeded, and is
younger than ``PIPELINE_FRESHNESS_THRESHOLD_HOURS``. Accepting any of them, not
only the newest, means a new MR pipeline started during the train does not drop
the MR. Based on `gitlab-org/gitlab`'s ``scripts/pipeline/pre_merge_checks.rb``.
"""

import json
import os
import re
import sys
import urllib.request
from collections.abc import Callable
from datetime import datetime, timezone
from typing import Any

_MERGE_TRAIN_REF_RE = re.compile(r"^refs/merge-requests/\d+/train$")
_DEFAULT_THRESHOLD_HOURS = 24.0
RERUN_HINT = (
    "Kick off a new MR pipeline, then add the merge request to the merge train again."
)
_RED, _GREEN, _RESET = "\033[31m", "\033[32m", "\033[0m"


def mr_pipelines(pipelines: list[dict], project_id: str) -> list[dict]:
    """Return the pipelines in the project that are not merge train pipelines."""
    return [
        p
        for p in pipelines
        if str(p["project_id"]) == project_id
        and not _MERGE_TRAIN_REF_RE.match(p["ref"])
    ]


def check(
    pipeline: dict,
    parents_of: Callable[[str], list[str]],
    iid: str,
    head_sha: str,
    threshold_hours: float,
    now: datetime,
) -> str | None:
    """Return why this pipeline does not let the MR merge, or None when it does.

    ``parents_of`` looks up the parents of the pipeline's merge commit. It runs
    last, so pipelines that fail the other checks cost no API call.
    """
    url = pipeline["web_url"]
    if pipeline["ref"] != f"refs/merge-requests/{iid}/merge":
        return f"Pipeline {url} is not a merged results pipeline ({pipeline['ref']})."
    if pipeline["status"] != "success":
        return f"Pipeline {url} is {pipeline['status']}, not success."

    created = datetime.fromisoformat(pipeline["created_at"].replace("Z", "+00:00"))
    age_hours = (now - created).total_seconds() / 3600
    if age_hours >= threshold_hours:
        return (
            f"Pipeline {url} is {age_hours:.1f} hours old, over the "
            f"{threshold_hours:g} hour limit."
        )

    if head_sha not in parents_of(pipeline["sha"]):
        return f"Pipeline {url} did not test the current head {head_sha}."

    return None


def check_any(
    pipelines: list[dict],
    parents_of: Callable[[str], list[str]],
    iid: str,
    head_sha: str,
    threshold_hours: float,
    now: datetime,
) -> str | None:
    """Return None when any pipeline lets the MR merge, or why the newest does not."""
    newest_error = None
    for pipeline in pipelines:
        error = check(pipeline, parents_of, iid, head_sha, threshold_hours, now)
        if error is None:
            return None
        newest_error = newest_error or error
    return newest_error or "No MR pipeline found."


def get_json(url: str) -> Any:
    """Return the decoded JSON body of a GET request to ``url``.

    Sends ``GITLAB_API_TOKEN`` when it is set, so the calls count against that
    token's rate limit instead of the shared limit for the runner's IP address.
    """
    request = urllib.request.Request(url)
    # pylint: disable-next=direct-environment-variable-reference
    token = os.environ.get("GITLAB_API_TOKEN")
    if token:
        request.add_header("PRIVATE-TOKEN", token)
    with urllib.request.urlopen(request, timeout=30) as response:  # nosec B310
        return json.load(response)


def main() -> int:
    """Run the check for the current merge train job and return its exit code."""
    # pylint: disable=direct-environment-variable-reference
    api = f"{os.environ['CI_API_V4_URL']}/projects/{os.environ['CI_PROJECT_ID']}"
    project_id = os.environ["CI_PROJECT_ID"]
    iid = os.environ["CI_MERGE_REQUEST_IID"]
    head_sha = os.environ["CI_MERGE_REQUEST_SOURCE_BRANCH_SHA"]
    threshold = float(
        os.environ.get("PIPELINE_FRESHNESS_THRESHOLD_HOURS", _DEFAULT_THRESHOLD_HOURS)
    )
    # pylint: enable=direct-environment-variable-reference

    pipelines = mr_pipelines(
        get_json(f"{api}/merge_requests/{iid}/pipelines?per_page=20"), project_id
    )

    def parents_of(sha: str) -> list[str]:
        return get_json(f"{api}/repository/commits/{sha}")["parent_ids"]

    error = check_any(
        pipelines, parents_of, iid, head_sha, threshold, datetime.now(timezone.utc)
    )
    if error:
        print(f"{_RED}{error}\n\n{RERUN_HINT}{_RESET}")
        return 1

    print(
        f"{_GREEN}An MR pipeline tested the current head, is fresh and passed.{_RESET}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
