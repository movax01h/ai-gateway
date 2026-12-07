import io
from datetime import datetime, timedelta, timezone

import pytest

from scripts import pre_merge_checks
from scripts.pre_merge_checks import RERUN_HINT, check, check_any, mr_pipelines

NOW = datetime(2026, 11, 24, 12, 0, tzinfo=timezone.utc)
HEAD = "head-sha"
PARENTS = ["main-sha", HEAD]


def pipeline(
    ref="refs/merge-requests/1/merge",
    status="success",
    created_at="2026-11-24T10:00:00Z",
    project_id=39903947,
    sha="merge-sha",
):
    return {
        "ref": ref,
        "status": status,
        "created_at": created_at,
        "project_id": project_id,
        "sha": sha,
        "web_url": "https://gitlab.com/p/1",
    }


def parents(*shas):
    return lambda _sha: list(shas)


def test_mr_pipelines_skips_merge_train_and_fork_pipelines():
    train = pipeline(ref="refs/merge-requests/1/train")
    fork = pipeline(project_id=1)
    mr = pipeline()

    assert mr_pipelines([train, fork, mr], "39903947") == [mr]


def test_check_passes_for_a_fresh_successful_pipeline_on_the_current_head():
    assert check(pipeline(), parents(*PARENTS), "1", HEAD, 24, NOW) is None


@pytest.mark.parametrize(
    ("candidate", "merge_parents", "expected"),
    [
        (pipeline(ref="refs/heads/feature"), PARENTS, "not a merged results pipeline"),
        (pipeline(), ["main-sha", "old-head"], "did not test the current head"),
        (pipeline(status="failed"), PARENTS, "is failed, not success"),
        (
            pipeline(created_at="2026-11-23T11:00:00Z"),
            PARENTS,
            "25.0 hours old, over the 24 hour limit",
        ),
        (
            pipeline(created_at="2026-11-23T12:00:00Z"),
            PARENTS,
            "24.0 hours old, over the 24 hour limit",
        ),
    ],
)
def test_check_fails(candidate, merge_parents, expected):
    assert expected in check(candidate, parents(*merge_parents), "1", HEAD, 24, NOW)


def test_check_passes_just_under_the_limit_with_fractional_seconds():
    candidate = pipeline(created_at="2026-11-23T12:00:00.123Z")

    assert check(candidate, parents(*PARENTS), "1", HEAD, 24, NOW) is None


def test_check_skips_the_commit_lookup_for_a_failed_pipeline():
    def no_lookup(_sha):
        raise AssertionError("looked up a commit")

    assert "not success" in check(
        pipeline(status="failed"), no_lookup, "1", HEAD, 24, NOW
    )


def test_check_any_passes_on_an_older_good_pipeline_behind_a_running_one():
    running = pipeline(status="running", sha="new-merge-sha")
    good = pipeline(sha="old-merge-sha")

    assert check_any([running, good], parents(*PARENTS), "1", HEAD, 24, NOW) is None


def test_check_any_reports_the_newest_pipeline_when_none_pass():
    newest = pipeline(status="running")
    older = pipeline(status="failed")

    assert "is running, not success" in check_any(
        [newest, older], parents(*PARENTS), "1", HEAD, 24, NOW
    )


def test_check_any_fails_without_pipelines():
    assert check_any([], parents(), "1", HEAD, 24, NOW) == "No MR pipeline found."


@pytest.mark.parametrize(("token", "expected"), [("secret", "secret"), (None, None)])
def test_get_json_sends_the_api_token_when_set(monkeypatch, token, expected):
    if token:
        monkeypatch.setenv("GITLAB_API_TOKEN", token)
    else:
        monkeypatch.delenv("GITLAB_API_TOKEN", raising=False)
    sent = {}

    def fake_urlopen(request, timeout):
        sent["token"] = request.get_header("Private-token")
        return io.BytesIO(b"[]")

    monkeypatch.setattr(pre_merge_checks.urllib.request, "urlopen", fake_urlopen)

    assert pre_merge_checks.get_json("https://gitlab.com/api/v4/x") == []
    assert sent["token"] == expected


@pytest.fixture(name="ci_env")
def ci_env_fixture(monkeypatch):
    for key, value in {
        "CI_API_V4_URL": "https://gitlab.com/api/v4",
        "CI_PROJECT_ID": "39903947",
        "CI_MERGE_REQUEST_IID": "1",
        "CI_MERGE_REQUEST_SOURCE_BRANCH_SHA": HEAD,
    }.items():
        monkeypatch.setenv(key, value)


def stub_get_json(monkeypatch, *responses):
    urls = []
    queue = iter(responses)

    def fake(url):
        urls.append(url)
        return next(queue)

    monkeypatch.setattr(pre_merge_checks, "get_json", fake)
    return urls


@pytest.mark.usefixtures("ci_env")
def test_main_passes_when_an_mr_pipeline_is_good(monkeypatch, capsys):
    good = pipeline(created_at=datetime.now(timezone.utc).isoformat())
    urls = stub_get_json(monkeypatch, [good], {"parent_ids": PARENTS})

    assert pre_merge_checks.main() == 0
    assert urls[1].endswith("/repository/commits/merge-sha")
    assert "tested the current head, is fresh and passed" in capsys.readouterr().out


@pytest.mark.usefixtures("ci_env")
@pytest.mark.parametrize(("age_hours", "exit_code"), [(23, 0), (25, 1)])
def test_main_defaults_to_a_24_hour_limit(monkeypatch, age_hours, exit_code):
    monkeypatch.delenv("PIPELINE_FRESHNESS_THRESHOLD_HOURS", raising=False)
    created_at = datetime.now(timezone.utc) - timedelta(hours=age_hours)
    stub_get_json(
        monkeypatch,
        [pipeline(created_at=created_at.isoformat())],
        {"parent_ids": PARENTS},
    )

    assert pre_merge_checks.main() == exit_code


@pytest.mark.usefixtures("ci_env")
def test_main_tells_the_author_to_run_a_new_pipeline(monkeypatch, capsys):
    stub_get_json(monkeypatch, [pipeline(status="failed")])

    assert pre_merge_checks.main() == 1
    assert RERUN_HINT in capsys.readouterr().out


@pytest.mark.usefixtures("ci_env")
def test_main_fails_without_looking_up_a_commit_when_there_are_no_pipelines(
    monkeypatch, capsys
):
    urls = stub_get_json(monkeypatch, [])

    assert pre_merge_checks.main() == 1
    assert len(urls) == 1
    out = capsys.readouterr().out
    assert "No MR pipeline found" in out
    assert RERUN_HINT in out
