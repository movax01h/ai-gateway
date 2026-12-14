# CI job logs — executor output for remote flows

Sessions with `environment: web` or `ci` (remote flows such as Duo Developer, fix pipeline and code review) run their executor in a CI job. The job trace shows what the executor did: container start, repository clone, the Duo CLI output, and why the job exited. IDE sessions (`environment: ide`) have no CI job, so this source does not apply to them.

## Resolve the job

Take the job URLs from `allExecutorLogsUrls` (or `lastExecutorLogsUrl`) in the session metadata from the main skill. Each value has this form:

```plaintext
https://gitlab.com/<project-full-path>/-/jobs/<JOB_ID>
```

A session that was resumed or restarted can have more than one job, so fetch all of them.

If both fields are empty for a remote session, the CI workload never started. Look for the failed session creation in the [Kibana step](002-kibana-rails-logs.md).

## Fetch the trace

Build the API path from the job URL. Use the project path from the URL, not `project.fullPath` from the session metadata, because the job can run in a different project. Replace each `/` in the project path with `%2F`. For example, `https://gitlab.com/gitlab-org/gitlab/-/jobs/123` becomes `projects/gitlab-org%2Fgitlab/jobs/123`.

```sh
glab api "projects/<url-encoded-project-full-path>/jobs/<JOB_ID>" > "$HOME/.cache/dap-<ID>/job-<JOB_ID>.json"
glab api "projects/<url-encoded-project-full-path>/jobs/<JOB_ID>/trace" > "$HOME/.cache/dap-<ID>/job-<JOB_ID>.log"
```

The first call returns the job metadata: `status`, `failure_reason`, `started_at`, `finished_at`, `duration` and `runner`. Both calls need read access to the job log in the job's project. A `403` or `404` means the user lacks that access. Ask a member of the project for access, or ask the user to download the raw log from the job page.

## Analysis

Every trace line starts with an RFC 3339 timestamp and a stream marker, for example `2026-09-29T17:18:02.684107Z 00O Running with gitlab-runner`, so traces merge with the other sources. The [merge script](../scripts/merge_timeline.py) removes ANSI escape codes and `section_start:` / `section_end:` markers.

1. Report the job `status` and `failure_reason` (for example `script_failure`, `job_execution_timeout`, `runner_system_failure` or `stuck_or_timeout_failure`).
1. Read the last lines before `ERROR: Job failed` or `Cleaning up project directory`. The executor's final error is usually there.
1. Note the timestamps where the executor connects to DWS and where it stops receiving checkpoints. Use them to narrow the GCP query window.
