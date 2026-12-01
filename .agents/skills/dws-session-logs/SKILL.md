---
name: dws-session-logs
description: Pull Duo Workflow Service (DWS) logs from GCP via gcloud to debug a failed or stuck Duo Agent Platform / Duo Workflow session — by workflow_id, a CI flow-job log, or any Duo Workflow error. Also covers pulling the session's LangSmith traces with the langsmith CLI for tool-level detail.
license: MIT
compatibility: opencode duo
metadata:
  slash-command: enabled
---
## Prerequisites

1. `gcloud` binary — if not installed let the user know `gcloud` is required for effective debugging
2. Run `gcloud projects list | grep gitlab-runway-` and confirm the output contains the expected project name and project ID.
3. If not logged in yet, prompt the user to interactively log in using `gcloud auth login` before proceeding.

If no environment was specified ask the user:

> Which environment would you like to debug in?
> 1. Production (gitlab-runway-production)
> 2. Staging (gitlab-runway-staging)

If no specific goal was given prompt the user:

> Which session IDs should I summarize? (workflow_id)

Afterwards prompt the user for a goal or proceed with their request:

> [if not provided] What details do you want for these sessions?
> Default: Pull the Duo Workflow Service logs for the above session IDs (`workflow_id`) and summarise what went wrong — any errors, plus general session statistics.

## Where the logs live

- GCP project: `gitlab-runway-production` (staging: `gitlab-runway-staging`)
- Resource: Cloud Run service `duo-workflow-svc`
- Filter on `jsonPayload.workflow_id` (it is a **string**) plus `resource.labels.service_name="duo-workflow-svc"`
- Retention is ~30 days; older sessions return nothing.

## Handling query output

These rules apply to both gcloud and LangSmith queries.

- **Bound every query by time.** Unbounded gcloud queries time out. LangSmith takes `--since` and `--before`, and defaults to the last 7 days.
- **A `--limit` truncates silently.** If a query returns exactly `--limit` results, it was cut off. Narrow the time window and re-run.
- **Write output to a private temporary directory** (`OUT=$(mktemp -d)`), and inspect it with a script rather than reading raw JSON. Logs and traces hold customer data (code, prompts, paths, identifiers), so delete the directory (`rm -rf "$OUT"`) when you're done.

## Query

Take the timestamps from the CI job log or the issue and add a few minutes on each side. If neither exists (e.g. an IDE-run session), anchor on the session start — `GET /api/v4/ai/duo_workflows/workflows/<ID>` or the first checkpoint timestamp — and widen the window by ~15 minutes on each side. Timestamps in the filter are RFC 3339 / ISO 8601 UTC (e.g. `2026-09-07T13:30:00Z`), not epoch seconds.

If your shell does not enforce a command timeout natively, wrap the command in `timeout` and pick a duration that fits the window size.

```shell
OUT=${OUT:-$(mktemp -d)}; echo "OUT=$OUT"
gcloud logging read \
  'resource.labels.service_name="duo-workflow-svc" AND jsonPayload.workflow_id="<ID>" AND timestamp>="<START>" AND timestamp<="<END>"' \
  --project <PROJECT> --limit 3000 --format json --order asc > "$OUT/dws-<ID>.json"
```

Then:

1. Count entries by `jsonPayload.level`; print all `error`/`warning` entries first.
2. For errors, print `jsonPayload.exception` in full (Python traceback) — this is usually the root cause. Note: warning entries often carry their text in `jsonPayload.event` with `message` unset — print `event` as a fallback.
3. Print the flow timeline: events matching `startRequest`, `Flow route decision`, `step:`, `Request to LLM`, `Request to LLM complete`, `Finished ExecuteWorkflow RPC`.
4. Note `duration_s`, `servicer_context_code`, `servicer_context_details` (the gRPC status detail, often the error/abort message) and `workflow_definition` from the `Finished ExecuteWorkflow RPC` entry.
5. Note the `jsonPayload.correlation_id` — use it to trace the same request in Rails/Workhorse logs (Kibana) when the failure is not in DWS.

## LangSmith traces (tool-level detail)

DWS logs record that a tool action was sent (`action_class`), but not which tool ran, with which arguments, or what it returned. For that, use the session's LangSmith traces.

### Is the session traced?

A run is traced only when extended logging is on for the request, which is a small subset of sessions. Check `jsonPayload.tracing_enabled` on the `Finished ExecuteWorkflow RPC` entry. If it's `False`, there's no trace, and the DWS logs are all you have.

### CLI and projects

Use the `langsmith` CLI. Check `langsmith auth info`. An `expired` access token is fine as long as a refresh token is present. If auth fails, ask the user to run `langsmith auth login`.

Production traces are in the `duo-workflow-production` project, and staging traces in `duo-workflow-staging`.

### Find the traces for a workflow

Each `ExecuteWorkflow` run is one root trace, so a multi-turn session (interactive developer, chat) has one root per user turn or resume. Roots carry `metadata.thread_id = <workflow_id>`. List them with metadata only, without inputs or outputs:

```shell
langsmith runs list --project duo-workflow-production --since <START> --before <END> --limit 200 --format json --include-metadata \
  --filter 'and(eq(is_root, true), eq(metadata_key, "thread_id"), eq(metadata_value, "<WORKFLOW_ID>"))' \
  --jq '{count: length, roots: [.[] | {trace_id, start_time, workflow_type: .custom_metadata.workflow_type, git_url: .custom_metadata.git_url}]}'
```

**Stop unless the roots match the DWS logs.** Workflow IDs are only unique per GitLab instance, and hosted DWS also serves self-managed instances, so a short ID often matches another customer's session. Keep a root only if all of these hold:

- Its `start_time` is within a few seconds of a `Starting workflow` entry for the same `workflow_id` in the DWS logs.
- Its `workflow_type` is the flow in `workflow_definition` on the session's `Finished ExecuteWorkflow RPC` entry (`code_review` for `code_review/v1`).
- If `git_url` is set, its host is the DWS `gitlab_host_name`. It's empty for many chat sessions and some others.

If no root passes, don't pull its runs. Report the mismatch instead.

### Pull tool and LLM runs

Query child runs by the trace IDs of the roots that passed:

```shell
langsmith runs list --project duo-workflow-production --since <START> --trace-ids "<ID1>,<ID2>,..." \
  --run-type tool --limit 10000 --include-io --format json > "$OUT/ls-<WORKFLOW_ID>-tools.json"
```

- Tool runs: `name` is the tool, `inputs` are the arguments, `outputs.output.content` is the result, and `outputs.output.status` is `success` or `error`. Sort by `start_time`.
- `--run-type llm` gives one run per model call.

### Privacy

Traces hold customer code, prompts, and file paths. Analyze them locally, and don't paste inputs or outputs into issues or MRs. Share only aggregated, de-identified results: no workflow IDs, user names, namespaces, paths, or trace links for customer sessions.

## Gotchas

- **IDE / locally-executed sessions** (`environment: ide`): the executor runs client-side, so DWS logs may only cover a short bootstrap window (start request, plan context) with no `Finished ExecuteWorkflow RPC` — even for a session that later shows `failed`. In that case the failure is client-side: get the CLI/LSP logs from the user.
- **Self-hosted DWS customers**: if entries only show `TrackSelfHostedExecuteWorkflow` / "Received self-hosted client event" with `workflow_id: "undefined"` and `gitlab_realm: self-managed`, the customer runs their own DWS. GitLab's hosted DWS has no execution logs for them — ask the customer for their DWS and AI Gateway logs for that `workflow_id`. Filter by `jsonPayload.gitlab_host_name="<their host>"` to confirm.
- `workflowStatus` in the CLI's `Received new checkpoint` lines is LangGraph state, not the Rails DB status. `CREATED` for a whole flow-registry v1 run is normal; only `FAILED`/`FINISHED` are meaningful.
- If the gcloud query returns `[]`, check: time window, project, retention, and whether the ID is quoted as a string.

## Output

Report per session: timeline, the first error with its traceback, the likely root cause, and whether the failure is client-side (CLI/job log), Rails, or DWS. State clearly when logs were unavailable and why.
