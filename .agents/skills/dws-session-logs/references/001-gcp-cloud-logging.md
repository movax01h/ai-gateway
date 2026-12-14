# GCP Cloud Logging — Duo Workflow Service (DWS) logs

## Prerequisites

1. Check that `gcloud` is installed with `gcloud --version`. If it is missing, tell the user that `gcloud` is required.
1. Run `gcloud projects list | grep gitlab-runway-` and confirm that the output contains the expected project name and project ID.
1. If `gcloud` is not logged in, ask the user to run `gcloud auth login`.

## Where the logs live

- GCP project: `gitlab-runway-production` (staging: `gitlab-runway-staging`)
- Resource: Cloud Run service `duo-workflow-svc`
- Filter: `jsonPayload.workflow_id` (a **string**, so quote the ID) plus `resource.labels.service_name="duo-workflow-svc"`
- Retention: about 30 days. Sessions older than that return no logs.

## Query

Every query needs a time bound, because unbounded queries time out. Use the time window from the main skill: `<START>` is 5 minutes before `createdAt` and `<END>` is 10 minutes after `updatedAt`. Write both in RFC 3339 UTC, for example `timestamp>="2026-09-07T13:25:00Z" AND timestamp<="2026-09-07T14:10:00Z"`.

For a session without that metadata (for example an IDE session), anchor on the first checkpoint timestamp and use 15 minutes on each side.

Write the output to a file and inspect it with a script. If your shell has no native command timeout, wrap the command in `timeout` with a duration that fits the window size, for example `timeout 120 gcloud logging read ...`.

```sh
gcloud logging read \
  'resource.labels.service_name="duo-workflow-svc" AND jsonPayload.workflow_id="<ID>" AND timestamp>="<START>" AND timestamp<="<END>"' \
  --project <PROJECT> --limit 3000 --format json --order asc > "$HOME/.cache/dap-<ID>/dws.json"
```

The query returns at most 3000 entries (`--limit 3000`). A result with exactly 3000 entries can be missing later entries. Fetch the rest in batches. For each batch, replace `timestamp>="<START>"` with `timestamp>"<LAST>"`, where `<LAST>` is the timestamp of the last entry in the previous batch. Write each batch to its own file (`dws-2.json`, `dws-3.json`). Stop when a batch returns fewer than 3000 entries. Pass every file to `merge_timeline.py` with a separate `--dws` flag.

## Analysis

1. Count entries by `jsonPayload.level` and print all `error` and `warning` entries first.
1. For errors, print `jsonPayload.exception` in full (a Python traceback). It usually holds the root cause. Warning entries often carry their text in `jsonPayload.event` with `message` unset, so print `event` when `message` is empty.
1. Print the flow timeline: events matching `startRequest`, `Flow route decision`, `step:`, `Request to LLM`, `Request to LLM complete` and `Finished ExecuteWorkflow RPC`.
1. From the `Finished ExecuteWorkflow RPC` entry, note `duration_s`, `servicer_context_code`, `servicer_context_details` (the gRPC status detail, often the error or abort message) and `workflow_definition`.
1. Collect every distinct `jsonPayload.correlation_id`. DWS takes it from the `x-request-id` or `x-gitlab-correlation-id` gRPC metadata of each `ExecuteWorkflow` stream, and generates a UUID when neither is set. A session with one stream has one ID. A session with several streams (for example after a resume) has several. Pass all of them to the [Kibana step](002-kibana-rails-logs.md).

## Gotchas

- **IDE and locally executed sessions** (`environment: ide`): the executor runs on the client, so the DWS logs can cover only a short bootstrap window (start request, plan context) and end without `Finished ExecuteWorkflow RPC`, even for a session that later shows `failed`. The failure is on the client. Ask the user for the CLI or LSP logs.
- **Self-hosted DWS customers**: entries that show only `TrackSelfHostedExecuteWorkflow` or `Received self-hosted client event`, with `workflow_id: "undefined"` and `gitlab_realm: self-managed`, mean the customer runs their own DWS. GitLab's hosted DWS has no execution logs for that session. Ask the customer for their DWS and AI Gateway logs for the `workflow_id`. Confirm with the filter `jsonPayload.gitlab_host_name="<their host>"`.
- **Checkpoint status**: `workflowStatus` in the CLI's `Received new checkpoint` lines is LangGraph state, which differs from the Rails database status. `CREATED` for a whole flow-registry v1 run is normal. Only `FAILED` and `FINISHED` carry meaning.
- **Timeouts after a closed stream**: an `ExecutorRequestTimeoutError` logged after `Client-side streaming has been closed` is a symptom of the closed stream. DWS queues actions on that stream and each one waits the full 60 seconds. Rails and Workhorse never receive those requests.
- **Stream unavailable**: Workhorse logs `DWS closed the stream as unavailable` for every gRPC `Unavailable`, including dropped connections (`workhorse/internal/ai_assist/duoworkflow/stream_manager.go`). To see whether DWS was draining, read the Cloud Run instance's system and request logs (`labels.instanceId`, `run.googleapis.com/requests`).
- **Empty result**: if the query returns `[]`, check the time window, the project, the retention, and that the ID is quoted as a string (`jsonPayload.workflow_id="12380703"`).
