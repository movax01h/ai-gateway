# Kibana — Rails, Workhorse and Sidekiq logs

Use this source when the DWS logs do not explain the failure: session creation or the CI workload failed to start, checkpoint writes were rejected, or the executor could not reach GitLab.

## Prerequisites

These logs are RED data. Follow [Data handling](../SKILL.md#data-handling) in `SKILL.md` before you run any query.

Each person queries with their own Kibana session through [esquery](https://gitlab.com/gitlab-com/gl-infra/esquery), which sends queries through Kibana's console proxy with the signed-in user's permissions.

- Production: `https://log.gprd.gitlab.net` (Elastic, Okta SSO)
- Staging: `https://nonprod-log.gitlab.net` (no Rails or Workhorse data views)

1. Check that esquery is installed with `esquery --help`. If it is missing, install it (needs Go and the `sqlite3` CLI):

   ```sh
   go install gitlab.com/gitlab-com/gl-infra/esquery@latest
   ```

1. Set the Kibana URL in every shell that runs esquery:

   ```sh
   export KIBANA_URL=https://log.gprd.gitlab.net
   ```

1. Ask the user to log in to esquery. The user picks the method that works for them. The [esquery README](https://gitlab.com/gitlab-com/gl-infra/esquery/-/blob/main/README.md#authentication) lists the methods. If `esquery login` cannot read the browser cookie, `esquery login --sid-stdin` with the Kibana `sid` cookie works. The session expires, so the user logs in again when a query reports an expired session. Follow [Secrets](../SKILL.md#secrets) in `SKILL.md`.

1. Confirm that the login works. The command prints a document count:

   ```sh
   esquery count --index 'pubsub-rails-inf-gprd*' --query '{"range":{"@timestamp":{"gte":"now-5m"}}}'
   ```

Fix every other prerequisite yourself. If the user cannot log in with any method, skip Kibana and record the skip in the Coverage line.

When this skill runs in a remote Duo flow, no user is present to log in. Skip Kibana and record the skip in the Coverage line.

## Queries

Replace `<START>` and `<END>` with the session window from the main skill, in ISO 8601 UTC, for example `2026-10-15T20:45:00Z`. Replace `<ID>` with the session ID, for example `12380703`, and `<CORRELATION_ID>` with an ID from the DWS logs, for example `a62d6ed42d55a8be-ATL`.

Index patterns have a `*` directly after `gprd`: `pubsub-rails-inf-gprd*`. Each query can take 30 seconds, because older data comes from restored snapshots.

### Rails

Matches the session's correlation ID and the session's REST path:

```sh
esquery scroll --index 'pubsub-rails-inf-gprd*' \
  --query '{"bool":{"filter":[{"range":{"@timestamp":{"gte":"<START>","lte":"<END>"}}}],"should":[{"match_phrase":{"json.correlation_id":"<CORRELATION_ID>"}},{"wildcard":{"json.path.keyword":"/api/v4/ai/duo_workflows/workflows/<ID>*"}}],"minimum_should_match":1}}' \
  --source-include '@timestamp,json.time,json.severity,json.subcomponent,json.method,json.path,json.route,json.status,json.duration_s,json.queue_duration_s,json.db_duration_s,json.db_main_replica_duration_s,json.cpu_s,json.redis_duration_s,json.correlation_id,json.meta.caller_id,json.meta.feature_category,json.exception.class,json.exception.message,json.message' \
  > "$HOME/.cache/dap-<ID>/rails.ndjson"
```

### Workhorse

Matches the session's correlation ID, `json.workflow_id` and the session's REST path. `json.workflow_id` also returns the lock, `closed` and `handleAgentMessages` lines, which often explain a failure.

```sh
esquery scroll --index 'pubsub-workhorse-inf-gprd*' \
  --query '{"bool":{"filter":[{"range":{"@timestamp":{"gte":"<START>","lte":"<END>"}}}],"should":[{"match_phrase":{"json.correlation_id":"<CORRELATION_ID>"}},{"match_phrase":{"json.workflow_id":"<ID>"}},{"wildcard":{"json.path.keyword":"/api/v4/ai/duo_workflows/workflows/<ID>*"}}],"minimum_should_match":1}}' \
  --source-include '@timestamp,json.time,json.level,json.method,json.uri,json.path,json.status,json.status_code,json.duration_ms,json.duration_s,json.ttfb_ms,json.correlation_id,json.workflow_id,json.route_id,json.action,json.outcome,json.action_error,json.msg,json.error' \
  > "$HOME/.cache/dap-<ID>/workhorse.ndjson"
```

### Sidekiq

Jobs carry the correlation ID of the request that enqueued them, so this query matches the correlation ID only:

```sh
esquery scroll --index 'pubsub-sidekiq-inf-gprd*' \
  --query '{"bool":{"filter":[{"range":{"@timestamp":{"gte":"<START>","lte":"<END>"}}},{"match_phrase":{"json.correlation_id":"<CORRELATION_ID>"}}]}}' \
  --source-include '@timestamp,json.time,json.severity,json.class,json.queue,json.jid,json.job_status,json.message,json.correlation_id,json.meta.caller_id,json.meta.feature_category,json.duration_s,json.queue_duration_s,json.exception.class,json.exception.message' \
  > "$HOME/.cache/dap-<ID>/sidekiq.ndjson"
```

Most Sidekiq rows for a session are routine: `Cannot obtain an exclusive lease` messages, `SilentModeInterceptor did nothing`, and a few job lines such as `Elastic::ProcessBookkeepingService`. Look for failed jobs, and for lease contention on the resource that failed. Jobs that start the CI workload may not appear.

### More than one correlation ID

For each extra correlation ID from the DWS logs, add one clause to the `should` list of the Rails and Workhorse queries, and run the Sidekiq query once per ID:

```json
{"match_phrase":{"json.correlation_id":"<OTHER_CORRELATION_ID>"}}
```

### Check the result

Count the lines of each output file instead of printing the file:

```sh
wc -l "$HOME/.cache/dap-<ID>/rails.ndjson" "$HOME/.cache/dap-<ID>/workhorse.ndjson" "$HOME/.cache/dap-<ID>/sidekiq.ndjson"
```

When a query has no hits, esquery prints `warning: clearing scroll: 404 Not Found ... num_freed: 0` and writes an empty file. An empty file with exit code 0 means nothing matched. Check the time window, the index pattern and the retention.

Retention is at least 8 days. Older data sits in restored snapshots and is slow. The exact limit is undocumented. If a query returns nothing for an old session, report that in the Coverage line and skip this source.

## Fields to report

Request these fields with `--source-include`.

- Rails: `@timestamp`, `json.time`, `json.severity`, `json.subcomponent`, `json.method`, `json.path`, `json.route`, `json.status`, `json.duration_s`, `json.queue_duration_s`, `json.db_duration_s`, `json.db_main_replica_duration_s`, `json.cpu_s`, `json.redis_duration_s`, `json.correlation_id`, `json.meta.caller_id`, `json.meta.feature_category`, `json.exception.class`, `json.exception.message`, `json.message`
- Workhorse: `@timestamp`, `json.time`, `json.level`, `json.method`, `json.uri`, `json.path`, `json.status`, `json.status_code`, `json.duration_ms`, `json.duration_s`, `json.ttfb_ms`, `json.correlation_id`, `json.workflow_id`, `json.route_id`, `json.action`, `json.outcome`, `json.action_error`, `json.msg`, `json.error`
- Sidekiq: `@timestamp`, `json.time`, `json.severity`, `json.class`, `json.queue`, `json.jid`, `json.job_status`, `json.message`, `json.correlation_id`, `json.meta.caller_id`, `json.meta.feature_category`, `json.duration_s`, `json.queue_duration_s`, `json.exception.class`, `json.exception.message`

Field notes:

- Rails logs exceptions on a separate row with `json.subcomponent` set to `exceptions_json`.
- `json.exception.backtrace` is left out on purpose. It can hold customer data. `merge_timeline.py` does not output it. If you need a Rails backtrace, ask the user to read it in Kibana.
- Workhorse logs the requests that DWS proxies as `msg: "Handled action"`, with `status_code` and `duration_s` in place of `status` and `duration_ms`.
- These fields identify people and stay out of every query: `json.meta.user`, `json.remote_ip`, `json.remote_addr`, `json.user_agent` and `json.referrer`.
