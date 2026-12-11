# Self-hosted Code Suggestions usage billing

This document describes how GitLab bills Code Suggestions (code completion and code generation)
on **GitLab Duo Self-Hosted** instances that run on **online cloud licensing**. It covers who
sends the billing signal, how the Cloud Duo Workflow Service (DWS) authorizes and records it,
and what data the billing event carries.

Most of this flow lives in GitLab Rails. The self-hosted AI Gateway takes no part in billing.
The Cloud DWS records the billing event.

For self-hosted DAP billing, see [Self-Hosted DAP Usage Billing](self-hosted-dap.md). For the
standard Cloud AI Gateway billing flow, see the [Technical Overview](technical_overview.md).

## Background

On a self-hosted instance, Code Suggestions requests go from GitLab Rails to the customer's own
AI Gateway, which calls the customer's own model. The Cloud AI Gateway never sees these requests,
so it can't emit a billing event for them.

Instead, Rails sends one billing signal to the Cloud DWS for each Code Suggestions request before
it proxies the request to the self-hosted AI Gateway. It reuses the
`TrackSelfHostedExecuteWorkflow` RPC that self-hosted DAP billing uses. In the DAP flow,
Workhorse holds that stream open for the lifetime of a workflow. Here, Rails opens it for a
single request and closes it after the acknowledgment.

## How it differs from other billing paths

| | SaaS and self-managed Code Suggestions | Self-hosted DAP | Self-hosted Code Suggestions |
|---|---|---|---|
| Emitted by | Cloud AI Gateway | Cloud DWS | Cloud DWS |
| Billing signal sent by | Not needed: the Cloud AI Gateway serves the request | Self-hosted DWS, through Workhorse | GitLab Rails, directly |
| When | After the LLM call | Before each LLM call | Before the request reaches the self-hosted AI Gateway |
| Billing stream | Not used | One stream for each workflow | One stream for each Code Suggestions request |
| `BillingEvent` | `code_completions` or `code_generations` | `duo_agent_platform_workflow_completion` | `duo_agent_platform_workflow_completion` |
| `feature_qualified_name` | `code_suggestions` | From the workflow definition | `code_suggestions` |
| LLM operations | Real token counts and model metadata | `SelfHostedLLMOperations` placeholders | `SelfHostedLLMOperations` placeholders |

## When self-hosted Code Suggestions billing is active

Rails bills a Code Suggestions request when `Ai::SelfHostedDapBilling.should_bill?` returns
`true` for the request's feature setting. That is the case when all of these are true:

- The Code Suggestions feature (code completion or code generation) uses a self-hosted model.
- The instance is not GitLab.com.
- The current license is an online cloud license. Offline cloud licenses use a different SKU.
- In the development environment only, `SELF_HOSTED_DAP_BILLING_ENABLED=true` is set. This
  prevents accidental charges during local development.

Self-hosted DAP billing uses the same predicate. The self-hosted AI Gateway needs no billing
configuration.

## Architecture overview

```mermaid
sequenceDiagram
    box Customer infrastructure
        participant IDE as IDE extension
        participant Rails as GitLab Rails
        participant WH as Workhorse
        participant SHAIGW as Self-hosted AI Gateway
    end
    box GitLab Cloud
        participant CDWS as Cloud DWS
    end

    IDE->>Rails: POST /api/v4/code_suggestions/completions
    Rails->>CDWS: TrackSelfHostedExecuteWorkflow stream open<br/>(1) quota check on stream start
    Rails->>CDWS: TrackSelfHostedClientEvent<br/>(2) one event for this request
    CDWS->>CDWS: Emit billing event
    CDWS->>Rails: TrackSelfHostedAction<br/>(3) acknowledgment
    alt Billing tracked
        Rails->>WH: send_url
        WH->>SHAIGW: Proxy request<br/>(4) LLM call on customer infrastructure
        SHAIGW->>IDE: Suggestion (through Workhorse)
    else Billing failed
        Rails->>IDE: 403 with error message
    end
```

## Step-by-step flow

### 1. Rails opens the billing stream: quota check on stream start

`API::CodeSuggestions` (`ee/lib/api/code_suggestions.rb`) runs its usual authorization checks.
Then it calls `Ai::CodeSuggestions::SelfHostedBillingTracker#track` with the task's feature
setting.

When billing applies, the tracker opens a `TrackSelfHostedExecuteWorkflow` stream to the
cloud-connected DWS URL and authenticates with the instance's Cloud Connector token. The URL is
`duo_workflow.service_url` from `gitlab.yml` when it's set, and the GitLab-hosted DWS otherwise. The Cloud DWS
runs `has_sufficient_usage_quota` with `UsageQuotaEvent.DAP_FLOW_ON_EXECUTE` before it accepts the
stream. It then checks that the token grants the `duo_agent_platform` unit primitive. If either
check fails, the Cloud DWS rejects the stream.

### 2. Rails sends one billing signal

The stream carries a single `TrackSelfHostedClientEvent`:

| Field | Value |
|---|---|
| `requestID` | A new random UUID for each request |
| `workflowID` | The same UUID as `requestID`. No workflow exists for a Code Suggestions request. |
| `featureQualifiedName` | `code_suggestions` |
| `featureAiCatalogItem` | `false` |
| `sourceType` | Empty |

### 3. Cloud DWS records the billing event and acknowledges

`TrackSelfHostedExecuteWorkflow` (`duo_workflow_service/server.py`) handles the event the same way
as a self-hosted DAP event. It calls `BillingEventService.track_billing` with:

- `event=BillingEvent.DAP_FLOW_ON_COMPLETION`
- `execution_env=ExecutionEnvironment.DAP`
- `unit_of_measure="request"` and `quantity=1`
- `llm_ops=SelfHostedLLMOperations.get_operations()`

It then returns a `TrackSelfHostedAction` with the same `requestID`.

### 4. Rails proxies the request or rejects it

- If the tracker returns success, Rails tells Workhorse to proxy the request to the self-hosted
  AI Gateway, which calls the customer's model.
- If the tracker returns an error, Rails responds with `403` and the error message. The request
  never reaches the self-hosted AI Gateway.

## Failure behavior

| Failure | Result |
|---|---|
| Billing doesn't apply (for example, offline license or GitLab-hosted model) | The tracker returns success without calling the Cloud DWS. The request proceeds and is not billed. |
| The consumer has no credits | The Cloud DWS rejects the stream. Rails returns `403`. |
| The token lacks the `duo_agent_platform` unit primitive | The Cloud DWS aborts with `PERMISSION_DENIED`. Rails returns `403`. |
| The instance has no CustomersDot-issued Cloud Connector token | The client returns an error without calling the Cloud DWS. Rails returns `403`. Nothing appears in the Cloud DWS logs. |
| The Cloud DWS is unreachable or the gRPC call fails | The client returns an error. Rails returns `403`, so the request fails closed. |
| Emitting the billing event fails inside the Cloud DWS | The Cloud DWS logs the exception and still acknowledges. The request proceeds and is not billed. |

For how the quota check itself handles CustomersDot errors, see [Usage Quota](usage_quota.md).

## Key components

**GitLab Rails** (`gitlab-org/gitlab`):

- **`Ai::SelfHostedDapBilling`** (`ee/lib/ai/self_hosted_dap_billing.rb`): decides whether a
  feature setting is billed. Shared with self-hosted DAP billing.
- **`Ai::CodeSuggestions::SelfHostedBillingTracker`**
  (`ee/lib/ai/code_suggestions/self_hosted_billing_tracker.rb`): sends the billing signal for one
  Code Suggestions request. Returns a `ServiceResponse`, and returns success when billing doesn't
  apply.
- **`Ai::DuoWorkflow::DuoWorkflowService::Client#track_self_hosted_client_event`**
  (`ee/lib/ai/duo_workflow/duo_workflow_service/client.rb`): opens the gRPC stream, sends the
  event and reads the single acknowledgment.
- **`API::CodeSuggestions`** (`ee/lib/api/code_suggestions.rb`): calls the tracker before it
  proxies the request.

**Cloud DWS** (this repository):

- **`DuoWorkflowService.TrackSelfHostedExecuteWorkflow`** (`duo_workflow_service/server.py`):
  checks quota and permissions, emits the billing event and acknowledges.
- **`SelfHostedLLMOperations`** (`lib/billing_events/service.py`): placeholder LLM operations for
  self-hosted billing.

## Data in the billing event

Available:

- Instance and user identity from the Cloud Connector token and request context.
- `feature_qualified_name` set to `code_suggestions`.
- A request UUID, sent as `workflow_id`. Rails also sends it as `requestID`, but the Cloud DWS only
  logs that field and returns it in the acknowledgment.
- `correlation_id`, taken from the `x-request-id` header that Rails adds to the gRPC metadata. It
  is the Rails correlation ID, so use it to join the billing event with Rails logs.

Not available, because the request runs on customer infrastructure:

- Token counts. `SelfHostedLLMOperations` sends placeholder values.
- The model ID, provider, or vendor that served the request.
- Prompt or response content.
- Whether the request was a code completion or a code generation.
- Request details such as the programming language or project.

## Known gaps

- **Event type**: the billing event uses `duo_agent_platform_workflow_completion` with the DAP
  execution environment, not `code_completions` or `code_generations`. Only
  `feature_qualified_name` (`code_suggestions`) tells it apart from a DAP event.
- **No completion or generation split**: both request types send the same event.
- **Synthetic workflow ID**: `workflow_id` is a random UUID that doesn't match any workflow, so it
  can't be joined with other records.
- **Billed before the LLM call**: Rails bills the request before it proxies it. A request that
  then fails in the self-hosted AI Gateway or the model is still billed.
- **Extra round trip**: each Code Suggestions request waits for a gRPC round trip to the Cloud
  DWS before it is proxied. The call sets no deadline, so a Cloud DWS that accepts the connection
  but doesn't answer holds the request until an upstream timeout instead of failing with `403`.

## Test locally

1. In GDK, apply an online cloud license.
1. Set `SELF_HOSTED_DAP_BILLING_ENABLED=true` in the Rails environment. In GDK, run
   `gdk config set env.SELF_HOSTED_DAP_BILLING_ENABLED "true"`, then run `gdk restart rails`.
1. Configure a self-hosted model for code completion or code generation.
1. Make sure the instance has a CustomersDot-issued Cloud Connector token. Without it, the
   tracker fails before it calls the DWS and every request returns `403`.
1. Point Rails at a DWS whose logs you can read. When `duo_workflow.enabled` is on in `gdk.yml`, GDK
   already writes `duo_workflow.service_url` and `duo_workflow.secure: false` for the local DWS to
   `config/gitlab.yml`, so you need no change. Otherwise, set `GITLAB_DUO_WORKFLOW_SERVICE_URL`
   (for example `gdk.test:50052`) and, if that DWS doesn't use TLS, `GITLAB_DUO_WORKFLOW_SECURE=false`.
   In GDK, use `gdk config set env.<NAME> "<value>"` for each variable. These variables override
   `gitlab.yml` and survive `gdk reconfigure`, which overwrites manual edits to `config/gitlab.yml`.
   Then run `gdk restart rails`.
1. Make the local DWS accept the token. The DWS checks the token only when authentication is on.
   `example.env` sets `DUO_WORKFLOW_AUTH__ENABLED=false`, and with authentication off the DWS skips
   the token check. It also records the billing event without the instance claims from the token.
   When authentication is on, the DWS validates the token against the CustomersDot set in
   `DUO_WORKFLOW_AUTH__OIDC_CUSTOMER_PORTAL_URL`. That variable defaults to
   `https://customers.gitlab.com`, and with custom models turned on the DWS skips CustomersDot
   unless you set it. Set both variables in the environment of the DWS process:

   - `DUO_WORKFLOW_AUTH__ENABLED=true`
   - `DUO_WORKFLOW_AUTH__OIDC_CUSTOMER_PORTAL_URL` to the CustomersDot that issued the token, for
     example `https://customers.staging.gitlab.com` for a GDK that syncs from staging.

   In GDK, run `gdk config set env.<NAME> "<value>"` for each variable, then run
   `gdk restart duo-workflow-service`. If you start the DWS yourself, export both variables in the
   shell, then restart `poetry run duo-workflow-service`. If the DWS doesn't trust the issuer, the
   stream fails with `UNAUTHENTICATED` and Rails returns `403`. The same URL variable sets the
   CustomersDot URL for the DWS quota check.
1. Send the DWS billing events to Snowplow Micro. See
   [Test locally](technical_overview.md#test-locally).
1. Request a code suggestion from your IDE.
1. In the DWS log, check for `Received self-hosted client event` and
   `Successfully sent billing event for self-hosted LLM auth`.

If the gRPC call fails with a DNS error, the gRPC client in the Rails process is resolving the
DWS host. Run `gdk config set env.GRPC_DNS_RESOLVER "native"`, then run `gdk restart rails`.

## Further reading

- [Rails implementation: Track code suggestions billing for self-hosted](https://gitlab.com/gitlab-org/gitlab/-/merge_requests/225296)
- [Self-Hosted DAP Usage Billing](self-hosted-dap.md)
- [Usage Quota](usage_quota.md)
