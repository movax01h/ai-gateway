# Model selection

Model selection enables AI Gateway clients to seamlessly switch between GitLab-provided and self-hosted models. This
capability allows GitLab to rapidly adopt new models while providing customers with flexibility and compliance within
their AI toolchain.

## Overview

Model selection provides a unified approach for determining the provider, model, and model parameters to use for each
LLM invocation. It aims to reduce the amount of boilerplate needed to integrate and maintain models, and have a clear
hierarchy of values. Its main components are the following:

- Model definitions listed in `ai_gateway/model_selection/models.yml`. They determine the prompt definition file to use
(see [Defining a model](#defining-a-model)), along with default model parameters.
- GitLab-provided models and defaults listed in `ai_gateway/model_selection/unit_primitives.yml` (see
[Configuring model selection](#configuring-model-selection))
- Prompt definition YAML files in `ai_gateway/prompts/definitions`, containing prompt templates and prompt-specific
parameters (see [AI Gateway Prompt and Prompt Registry Documentation](aigw_prompt_registry.md))

## How models and prompts are selected

The primary input for model selection is the [`ModelMetadata`](../ai_gateway/model_metadata.py). Fetching the
appropriate definitions is abstracted via the `create_model_metadata` method, according to the following rules:

- If `name` is provided, the model definition with the matching `gitlab_identifier` is fetched. This logic is used
primarily by model metadata requesting a custom model.
- If `feature_setting` is provided, one of the `default_models` from the matching entry from
`configurable_unit_primitives` is picked (see [Traffic splitting between default models](#traffic-splitting-between-default-models)).
This is the case applicable to users selecting "GitLab default model" in the UI
- If `identifier` is provided, the model definition with the matching `gitlab_identifier` is fetched. This is triggered
when the user has selected a GitLab-provided model other than "GitLab default model" in the UI
- If a `gitlab` request has an `identifier` that starts with `__default__`, the identifier is ignored. For a feature
with more than one default model, `/v1/models/definitions` lists `__default__<feature_setting>` as the default model,
and clients send it back when the user selects it. The request then gets one of the `default_models` of its
`feature_setting`, as without an `identifier`.

If none of these values is given to `create_model_metadata`, a `ValueError` is raised. Once the model definition has
been established, the Prompt Registry determines the prompt definition to use based on the following logic:

- If the model definition has a `family` list, it is iterated in order, and the first existing prompt folder is returned
- If no `family` is specified, or if none of the items in the list match a prompt folder, `base` is used

### Examples

Given the following configuration:

```yaml
# ai_gateway/model_selection/models.yml
models:
  - name: Codestral
    gitlab_identifier: codestral
    model_class_provider: litellm
    family:
      - codestral
      - mistral
    params:
      model: codestral:22b
      max_tokens: 4_096
      temperature: 0.0
    prompt_params:
      timeout: 60
```

```yaml
# ai_gateway/model_selection/unit_primitives.yml
configurable_unit_primitives:
  - feature_setting: "code_suggestions"
    unit_primitives:
      - "code_suggestions"
    default_models:
      - "codestral"
    selectable_models:
      - "codestral"
```

```yaml
# ai/features/code_suggestions/completions/prompts/mistral/1.0.0.yml
name: Mistral Code Suggestions
model:
  params:
    temperature: 0.1
    max_retries: 3
unit_primitives:
  - complete_code
prompt_template:
  system: Complete the following code
  user: Here's my code: {{code}}
params:
  timeout: 60
```

Assume `code_suggestions/completions` is given as the `prompt_id`, and `1.0.0` as the `prompt_version` for each example.

#### "Default GitLab model" example

If the model metadata from the request is `{"provider": "gitlab", "feature_setting": "code_suggestions"}`, the following
steps will occur:

- `unit_primitives.yml` will be searched for  `feature_setting: "code_suggestions"`, and one of its `default_models`
  picked (with a single entry, `codestral` is always selected)
- `models.yml` will be searched for `gitlab_identifier: codestral`, and its `family` and parameters retrieved
- Each `value` from `family` will be checked in order for a corresponding prompt definition folder, so first the path
`ai/features/code_suggestions/completions/prompts/codestral` is checked. Assuming it doesn't exist, next
`ai/features/code_suggestions/completions/prompts/mistral` is checked. Since it exists, the version file is
searched in that folder
- The prompt definition `ai/features/code_suggestions/completions/prompts/mistral/1.0.0.yml` is loaded

Thus, the resulting values will be:

- For LLM initialization:

```yaml
model: codestral:22b # From model definition
max_tokens: 4_096 # From model definition
temperature: 0.1 # Overwritten in prompt definition
max_retries: 3 # Overwritten in prompt definition
prompt_template: # From prompt definition
  system: Complete the following code
  user: Here's my code: {{code}}
```

- For `ainvoke`/`astream` calls:

```yaml
timeout: 60
```

#### Custom models example

If the model metadata from the request is
`{"name": "codellama", "provider": "litellm", "endpoint": "http://localhost", "identifier": "codestral:22b-v0.1-q2_K" }`
the following steps occur:

- `models.yml` will be searched for `gitlab_identifier: codestral`, and its `family` and parameters retrieved
- The same process in the previous example to determine the prompt to load based on the `family` will apply
- The prompt definition is loaded

In this case, the resulting values passed for LLM initialization will be:

```yaml
model: codestral:22b-v0.1-q2_K # Overwritten from user-supplied "identifier"
max_tokens: 4_096 # From model definition
temperature: 0.1 # Overwritten in prompt definition
endpoint: http://localhost # From user-supplied "endpoint"
prompt_template: # From prompt definition
  system: Complete the following code
  user: Here's my code: {{code}}
```

## Defining a model

Models are defined in `ai_gateway/model_selection/models.yml`, and each model has the following properties:

- `name`: A human-readable name for the model, to be displayed in UI
- `gitlab_identifier`: an identifier used to reference the model within GitLab configuration
- `provider` (optional): The provider of the model, used for display in the UI (e.g "Vertex", "Anthropic")
- `base_model` (**required** when `provider` is set): groups the provider variants of one model, for example `claude_opus_5`, `claude_opus_5_vertex` and `claude_opus_5_bedrock` all set `claude_opus_5`.
  Every `base_model` needs an entry in `ai_gateway/model_selection/model_provenance.yml` with `developer`, `developer_country` (ISO 3166-1 alpha-2) and `family` (the lab's model line, for example `Claude`). Use the country where the company that develops and releases the model is headquartered, which is what a refusal means by "developers based in"; other offices and hosting location don't count. The file's header comment lists a source for each developer.
  `make check-model-selection` fails when a `base_model` has no entry, an entry has no `base_model`, or variants of one `base_model` disagree on `family` (the prompt `family` list below, not the provenance `family`; the `completion_text` and `completion_fim` tags are ignored, and identifiers in `_FAMILY_CHECK_EXEMPT_IDENTIFIERS` in `model_selection_config.py` are skipped as known catalog drift to fix).
- `description`: **Required** for GitLab UI-selectable models. A brief description of the model (up to 90 characters) used for display in the UI e.g "Fast, cost-effective responses". When adding descriptions, tag `@badesoji` (BJ Adesoji) for a vendor approval on the copy.
- `cost_indicator`: **Required** for GitLab UI-selectable models. A visual cost indicator for the model, used for display in the UI (i.e `$`, `$$`, `$$$`, `$$$$`). See [Determining model cost indicators](#determining-model-cost-indicators).
- `requires_paid_credits` (optional, defaults to `true`): Marks the model as available only to accounts that have purchased GitLab credits. Surfaced in the `/v1/models/definitions` response so clients can show a "Requires paid credits" indicator and block chat input. A newly added model is therefore unavailable to trials until it explicitly sets `requires_paid_credits: false`.
- `family` (optional): an ordered list of preferred prompt definitions to use with this model (see
[How models and prompts are selected](#how-models-and-prompts-are-selected) for more details)
- `uses_cache_breakpoints` (optional, defaults to `false`): set to `true` for every Claude model. Claude caches the
  prompt up to explicit breakpoints, so these models get the static security block as a separate system message
  behind the first system message, where the default breakpoint goes. All other models get one merged system message.
  This flag is independent of `family`, which only selects prompt files.
- `effort_levels` (optional, defaults to `[]`): the reasoning effort levels a user can pick for this model, in the
  provider's own names. Accepted values are `minimal`, `low`, `medium`, `high`, `xhigh`, and `max`. List only the
  subset the provider accepts for this model, in that ascending order and without duplicates; validation rejects any
  other order. Surfaced in the `/v1/models/definitions` response. An empty list hides the effort picker for the model.
  A load-balanced default model offers only the levels every member lists, and none if a member is missing. Models that
  offer the same levels share one list through a YAML anchor: define it at its first use with
  `effort_levels: &claude_adaptive_effort [low, medium, high, xhigh, max]` and reuse it with
  `effort_levels: *claude_adaptive_effort`.
- `params`: Dictionary with custom parameters to be passed to the model client
- `prompt_params`: Dictionary with custom parameters to be passed to LLM invocations

Example:

```yaml
models:
  - name: "Claude Sonnet 3.5 - Anthropic"
    provider: "Anthropic"
    description: "Earlier generation model for coding, reasoning, and agentic workflows."
    cost_indicator: "$$$"
    gitlab_identifier: "claude_3_5_sonnet_20240620"
    model_class_provider: "anthropic"
    params:
      model: "claude-3-5-sonnet-20240620"
      temperature: 0.0
      max_tokens: 4_096
      max_retries: 1
    prompt_params:
      timeout: 60
```

### Models without origin fields

The model boundary reads a model's origin from the catalog: its `provider`, its `base_model`, and the
`model_provenance.yml` entry of that `base_model`, which supplies the model's `family` and `developer_country`.
`make check-model-selection` enforces these for `models.yml`. It doesn't check a model release that an operator injects
with `AIGW_MODEL_SELECTION__MODEL_RELEASES`, and it doesn't require a `base_model` for an entry that has no `provider`.
An entry like that can reach a running gateway with some of the origin fields missing.

The gateway handles a missing field as follows. None of this applies to a request with no boundary, which runs as it
did before.

- `GET /v1/models/definitions` returns `base_model`, `family` and `provenance` as `null` for the entry. It also returns
  them as `null` when the entry has a `base_model` that no `model_provenance.yml` entry matches.
- A level that blocks model families refuses the entry. The refusal says GitLab doesn't know which family the model
  belongs to.
- A level that excludes developer countries refuses the entry. The refusal says GitLab doesn't know where the developer
  of the model is based.
- A level that blocks providers refuses an entry with no `provider`. An entry with a `provider` passes unless a level
  blocks that provider.
- With no `base_model`, a block on specific models matches the entry's `gitlab_identifier` instead. The entry has no
  provider variants, so when a level blocks its provider, the request is refused and isn't moved to another provider.
- The gateway skips the origin rules for a request that the client labels self-hosted, when this gateway has custom
  models enabled (`AIGW_CUSTOM_MODELS__ENABLED=true`). It checks only whether the instance allows self-hosted models.
  When custom models aren't enabled, the request runs on the GitLab-managed keys and the origin rules apply to the entry.

To make an entry checkable, set `provider`, set `base_model` to the model that its variants share, and add that
`base_model` to `ai_gateway/model_selection/model_provenance.yml` with `developer`, `developer_country` and `family`.
A `developer_country` also needs a name in `DEVELOPER_COUNTRY_NAMES` in `model_selection_config.py`.

### Thinking configuration for Claude models

Claude models support extended thinking via the `thinking` and `output_config` fields in `prompt_params`. These are
model-specific parameters — valid values and whether `thinking` is required at all differ between Claude versions —
so they are configured per model entry in `models.yml` rather than per agent.

```yaml
models:
  - name: "Claude Sonnet 4.6"
    gitlab_identifier: "claude_sonnet_4_6"
    model_class_provider: "anthropic"
    params:
      model: "claude-sonnet-4-6"
    prompt_params:
      thinking:
        type: adaptive
      output_config:
        effort: medium
```

Both fields default to `None` and are excluded from the request when not set, leaving existing models unaffected.
To experiment without touching `models.yml`, use the `AIGW_MODEL_SELECTION__PROMPT_PARAMS` environment variable:

```shell
AIGW_MODEL_SELECTION__PROMPT_PARAMS='{"claude_sonnet_4_6": {"thinking": {"type": "adaptive"}, "output_config": {"effort": "medium"}}}'
```

### Context management in prompt_params

> **Note:** Context management is currently in [Anthropic's public beta](https://platform.claude.com/docs/en/build-with-claude/context-editing).
> The API surface may change.

The `prompt_params` section supports a `context_management` field for Anthropic models. This enables automatic context
window trimming for long-running conversations (e.g., agentic workflows with many tool calls).

```yaml
models:
  - name: "Claude Sonnet 4.5"
    gitlab_identifier: "claude_sonnet_4_5_20250929"
    model_class_provider: "anthropic"
    params:
      model: "claude-sonnet-4-5-20250929"
      temperature: 0.0
      max_tokens: 16384
    prompt_params:
      timeout: 60
      context_management:
        edits:
          - type: "clear_tool_uses_20250919"
            trigger:
              type: "input_tokens"
              value: 5000
            keep:
              type: "tool_uses"
              value: 3
            clear_at_least:
              type: "input_tokens"
              value: 15000
            exclude_tools: []
```

This parameter is **Anthropic-specific**. When a non-Anthropic model is selected at runtime, `context_management` is
automatically stripped from the kwargs before the LLM call. This means it is safe to define `context_management` in
prompt YAML files that may be shared across model families — it will only take effect for Anthropic providers (including
LiteLLM with `custom_llm_provider: anthropic`).

For full configuration details, see the [Context Management section in the Prompt Registry docs](aigw_prompt_registry.md#context-management-anthropic-only).

### Determining model cost indicators

1. Find the model's `multiplier` in the [pricing multipliers](https://gitlab.com/gitlab-org/customers-gitlab-com/-/blob/main/config/billing/pricing_multipliers.yml?ref_type=heads) file.

1. Map the multiplier to a cost indicator using the table below:

| pricing multiplier                                 | cost indicator |
| -------------------------------------------------- | -------------- |
| less than or equal to `0.3`                        | `$`            |
| greater than `0.3` and less than or equal to `0.6` | `$$`           |
| greater than `0.6` and less than or equal to `1.0` | `$$$`          |
| greater than `1.0`                                 | `$$$$`         |

**Example:** For a model with the following entry in the billing multipliers file

```yaml
gpt-5.2-codex:
  - end_date: null
    multiplier: 0.8
```

The `multiplier` is 0.8, so the `cost_indicator` is `$$$`.

### Authorization

Authentication mechanisms differ across provider APIs. For cloud services like Bedrock and VertexAI, authentication is
handled externally through environment credentials, while FireworksAI requires dynamic endpoint configuration based on
regional deployment. Custom authentication logic can be implemented by extending the `parameters_for_gitlab_provider`
method in the `ai_gateway/model_metadata.py` module.

#### Proxy protocol allowlist

`proxy_provider` controls which proxy protocol endpoints may serve a model. It accepts either one protocol string, for
backward-compatible existing entries, or a list when the same model is intentionally exposed through multiple proxy
protocols. Protocol values match exactly; an omitted, null, or empty value adds the model to no protocol allowlist
through this definition.
The upstream inference service must support every configured protocol; the gateway forwards requests without translating
between protocols.

Set `proxy_provider` in the shipped `models.yml`, or in a deployment-specific patched copy of that file. Runtime
`AIGW_MODEL_SELECTION__MODEL_RELEASES` definitions do not enter proxy allowlists, because they are request-scoped;
`AIGW_MODEL_SELECTION__MODEL_PARAMS` only overrides a definition's `params` and cannot change this setting.

```yaml
# Existing single-protocol entry remains valid.
proxy_provider: anthropic
```

```yaml
# Expose the same model through both protocol endpoints.
proxy_provider:
  - anthropic
  - openai
```

#### Per-model Anthropic credentials

Models served directly by Anthropic use the shared `ANTHROPIC_API_KEY` unless their `params` carry a credential of
their own. Both options below are meant to be injected per environment through `AIGW_MODEL_SELECTION__MODEL_PARAMS`
rather than committed to `models.yml`, and they apply to the prompt registry and the `/v1/proxy/anthropic` path alike:

- `api_key`: a static key for a different Anthropic organization or workspace (for example, one with data retention
  enabled for the Fable models).
- `workload_identity`: the same routing without a static key, through
  [Anthropic Workload Identity Federation](https://platform.claude.com/docs/en/manage-claude/wif-providers/gcp). The
  gateway mints a Google-signed identity token from its Application Default Credentials (the same ADC that Vertex AI
  calls use) and exchanges it for a short-lived Anthropic access token, refreshed before expiry. The two fields are
  mutually exclusive.

`AIGW_MODEL_SELECTION__MODEL_PARAMS` and `AIGW_MODEL_SELECTION__PROMPT_PARAMS` also apply to the
`AIGW_MODEL_SELECTION__MODEL_RELEASES` entry with the same `gitlab_identifier`, so a release that replaces a
`models.yml` entry keeps the per-environment credentials.

```shell
AIGW_MODEL_SELECTION__MODEL_PARAMS='{
  "claude_fable_5_1": {
    "workload_identity": {
      "federation_rule_id": "fdrl_...",
      "organization_id": "00000000-0000-0000-0000-000000000000",
      "service_account_id": "svac_...",
      "workspace_id": "wrkspc_..."
    }
  }
}'
```

`workload_identity` fields:

| Field | Required | What it is |
| --- | --- | --- |
| `federation_rule_id` | Yes | The `fdrl_...` rule in the Claude Console that maps the Google identity to an Anthropic service account. |
| `organization_id` | Yes | The Anthropic organization UUID. |
| `service_account_id` | Yes | The `svac_...` service account the rule targets. |
| `workspace_id` | When the rule covers more than one workspace | The `wrkspc_...` workspace the token is scoped to. |
| `audience` | No, defaults to `https://api.anthropic.com` | The `aud` claim requested on the Google identity token. It must equal the rule's `match.audience`. |

In GCP the workload's attached service account signs the identity token directly. For local development, ADC is a
user credential that cannot mint identity tokens for a custom audience, so log in with service account impersonation:

```shell
gcloud auth application-default login --impersonate-service-account=<email>
```

This is the supported local path. It needs `roles/iam.serviceAccountTokenCreator` on the target account (the ADC login itself needs `getAccessToken`).
Impersonating a service account from a different Google account or project than ADC resolves to is not supported.

The federation rule should pin the Google service account's `sub` (its numeric unique ID) and `email` claims; see
the Anthropic guide linked above. To check what identity ADC resolves to before configuring the rule:

```shell
gcloud auth application-default print-access-token >/dev/null && echo "ADC ok"
gcloud iam service-accounts describe <email> --format='value(uniqueId)'
gcloud auth print-identity-token --impersonate-service-account=<email> \
  --audiences=https://api.anthropic.com --include-email \
  | jq -rR 'split(".")[1] | gsub("-";"+") | gsub("_";"/") | @base64d | fromjson'
```

## Catalog storage

The model catalog is the data in `models.yml`, `unit_primitives.yml` and `model_restrictions.yml`.
`ModelSelectionConfig` reads it through a `CatalogProvider` (`ai_gateway/catalog/`), validates it and keeps it in
memory as one snapshot. `AIGW_MODEL_SELECTION__CATALOG__STORAGE` selects the provider:

- `file` (default): the three files shipped in the image, which is today's behavior. Self-hosted gateways get
  their selectable model list from their GitLab instance, but still resolve the self-hosted model families (for
  example `Self-Hosted Claude`) from the shipped `models.yml`, so they keep using `file`. This option is not meant to
  stay: once those families live in code, it goes away.
- `env`: one single-file catalog in `AIGW_MODEL_SELECTION__CATALOG__CONTENT`, set at deploy time. For GitLab.com,
  where the catalog repository's activation job writes it to Vault and a deployment picks it up. See
  [Catalog from an environment variable](#catalog-from-an-environment-variable).

A single-file catalog (`catalog.yml`) holds the top-level keys of the three files in one document: `models`,
`configurable_unit_primitives`, `flows` and `restricted_models`, each with the schema it has in its file. An
optional `version` key names the catalog version; the activation job sets it to the release tag, so it is not
edited by hand. `python -m ai_gateway.catalog combine` prints the shipped files as one such catalog, comments
and YAML anchors included, and checks that it parses to the same data as the separate files.

With storage `env`, AI Gateway and the Duo Workflow Service load the catalog at startup and run
`ModelSelectionConfig.validate()` on it, with the environment overrides applied, before they take traffic. If the
catalog cannot be read or is invalid, the process does not start: the deployment stops and the previous revision
keeps serving. With storage `file`, the catalog still loads on first use, and this repository's CI checks it.

`model_provenance.yml`, each base model's developer, country and family, ships in the image and isn't part of a
single-file catalog. A served catalog whose base models differ from the image's has no origin data for them, so it
fails validation, and with storage `env` the process doesn't start.

The metric `model_catalog_version_info{storage, version}` is `1` for the catalog version in use. With storage
`env`, the version is the release tag, so a dashboard shows which release each service runs.

`ModelSelectionConfig.refresh()` loads the catalog again and swaps the new snapshot in as one step. If the load
fails, the current snapshot stays in use. Each public method reads one snapshot from start to end, so a swap never
gives a caller, for example, the feature lists of one version and the model definitions of the next.

### Validate a catalog

```shell
# The catalog files shipped in this checkout or image
poetry run python -m ai_gateway.catalog validate

# A single-file catalog, for example in the catalog repository's CI. The file can also hold an encoded value.
poetry run python -m ai_gateway.catalog validate path/to/catalog.yml
```

The command runs the same checks as `ModelSelectionConfig.validate()`. It exits with `0` when the catalog is valid
and `1` when it is not. Environment overrides such as `AIGW_MODEL_SELECTION__DEFAULT_MODELS` are not applied.

### Catalog from an environment variable

With `AIGW_MODEL_SELECTION__CATALOG__STORAGE=env`, the catalog is the value of
`AIGW_MODEL_SELECTION__CATALOG__CONTENT`. The value cannot change while a process runs, so a new catalog takes a new
deployment, and starting an instance needs no network access. When the deployment pins the secret values it read,
every instance of a revision serves the same catalog, and rolling back a revision also rolls back its catalog.

The value is the catalog as compact JSON, compressed with `gzip` and encoded as base64. Encoding keeps it small: the
shipped catalog is about 70 KB as JSON and about 8 KB encoded, which keeps it well below the size limits for
environment variables and secrets on Cloud Run and in Secret Manager. AI Gateway also accepts the
catalog as plain JSON or YAML, which is easier to read in tests and local development.

```shell
# Validate a catalog file and print the value. It prints nothing when the catalog is invalid.
poetry run python -m ai_gateway.catalog encode catalog.yml --version v12 > value.txt

# Show the catalog in a value, for example the one in Vault
poetry run python -m ai_gateway.catalog decode < value.txt

# Run AI Gateway with it
export AIGW_MODEL_SELECTION__CATALOG__STORAGE=env
export AIGW_MODEL_SELECTION__CATALOG__CONTENT="$(cat value.txt)"
```

On GitLab.com, the catalog repository is the source of truth. A change to its `catalog.yml` goes through a merge
request, CI runs `validate` with the AI Gateway image, and CODEOWNERS approve it. The manual activation job then
runs `encode` with the next release tag, writes the value to the Vault secrets of `ai-gateway` and
`duo-workflow-svc`, and creates the release. A person then deploys both services. The value is never edited by
hand or assembled from CI inputs: a regenerated value always matches the reviewed file, including entries that were
removed from it.

#### Feature flag rollout

With `AIGW_MODEL_SELECTION__CATALOG__FEATURE_FLAG_ROLLOUT=true`, the catalog from storage is served only to requests
with the `ai_model_catalog` feature flag. Every other request, and every use outside a request (for example code
that runs at startup), gets the files shipped in the image. Both catalogs are loaded at startup, and the metric
reports both: the shipped files as storage `file`. Once the flag is enabled for everyone, the setting is removed,
and so are the shipped files.

During the rollout, both catalogs have to describe the same models, or flagged and unflagged users see different
lists. `python -m ai_gateway.catalog combine` gives the catalog repository the shipped files as one `catalog.yml`.

The flag comes from a request header, so it doesn't decide the checks that deny access. Model restrictions and
`requires_paid_credits` are checked against both catalogs, and the stricter result applies: a model that either
catalog restricts or marks as paid is restricted or paid for every request.

## Configuring model selection

Each Unit Primitive can be configured with:

- A default model
- A set of selectable models
- Beta models available for testing
- Developer-only models (restricted to GitLab team members)

Unit primitive groups are defined in `ai_gateway/model_selection/unit_primitives.yml` and the following properties are available:

- `feature_setting`: An identifier used to refer to the feature name
- `unit_primitives`: the list of unit primitives that belong to this group, as defined in
  the [cloud_connector](https://gitlab.com/gitlab-org/cloud-connector/gitlab-cloud-connector/-/blob/main/src/python/gitlab_cloud_connector/gitlab_features.py#L19)
- `default_models`: (required) the model(s) used when no tag matches or no tag is specified. Each entry is either a
  plain `gitlab_identifier` string or an object with `identifier` and an optional `weight`. When several models are
  listed, traffic is distributed across them (see
  [Traffic splitting between default models](#traffic-splitting-between-default-models)).
- `models_for_tags`: (optional) a map of tag strings to a `gitlab_identifier` value, or to an object with `models` and `keywords`, enabling per-task model routing (see [Model tag configuration](#model-tag-configuration)). `small` and `large` are conventional tags but any string is valid.
- `selectable_models`: a list of `gitlab_identifier` for the models that the user can select from
- `beta_models`: a list of models that are not fully supported but users can select from
- `dev`: optional nested configuration for developer-only models with the following fields:
  - `selectable_models`: models only visible to GitLab team members
- `deprecated_models`: (optional) a list of models being deprecated for this feature specifically, while remaining
  fully supported for other features (see [Feature-scoped model deprecation](#feature-scoped-model-deprecation)).
  Each entry has:
  - `identifier`: the `gitlab_identifier` of the model, must also be listed in this feature's `selectable_models`
  - `deprecation_date`: indicates when the model becomes deprecated for this feature (e.g., `2025-10-08`)
  - `removal_version`: specifies the GitLab version after which the model will no longer be offered for this feature
    (e.g., `18.8`)

Example:

```yaml
configurable_unit_primitives:
  - feature_setting: "duo_chat"
    unit_primitives:
      - "ask_build"
      - "ask_commit"
    default_models:
      - "claude_sonnet_4_5_20250929"
    selectable_models:
      - "claude_sonnet_4_5_20250929"
      - "claude_sonnet_4_20250514"
    dev:
      selectable_models:
        - "claude_sonnet_4_5_20250929"
        - "claude_haiku_4_5_20251001"
  ```

## Traffic splitting between default models

`default_models` accepts more than one entry, distributing traffic for the feature across the listed models. Each
entry can carry an optional `weight` controlling what percentage of traffic is routed to it. This is typically used
to split traffic between vendors for the same model (for example, Anthropic API and Vertex AI variants of the same
Claude model) or to ramp up a new model gradually.

```yaml
configurable_unit_primitives:
  - feature_setting: "duo_chat"
    unit_primitives:
      - "duo_chat"
    default_models:
      - identifier: "claude_sonnet_4_6_vertex"
        weight: 70
      - identifier: "claude_sonnet_4_6"
        weight: 30
```

Rules:

- Weights are relative — they are passed directly to `random.choices`, so they don't need to sum to 100. In the
  example above, `claude_sonnet_4_6_vertex` serves roughly 70% of requests and `claude_sonnet_4_6` the remaining 30%.
- Weights must be 0 or more, and at least one weight in a feature must be above 0. Both checks run at startup.
- Weights are all-or-nothing within a feature: if any entry has a `weight`, **every** entry in that feature's
  `default_models` must have one. A mix of weighted and unweighted entries fails validation at startup.
- When no entry has a `weight`, traffic is distributed uniformly across all listed models (equivalent to giving every
  entry the same weight).
- Plain strings are still accepted and behave the same as an unweighted entry, so `- "claude_sonnet_4_6_vertex"` is
  equivalent to `- identifier: "claude_sonnet_4_6_vertex"`.
- The selection is made per request, so the observed split converges to the configured ratio only over a sufficiently
  large volume of requests.

## Model tag configuration

Features that route different tasks to different models (for example, a lightweight model for simple subtasks and a powerful model for complex ones) can declare this in `unit_primitives.yml` using `models_for_tags` alongside the required `default_models`.

For how Duo Developer chooses the `small` or `large` tag per request, see the [model routing design document](model_routing/index.md).

### Configuring tags in `unit_primitives.yml`

Use `models_for_tags` to map tag strings to `gitlab_identifier` values. `default_models` is always required and is used when no tag matches or no tag is specified. `small` and `large` are conventional tags that preserve the previous two-bucket semantics, but any string is valid. No changes to `models.yml` are required — model resolution is driven entirely by `models_for_tags` in `unit_primitives.yml`:

```yaml
configurable_unit_primitives:
  - feature_setting: "duo_agent_platform"
    unit_primitives:
      - "duo_agent_platform"
    default_models:
      - claude_sonnet_4_6_vertex
    models_for_tags:
      small: claude_haiku_4_5_20251001_vertex
      large: claude_sonnet_4_6_vertex
      claude: claude_sonnet_4_6_vertex
      reasoning: claude_opus_4_7_vertex
```

A tag can also be written as an object. `models` accepts more than one entry and load-balances across provider variants of the same model, the way `default_models` does. `keywords` selects the tag from the request goal (see [Routing the default model by goal](#routing-the-default-model-by-goal)). Both spellings can appear in the same file:

```yaml
configurable_unit_primitives:
  - feature_setting: "duo_developer"
    unit_primitives: []
    default_models:
      - claude_sonnet_4_6_vertex
    models_for_tags:
      large:
        models:
          - claude_sonnet_4_6_vertex
        keywords:
          - refactor
          - concurrency
      small:
        models:
          - claude_haiku_4_5_20251001_vertex
        keywords:
          - typo
          - docstring
```

Keyword rules are routing hints and never a security boundary: they are sensitive to wording and can be triggered deliberately. `/v1/models/definitions` reports one model per tag, so a tag listing several models shows its first.

### Routing the default model by goal

Duo Workflow Service routes a request when GitLab Rails pushes the `duo_developer_model_routing` feature flag.
Rails pushes the flag only when all of these are on:

- The `duo_developer_model_routing` feature flag, for the user.
- Feature preview.
- The Auto model routing setting.

Rails reads both settings for the top-level group on GitLab.com, and for the instance on GitLab Self-Managed.

Duo Workflow Service routes the request once, when the workflow starts and before the flow is built, so every turn of the flow runs on the same model.
It reads the task: the goal of the `StartWorkflowRequest`.
The title and description of the triggering issue or merge request (from the `agent_platform_resource_context` additional context) go to the classifier in a separate `context` block, which the prompt says is background, not the task.
Every entry point sends a goal, but many goals only link to the issue or merge request, so the prompt sizes the work the context describes when the goal only points to it.
The task and the context share a 6,000-character cap, and at least 2,000 characters are kept for the context, so a long goal, such as one with an inlined Workplan, can't crowd it out.
Keyword hints come from the goal alone, so words in the issue or merge request that the goal didn't ask about can't raise the tier.
A session started by a mention is read differently, because the comment is the task:

- The task is the discussion that ends with the mention (`triggering_conversation` in the `agent_platform_trigger_context` additional context).
- The issue or merge request is the context, as for other sessions.

The model behind the `classifier` tag, or the `small` tag when no `classifier` tag is configured, then classifies the task with the `classify_goal_tier` prompt, answering `small`, `medium`, or `large` under an eight-second timeout. When the classifier is torn between two tiers, or the request and its context do not state exactly what the task is, it picks `medium`. When it was torn, its one-sentence reason on the second line names both tiers. A timed-out call is canceled in the background, so a slow cancel doesn't delay the session.
An answer that names a tag in `models_for_tags` makes that tag's model the request's `default`.
HTML comments, such as the guidance in issue and merge request templates, are removed from the issue or merge request text before routing, so the classifier doesn't read them.
A timeout, an error, or an answer that isn't a tag keeps the configured `default_models`, and requests that name an explicit model `identifier` are never routed.

Before the classifier runs, the task is scored against each tag's `keywords` with BM25, and the first matching tag (in the order tags are declared in `models_for_tags`) is passed to the classifier as a hint.
A keyword matches when the task scores at least 75% of what the keyword scores against itself: a one-word keyword matches wherever it appears, but half of a phrase, such as `race` for `race condition`, does not.
Matching ignores case, links, and @mentions, and allows plain plural and verb endings, so `typo` matches `typos` but not `typography`.

The keyword lists come from the goal templates GitLab Rails renders for assignments, review requests, and mentions (`ee/app/models/ai/catalog/goal_templates/developer/`) — that template text is the whole goal for those requests and dictates the level of effort, so keep the lists free of words it contains. As a result, sessions whose goal is only template text, such as assignments and review requests, get no keyword hint. Mentions still get hints from the comment. See the [model routing design document](model_routing/index.md).

Components that declare their own `model_tags` are unaffected: they keep resolving through `ModelMetadataByTag.get`.

#### Choosing the models in each tier

The models in each tier live in `unit_primitives.yml`, not on this page, because they change with model releases. When you add or swap a model in a tier:

- Back the change with a SWE Bench Pro run on the [DAP model eval dashboard](https://dap-model-eval-ac274e.gitlab.io/), compared against the feature's default model.
- Keep at least one model in every tier that doesn't require paid credits, so trials still route. `ModelSelectionConfig.validate()` rejects a tag where every model requires paid credits.
- Mix vendors within a tier where the evals allow it, so a team that turns off one provider or model family still has a model in each tier.
- Add an entry to the [Auto routing changelog](model_routing/changelog.md) in the same merge request.

If a tier has no usable model for a request, routing keeps the default model. It never moves the request to a different tier.

#### Routing telemetry

With the flag on, every workflow start where the classifier answers with a tag emits one structured log line and one `duo_workflow_model_routing_decision` internal event ([definition](../config/events/duo_workflow_model_routing_decision.yml)). The log line carries every field below by name. The event carries each value once, using Snowplow's built-in columns where they fit:

| Log field               | Event field                                    | Meaning                                                                                                                                                                                  |
| ----------------------- | ---------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `workflow_id`           | `value` (numeric) and `ai_context.workflow_id` | The workflow ID from the start request.                                                                                                                                                  |
| `tag`                   | `label`                                        | The tag the request was routed to.                                                                                                                                                       |
| `outcome`               | `property`                                     | `routed` when the tag resolved to its own model; `fallback_default` when the tag has no resolvable model and the request kept the default. A fallback is also logged at `warning` level. |
| `source`                | `extra.source`                                 | Which entry point started the session: the workflow's `source_type` in GitLab, such as `web_chat`, `duo_cli_run`, or `flow_trigger`. Null when GitLab sent none, or a value that is not a lowercase enum name of up to 64 characters. |
| `trigger_event`         | `extra.trigger_event`                          | The event that started a flow-triggered session, such as `mention` or `assign`. Null when no event started the session, the trigger context does not parse, or the event name is not a lowercase enum name of up to 64 characters. |
| `feature_setting`       | `extra.feature_setting`                        | The feature setting whose `models_for_tags` was matched.                                                                                                                                 |
| `matched_keywords`      | `extra.matched_keywords`                       | The keyword hint: every keyword of the first matching tag found in the task, in policy order. Empty when no keyword matched. Can belong to another tag when the classifier overrode it.  |
| `gitlab_identifier`     | `extra.gitlab_identifier`                      | The model the request is served by.                                                                                                                                                      |
| `classifier_identifier` | `extra.classifier_identifier`                  | The classifier model that picked the tag: the `classifier` tag's model, or the `small` tag's when there is none.                                                                         |

No routing log line or event is emitted on the bypass paths (flag off, explicit `identifier`, an answer that isn't a tag, a timeout, or an error), because nothing was routed.

Separately, the `Classified goal tier` log line is written for every classifier call that answers or times out, so it also covers an answer that isn't a tag and a timeout. It carries the model's `stop_reason` and, only where request data may be logged (the `expanded_ai_logging` feature flag, request logging with `AIGW_LOGGING__ENABLE_REQUEST_LOGGING`, or verbose AI logs on custom models), its `reasoning`: the text after the tier. `request_chars` and `resource_chars` are the lengths of the request and of the issue or merge request text the classifier read, so they show whether the context was there and how the cap split them. Use these fields to investigate why the classifier picked a tier.

`tag` and `matched_keywords` never contain text from the task. `matched_keywords` is copied from the `keywords` lists in `unit_primitives.yml`, and a classifier answer that isn't a tag declared in `models_for_tags` produces no event.

Routing runs only when a workflow starts, so each workflow emits at most one routing event. A resumed workflow isn't routed again and emits nothing.

`workflow_id` is the join key to billing: the routing event carries it as `ai_context.workflow_id`, and the billing event for the same workflow carries it as `metadata.workflow_id`, next to `llm_operations`.
Each operation's `model_id` is the provider-reported model name, not a `gitlab_identifier`, so map `gitlab_identifier` to its `params.model` in `models.yml` before comparing them.
Billing also covers resumed runs, which aren't routed again and can be served by a different model than the routing event names.

### Overriding tags with an environment variable

`AIGW_MODEL_SELECTION__MODELS_FOR_TAGS` replaces `models_for_tags` at runtime, without editing
`unit_primitives.yml`. It takes a JSON object mapping a `feature_setting` to a tag-to-model map,
and works the same way as `AIGW_MODEL_SELECTION__DEFAULT_MODELS`:

```shell
# Route every tag for one feature to a single model
AIGW_MODEL_SELECTION__MODELS_FOR_TAGS='{"duo_developer": {"small": "gpt_5_3_codex", "large": "gpt_5_3_codex"}}'

# Clear one feature's tag routing, so every tag falls back to default_models
AIGW_MODEL_SELECTION__MODELS_FOR_TAGS='{"duo_developer": {}}'

# Clear tag routing for every feature
AIGW_MODEL_SELECTION__MODELS_FOR_TAGS='{"*": {}}'
```

Use `*` as the `feature_setting` to apply one map to every feature. A feature-specific key takes
precedence over the wildcard, so `'{"*": {}, "duo_chat": {"small": "..."}}'` clears every
feature except `duo_chat`. Unknown feature settings are ignored.

The override names one model per tag, so any `keywords` the YAML declared for that tag do not
survive it: goal routing falls back to `default_models` for an overridden feature.

This is intended for evaluation and local testing, where results must attribute cleanly to one
model. It is an environment-level override, not a per-request one.

### How tag resolution works

The `ModelMetadataByTag` class wraps one or more `ModelMetadata` instances and exposes a `get(model_tags)` method that resolves the right model for the requested tags.

- When `model_tags` is `None`, the `default` model is returned.
- When `model_tags` is a single string, the model mapped to that tag is returned (or `default` if the tag is not configured).
- When `model_tags` is a list, the first tag that maps to a configured model wins (first-match semantics). If no tag is configured, the `default` model is returned.

### Expressing tag preference in components

Components in `duo_workflow_service` declare their preferred model via the `model_tags` field on `BaseComponent`. It defaults to `None`, which resolves to one of the feature's `default_models`.

In flow YAML configs:

```yaml
components:
  - name: plan
    type: AgentComponent
    model_tags:
      - large
      - claude
  - name: code
    type: AgentComponent
    model_tags:
      - small
```

At runtime the component calls `get_model_metadata(self.model_tags)` to obtain the appropriate `ModelMetadata` for that invocation.

> **Deprecated field — `model_size_preference`**: The previous `model_size_preference: small | large` field on
> `BaseComponent` has been replaced by `model_tags`. For backward compatibility, Flow Registry v1 configs that still
> set `model_size_preference` continue to work — the value is automatically mapped to `model_tags` at parse time
> (e.g. `model_size_preference: "small"` is equivalent to `model_tags: "small"`). When both fields are present,
> `model_tags` takes precedence. Migrate all new and updated flows to use `model_tags`.

### Context helpers

The resolved `ModelMetadataByTag` is stored in `current_model_metadata_with_size_context` (set by `ModelMetadataInterceptor`). Use the `get_model_metadata(model_tags)` helper from `lib.context` to retrieve the right instance for the current request:

```python
from lib.context import get_model_metadata

metadata = get_model_metadata("small")           # returns None if context is not set
metadata = get_model_metadata(["large", "claude"])  # first matching tag wins (first-match semantics)
metadata = get_model_metadata()                  # returns the default model
```

### Documentation

Models per feature and default models are documented in the following pages:

- [GitLab Duo Agent Platform](https://docs.gitlab.com/user/duo_agent_platform/model_selection/)
- [GitLab Duo (Classic)](https://docs.gitlab.com/user/gitlab_duo/model_selection/)

If you change models for a feature, update the corresponding page.

There's an [open issue](https://gitlab.com/gitlab-org/gitlab/-/work_items/587907) to explore automation for these updates. Until then, manual updates are required to keep our customer documentation accurate.

## Model boundary rollout

The model boundary limits which models a request can run, by where the model runs, family, model, developer country
and provider. GitLab Rails writes the boundary into the token of each request, or into the `x-gitlab-model-boundary`
header beside a CustomersDot token. A request with no boundary runs as it did before.

A country exclusion reads each model's `developer_country` from `model_provenance.yml`. A gateway older than the
release that records the countries serves none, so there a country exclusion blocks every model. That includes a
self-hosted gateway that runs an older version than its GitLab instance.

The AI Gateway and the Duo Workflow Service each confirm the boundary they applied:

- The AI Gateway adds `x-gitlab-model-boundary-applied` to the HTTP response of each request that a boundary check
  ran on: the routes that run a model, such as prompts, chat, code suggestions, embeddings and the `/v1/proxy/*`
  routes. The gateway refuses a malformed boundary, and that refusal gets no header. Docs search runs no model, and
  Amazon Q runs outside the boundary on the customer's own AWS role, so neither gets the header.
- The Duo Workflow Service sends the same value as gRPC initial metadata, and lists `model_boundary` in its
  capabilities.
- `GET /v1/models/definitions` reports `model_boundary_version`, the claim shape that the gateway enforces. GitLab sends
  a request that relies on the boundary only to a gateway that reports it.

A GitLab release that checks the confirmation refuses a successful response that lacks it whenever the boundary
refuses anything. A service that doesn't confirm doesn't fail open: GitLab stops the response instead. Deploy in this
order:

1. Ship this change to the GitLab-operated Duo Workflow Service and AI Gateway before any instance turns the `model_boundary` flag
   on. An older Duo Workflow Service or AI Gateway can't send the confirmation, so a run that reaches it stops.
1. For the HTTP paths, ship the AI Gateway before GitLab Rails. A Rails release that expects the confirmation, sent to
   an older gateway, stops the request.
1. Turn the flag on last.

The confirmation shows that the service that answered applied the boundary. It can't stop an older Duo Workflow Service
from calling a model before its first action reaches Workhorse. Nothing from that run reaches the person, but the call
has happened. On an older Duo Workflow Service, a first action that takes longer than 20 seconds (execute) or 10 seconds
(detached execute) is stopped after the response is committed, and the stop is only logged.

A Duo Workflow Service stream that carries a boundary ends when its token expires. For the switch that turns that off,
see [Model boundary token expiry in Duo Workflow Service](#model-boundary-token-expiry-in-duo-workflow-service).

### What ran, and the Agentic Chat note

A governed request also says which model answered it:

- An AI Gateway response below 400 carries `x-gitlab-model` (the catalog identifier), `x-gitlab-model-provider` (its
  catalog provider) and `x-gitlab-policy-version` (every level's policy version, top first). Error responses, refusals
  and requests without a boundary carry none of them. The authentication middleware removes any copy that something
  inside the app, such as a proxied provider, adds.
- The Duo Workflow Service sends the same three values as gRPC trailing metadata on `ExecuteWorkflow`, once the run's
  models are settled. They name the run's default model after any re-route and the flat-rate check. A run whose default
  classifier routing replaced sends none of them, and neither does a run that ran no model or ended refused.
- A self-hosted model is named by the identifier Rails sent, on the reserved provider `self-hosted`. A gateway that
  serves no custom models runs such a request with GitLab-managed keys, so there it names nothing.

When the boundary changed what ran, Agentic Chat shows a note, such as "Answered by Claude Haiku 4.5 on Anthropic.
acme/platform doesn't allow Bedrock." The Duo Workflow Service writes it as a chat log entry with
`message_sub_type` `model_boundary_note`, on each new question, and never into the conversation the model sees. A
turn that a forced tool call ends, or whose default classifier routing replaced, gets no note.

GitLab Rails sends the model it set aside for a request in the `x-gitlab-model-boundary-set-aside` header, or the
reserved value `self-hosted` when where models run set aside a self-hosted model. The Duo Workflow Service reads it
only beside a token that no client holds, and it never changes what runs. Deploy the Duo Workflow Service before the
GitLab release that sends this header.

## Feature allowlist for GitLab-managed models

GitLab Rails offers only the models that `GET /v1/models/definitions` lists for a feature. The gateway applies the
same lists on the server, in `check_client_model_metadata` (`ai_gateway/feature_allowlist.py`). Request paths call
it where client-supplied model metadata enters: the `model_metadata` field of an HTTP body, the
`x-gitlab-agent-platform-model-metadata` gRPC header of the Duo Workflow Service, and routes that build metadata from
their own payload, such as the legacy `model_provider` and `model_name` fields of `/v2/code/completions`.

A feature's allowlist is the union of its `default_models`, `selectable_models`, `beta_models`, `dev.selectable_models`
and `models_for_tags` entries (`UnitPrimitiveConfig.allowed_model_identifiers`).

The check uses the allowlist of the feature that the route serves. A route that passes no feature uses the client's
`feature_setting`, so the client can name the feature whose allowlist suits it. This fallback stays until the routes
derive the feature themselves: from the prompt on HTTP, and from the flow on the Duo Workflow Service.

On HTTP, `ModelConfigMiddleware` runs the check on the `model_metadata` field of each request body. For a route that
serves one feature, the middleware passes that feature: the `/v1/embeddings/code_embeddings` routes use
`embeddings_code`. For other routes it passes no feature, so the client's `feature_setting` selects the allowlist. In
`enforce` mode the middleware answers HTTP 403 with `{"detail": "<reason>"}` before the route runs. The code
embeddings routes serve the model that the check returns, so `fallback` mode serves the `embeddings_code` default
there. They build the model from the request body only to answer HTTP 422 for metadata that is not valid. The route
payloads do not call the check yet.

On the `/v1/prompts/<prompt_id>` and `/v2/prompts/<prompt_id>` routes, the allowlist depends on the prompt version,
and only the route resolves the version. So the middleware sets no model metadata for these routes. The route runs the
check before it builds the prompt, in `check_prompt_model_metadata` (`ai_gateway/api/v1/prompts/invoke.py`), and
answers HTTP 403 in `enforce` mode. The check uses the `models_from` of the version that the client's model resolves, or of the version
in `base` when the folder of the model's family has no matching version or declares no `models_from`
(see [Models of prompts served over HTTP](aigw_prompt_registry.md#models-of-prompts-served-over-http)). For a prompt
that GitLab Rails calls, `models_from` is the feature that Rails sends. Rails takes it from the unit primitive of the
call, not from the prompt ID: for example, `chat/explain_code` uses `duo_chat_explain_code`, and `categorize_question`
uses `duo_chat`. The registry picks the default model of a request without model metadata from the same `models_from`.
The route reads `models_from` from the prompt that the ID loads, so each spelling of the ID that loads the prompt,
for example `chat/explain_code/` or `review/review_merge_request`, gets the same allowlist.

In `fallback` and `enforce` mode, the routes refuse a call to a prompt version without `models_from` with HTTP 403,
with or without model metadata (`check_prompt_served_over_http` in `ai_gateway/feature_allowlist.py`). Such a version
runs only in the Duo Workflow Service or behind another route, and over HTTP its client could select the allowlist with
`feature_setting`. The routes refuse the call after the registry resolves the version, so a prompt or a version that
does not resolve keeps its own error, such as HTTP 400 or 422. The refusal is logged as a `Model allowlist mismatch`
with the reason `prompt_without_models_from` and the `prompt_id`. `log` mode serves the call and logs the same event.
`off` mode and a gateway that serves custom models skip the refusal, because only the self-hosted connection test calls
`model_configuration/check`, which declares no `models_from`.

In `log` mode, the check of a version without `models_from` uses the client's `feature_setting`, and the route logs a
`Model allowlist note` when a named model would not pass the allowlist of the feature that `feature_setting_for_prompt_id`
derives from the first part of the prompt ID: `prompt_feature_unknown` when the derived feature does not exist, and
`prompt_feature_model_not_allowed` when its allowlist does not have the model. The note has the `prompt_id`, and its
`feature_setting` is the derived feature. It changes nothing in any mode, and a request whose `feature_setting` is the
derived feature gets no note.

When you add a prompt that GitLab Rails or another client calls on the prompt routes, set `models_from` in each of its
versions to the feature setting that the client sends for it. The routes refuse a version without it. Add any other
prompt to `_GRAPH_NODE_PROMPT_IDS`, `_IN_PROCESS_PROMPT_IDS` or `_PROMPTS_WITHOUT_MODELS_FROM` in
`tests/prompts/test_registry.py`. `test_every_prompt_declares_its_models_or_is_listed` fails until you do one or the
other.

On the Duo Workflow Service, `ModelMetadataInterceptor` runs the check on the default model that it resolves from the
`x-gitlab-agent-platform-model-metadata` header. It passes no feature, so the client's `feature_setting` selects the
allowlist. The tag models come from the same `feature_setting`, so they are in its allowlist already. In `fallback`
mode the interceptor serves the feature's default model instead. For a `feature_setting` that does not exist, it
leaves the call on the prompt's own default model, as a call without the header. In `enforce` mode it rejects the call
with gRPC `PERMISSION_DENIED` before the call runs. The log events have the gRPC `method`.

A gateway without custom models serves GitLab-managed models only, so it accepts a fixed set of providers. Over HTTP
it accepts `gitlab` and `amazon_q`, which GitLab Rails sends, and `anthropic`, `vertex-ai` and `fireworks_ai`, which
the legacy code completions fields send. On the Duo Workflow Service it accepts `gitlab` and `amazon_q`, and the
server-built `fireworks_ai` and `mistral` shapes that the resume replays. Any other provider value, such as a
self-hosted provider (`openai`, `litellm`) or an unknown string, resolves a GitLab-managed model all the same and is
refused rather than checked. Amazon Q carries its own role and is not checked. Metadata that the gateway builds itself
is never checked. A gateway that serves custom models (`AIGW_CUSTOM_MODELS__ENABLED=true`) runs every model on the
operator's own keys, so it skips the check altogether, whatever the mode.

The check looks at:

- A provider this gateway does not serve. In `fallback` and `enforce` mode the request is refused, because there is
  nothing valid to fall back to. In `log` mode the remaining checks still run, so the log shows what the request
  would meet once the provider is fixed.
- A named model (`identifier` or `name`) that is not in the allowlist of the request's `feature_setting`. A route
  that knows which feature it serves passes that feature, and it wins over the client's value.
- A request for the default model of a feature other than the one the route serves. The route's default is served
  instead in `fallback` and `enforce` mode. This is not refused, because some clients still send another feature's
  name on a few paths.
- A named GitLab-managed model with no `feature_setting`. On HTTP there is nothing to check it against. On the Duo
  Workflow Service the model is kept and the request is logged as a note, because the resume replay of a checkpointed
  model has this shape.
- A named GitLab-managed model with a `feature_setting` that does not exist. Both surfaces handle it the way HTTP
  handles a named model with no `feature_setting`.
- `identifier` sent together with `name` for a GitLab-managed model.
  - For `provider: gitlab`, the gateway resolves the model from `identifier`, the GitLab identifier that GitLab clients
    send, and ignores `name`. The request is logged as a `name_ignored` note. An `identifier` that is not in
    `models.yml`, such as `vertex_ai/claude-opus-4-8`, is not a model, so the gateway does not build the metadata. A
    route that takes the metadata from `ModelConfigMiddleware` runs the request without it and logs a
    `Model metadata not applied` warning, and code embeddings returns HTTP 422. A bare `name` still resolves the model, because the Duo Workflow Service resume replays a
    checkpointed model in this shape.
  - For another provider string on a gateway without custom models, the gateway resolves the model from `name` and
    ignores the raw `identifier` in every mode, so the `identifier` never becomes the wire model. For example,
    `{"provider": "vertex-ai", "name": "claude_sonnet_4_6_vertex", "identifier": "vertex_ai/claude-opus-4-8"}` runs
    Claude Sonnet 4.6. The request is logged as an `identifier_ignored` note. A gateway with custom models keeps both,
    because a self-hosted model sends its family as `name` and the operator's model as `identifier`.
  - A client `endpoint` or `api_key` is not handled here; `validate_custom_endpoint` rejects both on a gateway without
    custom models.
- A `dev` model or a deprecated model (logged only).

`AIGW_MODEL_SELECTION__FEATURE_ALLOWLIST_MODE_HTTP` selects the behavior on the AI Gateway HTTP routes, and
`AIGW_MODEL_SELECTION__FEATURE_ALLOWLIST_MODE_DWS` on the Duo Workflow Service. Each surface reads only its own
variable, so you can set both in the same environment:

| Mode | Behavior |
|------|-----------|
| `off` | No check. |
| `log` | Log mismatches, change nothing. |
| `fallback` | Serve the feature's default model instead of a model that is not allowed. A named model without a `feature_setting` on HTTP, or with an unknown one, falls back to the prompt's default model. Refuse a prompt route call to a prompt version without `models_from` with HTTP 403. This is the default on both surfaces. |
| `enforce` | Reject a model that is not allowed: HTTP 403, gRPC `PERMISSION_DENIED`. Refuse a prompt route call to a prompt version without `models_from` with HTTP 403. |

Every mismatch is logged as `Model allowlist mismatch` with a `reason` (`provider_not_served`, `model_not_allowed`,
`feature_mismatch`, `missing_feature_setting`, `unknown_feature`, `prompt_without_models_from`), the `mode`, the
`surface` (`http` or `dws`), the `feature_setting` the check used (the route's feature when the route passes one, else
the client's), the `client_feature_setting` as the client sent it, the `requested_name` and `requested_identifier` as
the client sent them, the `checked_identifier` of the model that the check got, the `served_identifier` of the model
that the check serves, and the caller's context such as the request `path`. The `served_identifier` is empty when the
gateway refuses the request, or serves the prompt's default model. Endpoint and key values are never logged. One
request can log more than one mismatch, so count by `reason` or by correlation ID rather than by event. Informational
cases (`missing_feature_setting` on the Duo Workflow Service, `dev_model`,
`deprecated_model`, `name_ignored`, `identifier_ignored`, `prompt_feature_unknown`, `prompt_feature_model_not_allowed`) are logged as
`Model allowlist note`. A note changes nothing, so its `served_identifier` is the model at the point of the note. A
later mismatch of the same request can still replace that model.

Each mismatch and note also has the `outcome` of the check in the current mode, and the `enforce_outcome` that
`enforce` mode would have. The values are:

- `served`: the request keeps its model.
- `replaced`: the gateway serves another model, such as the feature's default or the prompt's default.
- `refused`: the gateway rejects the request with HTTP 403 or gRPC `PERMISSION_DENIED`.

To roll back a stricter mode, set the variable of that surface to `log`. For example, set
`AIGW_MODEL_SELECTION__FEATURE_ALLOWLIST_MODE_DWS=log`.

At each workflow start, the Duo Workflow Service also logs `Flow model feature` (logger `model_scope`) with the `flow`,
the `client_feature_setting` and `pinned` value of the request, and the `served_identifier` that passed the check. It
also has `client_flow`, which is true for a flow that the client sent as a config, the `flow_features` of the flow (see
[Features of each flow](#features-of-each-flow)), and the `flow_check`. The `flow_check` tells what a check of the
request against the flow's features would do. The line shows which feature the clients of each flow send, and changes
nothing. A request without model metadata is not logged.

The `flow_check` is about the default model of the request. The tag models come from the config of a feature, not from
the client, so a check against the flow's main feature would build them from that feature whenever the flow does not
list the client's feature. The `flow_check` values are:

- `unchanged`: the flow lists the client's feature, or the request is Amazon Q.
- `allowed`: the main feature of the flow allows the model that passed the check.
- `replaced`: the main feature of the flow does not allow that model. `fallback` mode would serve the main feature's
  model, and `enforce` mode would refuse the request.
- `feature_default`: the request names no model, or the check kept no model. The main feature's default model would be
  served.
- `no_entry`: the flow has no features.
- `error`: the features of the flow are not available, for example because the `flows` map is not valid. The service
  logs a `Flow features not available` warning, and the workflow runs as before.

### Features of each flow

The `flows` map in `unit_primitives.yml` lists the features of each flow that the Duo Workflow Service ships. The key is
the name of the flow without its version, for example `code_review` for `code_review/v1`. The first feature is the main
feature of the flow: the `ai_feature` of its foundational flow definition in GitLab Rails, or
`duo_agent_platform_agentic_chat` for a chat agent. The other features are the features that GitLab Rails also sends
for the flow, for example when chat runs the `developer` flow.

```yaml
flows:
  code_review: [review_merge_request_dap]
  developer: [duo_developer, duo_agent_platform_agentic_chat, duo_agent_platform]
```

A flow that the client sends as a config, as an inline `flowConfig` or as a fetched AI Catalog flow, can have any name.
So it gets `CLIENT_FLOW_FEATURES` (`duo_agent_platform`, then `duo_agent_platform_agentic_chat` for chat) from
`duo_workflow_service/model_scope.py`, and its name does not select an entry of the map. A flow with a flat-rate name
is the exception: it is billed by its name, so it gets the entry of that name, as in `scope_flat_rate_flow_models`.

For a flow that is not flat-rate, the map changes no model yet. The `Flow model feature` log shows what a check against it would do.

When you add a flow, add its name and features to the map. `TestFlowFeatures` in
`tests/duo_workflow_service/test_model_scope.py` fails for a shipped flow that the map does not list, and for an entry
that is not a shipped flow. A flat-rate flow (`BILL_ONCE_PER_WORKFLOW_FEATURES`) must list exactly one feature, because
it is billed by the name of the flow, and `scope_flat_rate_flow_models` serves the models of that feature.
`ModelSelectionConfig.validate()` checks that every feature in the map exists, and that every flat-rate flow lists
exactly one feature. So a catalog in `env` storage without these entries stops at startup.

### Find the requests that `enforce` mode would refuse

Before you move a surface to `enforce` mode, find the requests that it would refuse in the logs of the current mode.
Production logs are in the Google Cloud project `gitlab-runway-production`. The AI Gateway runs as the Cloud Run
service `ai-gateway`, and the Duo Workflow Service as `duo-workflow-svc`.

1. Filter on the allowlist events that `enforce` mode would refuse. For example, in the Logs Explorer:

   ```plaintext
   resource.labels.service_name="ai-gateway"
   jsonPayload.logger="feature_allowlist"
   jsonPayload.enforce_outcome="refused"
   ```

   Use `duo-workflow-svc` for the Duo Workflow Service.
1. Group the events by `reason`, `path` (HTTP) or `method` (gRPC), and `feature_setting`, to see which call sites the
   change affects.
1. Group them by `gitlab_realm`, `gitlab_instance_id` and `gitlab_version`, to see which clients would get an error.
   `is_gitlab_team_member` shows requests from team members.
1. Check `requested_name`, `requested_identifier` and `provider` to tell a stale client setting from a request that
   was made by hand.
1. For an HTTP request, find the user agent and the response status in the access log. Filter on the
   `correlation_id` of the event, with `jsonPayload.logger="api.access"`.

One request can log more than one event, so count requests by `correlation_id`. To see what `enforce` mode would do
to the other requests, filter on `jsonPayload.enforce_outcome="replaced"`: these requests keep working, but get
another model.

On the Duo Workflow Service, the check uses the client's `feature_setting` until the service derives the feature from
the flow. Until then, `enforce_outcome` shows what `enforce` mode would do with the client's feature only.

## Decision models

The [OpenAI Decisions API](https://developers.openai.com/api/docs/guides/decisions) answers typed questions about an input instead of generating text, with a probability for each possible answer.
Use it to classify, route, or gate a request.
It's in beta, and `gpt-6-luna` is the only model it accepts.

A decision runs on the model's normal entry, `gpt_6_luna`. Give the prompt `operation_type: decision`, and the
registry calls the model's Decisions endpoint instead of chat:

```yaml
name: Classify request
unit_primitive: duo_agent_platform
operation_type: decision
prompt_template:
  user: "{{request}}"
```

The `prompt_template` renders the input, so use a `user` message: other roles reach the Decisions API as JSON text.
Pass the questions with the call, and read the answers with `decision_response`:

```python
message = await prompt.ainvoke({"request": text, "questions": {"category": Choice(...)}})
decision_response(message).choices["category"].choice
```

A question can be a `Choice`, a `Predicate` (the probability that a condition is true), or a `Score` (a position on ordered levels).

`operation_type: decision` marks the call as a classification rather than a generation. It's billed as `gpt-6-luna`
like any other call, and the billing entry and token usage event both carry `operation_type: decision`, so
CustomersDot can leave it out of credit consumption.

A decision classifies so the caller can fall back, so it fails fast instead of retrying or waiting out a slow request.
The OpenAI client makes a single attempt (`max_retries: 0`) under a short request timeout, both set on the model
factory. Tune them with `AIGW_DECISION__MAX_RETRIES` and `AIGW_DECISION__REQUEST_TIMEOUT` (seconds, default 10).

## Developer models

The `dev` configuration allows you to test experimental models with internal team members before rolling them out to everyone.
This is useful when you want to validate a new model internally without exposing customers to potential issues.

The actual access control happens in the client (GitLab Rails), which checks whether the user is a GitLab team member.
GitLab team members see both the regular and developer models, while everyone else only sees the regular ones.

## Model boundary token expiry in Duo Workflow Service

A Duo Workflow Service stream that carries a model boundary runs on the boundary in the token it opened with, and the
run ends when that token expires. That is what makes a boundary change reach every stream within an hour.

Set `DUO_WORKFLOW_BOUNDARY_TOKEN_EXPIRY_ENABLED=false` to turn off only that cut-off. It is on by default and read once,
at the first stream that carries a boundary. While it is off, the one-hour promise doesn't hold for Duo Workflow Service
streams: a stream keeps the boundary it opened with until it ends.

## Restricted models

To allow a model only in specific features, add it to `ai_gateway/model_selection/model_restrictions.yml`
instead of changing its entry in `models.yml`:

```yaml
# ai_gateway/model_selection/model_restrictions.yml
restricted_models:
  - identifier: "claude_example_model" # a gitlab_identifier from models.yml or an env-injected release
    feature_settings: ["bl_security"]  # feature settings allowed to use it (for a flow, its flow config id)
```

A restricted model is refused everywhere else, including the proxy endpoints. Only features whose `feature_setting`
is one of its `feature_settings` can list it in `unit_primitives.yml`. `validate-model-selection-config` rejects an
unknown identifier, empty or duplicate `feature_settings`, and duplicate entries. It also requires a restricted model
to be the only model in `default_models` and in each tag it appears in, matching models the way the request-time check
does (so a variant of a restricted model, such as its Vertex AI entry, counts as restricted).

At request time, the model is usable only when the flow config ID the request is authorized for (from a signed flow
claim) is one of its `feature_settings`. A flow's feature setting is its flow config ID (for example,
`bl_security`). This is a naming convention: if the names differ, validation rejects the entry (fail-safe).

For GitLab.com, `DUO_WORKFLOW_AUTH__RESTRICTED_FLOW_INSTANCE_UIDS` holds its instance UUID (the `sub` of its
instance token) as the explicit opt-in for restricted models, and must be set before any model GitLab.com uses is
added to `model_restrictions.yml`. UUIDs are compared as UUIDs, ignoring case. While it is empty, GitLab.com cannot
use restricted models; outside self-hosted mode, the service also logs a warning at startup. A Dedicated instance in
`DUO_WORKFLOW_AUTH__TRUSTED_RESTRICTED_ISSUERS` gets restricted models through a signed proof instead, so this list
does not apply to it.

The service verifies that proof with keys it fetches from `<issuer>/-/cloud_connector/keys`. For a Dedicated instance
that refuses this fetch, its entry can carry its public key set inline in an optional `jwks` field, in the same shape
that endpoint returns:

```json
{
  "https://tenant-a.gitlab-dedicated.com": {
    "uid": "00000000-0000-4000-8000-000000000000",
    "flows": ["bl_security"],
    "jwks": {"keys": [{"kid": "<kid>", "kty": "RSA", "alg": "RS256", "use": "sig", "n": "<modulus>", "e": "AQAB"}]}
  }
}
```

Only public keys are accepted: an entry with a private member (such as `d`) or any other invalid key is rejected and
logged. A proof signed with an inline `kid` is verified without a fetch. For any other `kid`, the service falls back
to fetching the keys from the instance, at most once every 60 seconds. When an instance rotates its signing key, the
service picks up the new key by fetching it if the instance is reachable. If the instance blocks the fetch, add the
new public key to the config and redeploy the service; until then, proofs signed with the new key are rejected. List
the old and new keys together during a rotation, then remove the old key and redeploy once the rotation is done.
Inline keys do not expire, and they win over a fetched key with the same `kid`, so a retired key stays trusted until
you remove it from the config, even after the instance drops it from its keys endpoint. If a key is compromised,
remove it and redeploy right away. Service versions that predate `jwks` support reject the whole entry, so deploy a
version with `jwks` support before you add `jwks` to any tenant config.

## Model deprecations

There are two kinds of model deprecation, depending on whether the model is going away everywhere or only for a
specific feature:

- **Global deprecation**: the model is being phased out entirely, across every feature that offers it.
- **Feature-scoped deprecation**: the model is being phased out for one feature only (for example, because it
  performs poorly for that feature's prompts), while remaining fully supported everywhere else.

Both are surfaced identically to GitLab Rails through the `GET /v1/models/definitions` endpoint, and both are
optional — omitting them means the model (or model/feature pair) is active and not deprecated.

### Global model deprecation

To mark a model as deprecated everywhere, add a `deprecation` block to its entry in `models.yml` with two required
fields: `deprecation.deprecation_date` (the date the model is considered deprecated, in YYYY-MM-DD format) and
`deprecation.removal_version` (the GitLab version in which the model will be removed).

```yaml
# ai_gateway/model_selection/models.yml
models:
  - name: "Gemini 2.5 Flash"
    gitlab_identifier: "gemini_2_5_flash_vertex"
    # ...
    deprecation:
      deprecation_date: "2026-03-01"
      removal_version: "19.5"
```

### Feature-scoped model deprecation

To deprecate a model for a single feature without deprecating it globally, add a `deprecated_models` list to that
feature's entry in `unit_primitives.yml` instead of touching `models.yml`. Each entry needs `identifier` (the
`gitlab_identifier` of the model being deprecated), `deprecation_date`, and `removal_version`.

```yaml
# ai_gateway/model_selection/unit_primitives.yml
configurable_unit_primitives:
  - feature_setting: "review_merge_request_dap"
    unit_primitives: []
    default_models:
      - "claude_sonnet_4_6_vertex"
    selectable_models:
      - "claude_sonnet_4_5_20250929"
      - "claude_sonnet_4_6"
      - "claude_sonnet_4_6_vertex"
      - "claude_sonnet_5"
      - "claude_sonnet_5_vertex"
      - "gpt_5_2"
      - "gpt_5_3_codex"
    deprecated_models:
      - identifier: "claude_sonnet_4_5_20250929"
        deprecation_date: "2026-08-05"
        removal_version: "19.6"
```

Here, `claude_sonnet_4_5_20250929` is deprecated for `review_merge_request_dap` only. It stays in that feature's
`selectable_models` (still selectable and functional through the deprecation window) and remains fully available
for every other feature that offers it (for example `duo_chat` or `code_generations`) with no deprecation at all — its
entry in `models.yml` is untouched.

Validation (`ModelSelectionConfig.validate`) enforces that every `deprecated_models.identifier` for a feature is also
present in that same feature's `selectable_models` — a feature-scoped deprecation can only apply to a model the
feature currently offers.

### How deprecations are surfaced downstream

When either kind of deprecation is set, the information is automatically exposed through the `GET
/v1/models/definitions` API endpoint, allowing downstream consumers (such as GitLab Rails) to detect and handle
deprecated models accordingly.

In GitLab Rails, a deprecation banner appears at the page level on the GitLab Duo settings page, both for SaaS
(group settings, visible to top-level group owners) and self-managed (admin settings). It only renders when the user
has actively selected a model that is deprecated — either globally, or for the specific feature it's pinned to. For
a feature-scoped deprecation, the banner names the affected feature so the user knows what to go fix.
