# API

An interactive API documentation site is available at <http://127.0.0.1:5001/docs>.
For more information, please see the official FastAPI [doc](https://fastapi.tiangolo.com/tutorial/first-steps/?h=interactive+api+docs#interactive-api-docs).
For information on how to send direct `curl` requests to the AIGW for Code Suggestions (completions and generations) in both production and staging environments see [these internal docs](https://internal.gitlab.com/handbook/product/ai-strategy/code-suggestions/testing_code_suggestions_aigw_api/)

## Authentication

The Code Suggestions API supports authentication via Code Suggestions access tokens.

You can use an Code Suggestions access token to authenticate with the API by passing it in the
`Authorization` header and specifying the `X-Gitlab-Authentication-Type` header.

```shell
curl --header "Authorization: Bearer <access_token>" --header "X-Gitlab-Authentication-Type: oidc" \
  "http://localhost:5052/v4/code/suggestions"
```

## Working with self-hosted models

Some parameters that are optional in the [auto-generated interactive API documentation site](#api) are required for self-hosted models.

For more information, see:

- [How to configure self-hosted models](https://docs.gitlab.com/ee/administration/self_hosted_models/configure_duo_features.html#configure-the-self-hosted-model)
- [Approved LLMs for self-hosted models](https://docs.gitlab.com/ee/administration/self_hosted_models/supported_models_and_hardware_requirements.html#approved-llms)

## Code Suggestions

### Code Suggestions Endpoints Summary

#### Code Generation

| Version | Endpoint            | Status                                      | Notes                                     |
|---------|---------------------|---------------------------------------------|-------------------------------------------|
| v4      | `/code/suggestions` | Current                                     | Used by GitLab for all generations since GitLab 19.1 |
| v3      | `/code/completions` | Deprecated, removal planned for GitLab 21.0 | GitLab 17.5 to 19.0                                  |
| v2      | `/code/generations` | Deprecated, removal planned for GitLab 21.0 | GitLab versions before 17.5                          |

#### Code Completion

| Version | Endpoint                  | Status                                      | Notes                                                                                                                             |
|---------|---------------------------|---------------------------------------------|-----------------------------------------------------------------------------------------------------------------------------------|
| v4      | `/code/suggestions`       | Current                                     | Used by GitLab when `code_completion_v4_endpoint` is enabled (on for GitLab.com), and by the language server direct connection from [GitLab Language Server MR 4169](https://gitlab.com/gitlab-org/editor-extensions/gitlab-lsp/-/merge_requests/4169) |
| v1      | `/code/user_access_token` | Current                                     | Called from Rails API Endpoint `code_suggestions/direct_access` to provide a token for the user to directly access the AI Gateway |
| v2      | `/completions`            | Deprecated, removal planned for GitLab 21.0 | Language server direct connection before [GitLab Language Server MR 4169](https://gitlab.com/gitlab-org/editor-extensions/gitlab-lsp/-/merge_requests/4169) |
| v2      | `/code/completions`       | Deprecated, removal planned for GitLab 21.0 | GitLab instances with `code_completion_v4_endpoint` disabled (the default on self-managed)                                          |

The v2 and v3 endpoints are deprecated. Removal is planned for GitLab 21.0. See the [tracking issue](https://gitlab.com/gitlab-org/gitlab/-/issues/605661).

To see the active endpoints on Kibana (internal link), check out [the logs here](https://log.gprd.gitlab.net/app/r/s/Jh53x).
The logs are available in the data view `pubsub-mlops-inf-gprd-*`.

### V4

We have updated the endpoint name from `completions` to `suggestions` to avoid confusion with `code completions`. The v4 endpoint is functionally equivalent to the [v3](#v3) endpoint except for one difference: for streaming responses, v4 returns chunks in SSE format instead of plain text.

```plaintext
POST /v4/code/suggestions
```

#### Migrating from v2 and v3

v3 callers keep the same `prompt_components` body. Only the URL and the streaming format change, and `code_context` content may be up to 500,000 characters instead of 100,000.

The v4 endpoint takes a `prompt_components` list (1 to 100 items). The first item must be the `code_editor_completion` or `code_editor_generation` component, and any `code_context` components follow it. Move your v2 request fields as follows:

- The keys of `current_file` (`file_name`, `content_above_cursor`, `content_below_cursor`, `language_identifier`) become top-level keys of the `payload` of the `code_editor_completion` or `code_editor_generation` component.
- In v2 the endpoint chose the task: `/v2/completions` and `/v2/code/completions` for completion, `/v2/code/generations` for generation. In v4 the component type does: `code_editor_completion` or `code_editor_generation`.
- `context` items become extra `code_context` components with `type`, `name`, and `content`.
- For self-hosted models, `model_provider`, `model_name`, `model_endpoint`, `model_api_key`, `model_identifier`, and `model_iam_role` move into the top-level `model_metadata` as `provider`, `name`, `endpoint`, `api_key`, `identifier`, and `iam_role`.
- `prompt_version` has no meaning for completions. Generations may still pass `prompt_id` and `prompt_version` in the component payload.
- Completion responses return `tokens_consumption_metadata` inside `model` and `metadata.model`, as v2 did inside `model`.

#### Streaming responses in SSE format

Format details:

- A streaming response consists of one or more SSE messages.
- An individual, **complete SSE message** consists of the keys `event` and `data` (outputted in this order), and is delimited by double newlines.
- The streaming response always begins with event `stream_start` and ends with `stream_end`.
- The value of `data` is either `null` or a JSON string.
- Metadata is only provided in the starting message.
- The response headers include `X-Streaming-Format=sse`.

| Stream Event    | Description                                                                                     |
| --------------- | ----------------------------------------------------------------------------------------------- |
| `stream_start`  | Start of the streaming response. This is currently the only message that contains metadata.     |
| `stream_end`    | End of the streaming response.                                                                  |
| `content_chunk` | Code suggestions text chunk.                                                                    |

Example response:

<!-- codespell:ignore-begin -->
```shell
event: stream_start
data: {"metadata": {"model": {"engine": "agent", "name": "Code Generations Agent"}, "timestamp": 1732121183, "enabled_feature_flags": ["flag_a", "flag_b"], "region": "us-central1"}}

event: content_chunk
data: {"choices": [{"delta": {"content": "\ndef hello_"}, "index": 0}]}

event: content_chunk
data: {"choices": [{"delta": {"content": "world\n  puts \"Hello, Worl"}, "index": 0}]}

event: content_chunk
data: {"choices": [{"delta": {"content": "d!\"\nend\n"}, "index": 0}]}

event: content_chunk
data: {"choices": [{"delta": {"content": ""}, "index": 0}]}

event: stream_end
data: null

```
<!-- codespell:ignore-end -->

### V3

Deprecated. Use [`/v4/code/suggestions`](#v4). Removal is planned for GitLab 21.0 ([tracking issue](https://gitlab.com/gitlab-org/gitlab/-/issues/605661)).

The v3 endpoint is aligned to the [architectural blueprint](https://docs.gitlab.com/ee/architecture/blueprints/ai_gateway/index.html#example-feature-code-suggestions).

```plaintext
POST /v3/code/completions
```

#### Completion

| Attribute                                        | Type    | Required | Description                                                                                        | Example                  |
| ------------------------------------------------ | ------- | -------- | -------------------------------------------------------------------------------------------------- | ------------------------ |
| `prompt_components.type`                         | string  | yes      | Identifies the prompt_payload type (for completions use `code_editor_completion`)                  | `code_editor_completion` |
| `prompt_components.payload.choices_count`        | int     | no       | The number of code completion choices to return (max_len: **4**). Only applies for `vertex-ai`. Does not support streaming. | `2` |
| `prompt_components.payload.prompt`               | string or  [hash, array]    | no    | The content of a pre-built prompt. [hash, array] type has role with the options: system, user and assistant. | `Human: Complete the function...` or `[{"role": "system", "content": "You are a helpful AI assistant."}]`  |
| `prompt_components.payload.file_name`            | string  | yes      | The name of the current file (max_len: **255**)                                                    | `README.md`              |
| `prompt_components.payload.content_above_cursor` | string  | yes      | The content above cursor (max_len: **100,000**)                                                    | `import numpy as np`     |
| `prompt_components.payload.content_below_cursor` | string  | yes      | The content below cursor (max_len: **100,000**)                                                    | `def __main__:\n`        |
| `prompt_components.payload.language_identifier`  | string  | no       | [Language identifier](https://code.visualstudio.com/docs/languages/identifiers) (max_len: **255**) | `python`                 |
| `prompt_components.payload.model_provider`       | string  | no       | The model engine that should be used for the completion                                            | `vertex-ai`              |
| `prompt_components.payload.model_name`           | string  | no       | The name of the model                                            | `codestral-2508`              |
| `prompt_components.payload.stream`               | boolean | no       | Enables streaming response, if applicable (default: false)                                         | `true`                   |
| `prompt_components.metadata.source`              | string  | no       | Source of the completionrequest (max_len: **255**)                                                 | `GitLab EE`              |
| `prompt_components.metadata.version`             | string  | no       | Version of the source (max_len: **255**)                                                           | `16.3`                   |

```shell
curl --request POST \
  --url "http://localhost:5052/v3/code/completions" \
  --header 'Authorization: Bearer <access_token>' \
  --header 'X-Gitlab-Authentication-Type: oidc' \
  --header 'Content-Type: application/json' \
  --data-raw '{
      "prompt_components": [
        {
          "type": "code_editor_completion",
          "payload": {
            "file_name": "test",
            "content_above_cursor": "func hello_world(){\n\t",
            "content_below_cursor": "\n}",
            "model_provider": "vertex-ai",
            "language_identifier": "go",
            "choices_count": 3
          },
          "metadata": {
            "source": "Gitlab EE",
            "version": "16.3"
          }
        }
      ]
    }'
```

**For self-hosted model**

```shell
curl --request POST \
  --url "http://localhost:5052/v3/code/completions" \
  --header 'Authorization: Bearer <access_token>' \
  --header 'X-Gitlab-Authentication-Type: oidc' \
  --header 'Content-Type: application/json' \
  --data-raw '{
      "prompt_components": [
        {
          "type": "code_editor_completion",
          "payload": {
            "file_name": "test",
            "content_above_cursor": "func hello_world(){\n\t",
            "content_below_cursor": "\n}",
            "model_provider": "vertex-ai",
            "language_identifier": "go",
            "choices_count": 3,
            "model_provider": "model_provider", // Required
            "model_name": "model_name", // Required

          },
          "metadata": {
            "source": "Gitlab EE",
            "version": "16.3"
          }
        }
      ]
    }'
```

Example response:

```json
{
  "choices": [
    {
      "text": "fmt.Println(\"Hello World\")\n",
      "index": 0,
      "finish_reason": "length"
    }
  ],
  "metadata": {
    "model": {
      "engine": "vertex-ai",
      "name": "codestral-2508",
      "lang": "go",
      "tokens_consumption_metadata": {
        "input_tokens": 1289,
        "output_tokens": 9,
        "max_output_tokens_used": false,
        "context_tokens_sent": 0,
        "context_tokens_used": 0
      }
    },
    "timestamp": 1702389046
  }
}
```

#### Generation

| Attribute                                        | Type    | Required | Description                                                                                        | Example                              |
| ------------------------------------------------ |---------| -------- | -------------------------------------------------------------------------------------------------- | ------------------------------------ |
| `prompt_components.type`                         | string  | yes      | Identifies the prompt_payload type (for generation use `code_editor_generation`)                   | `code_editor_generation`             |
| `prompt_components.payload.file_name`            | string  | yes      | The name of the current file (max_len: **255**)                                                    | `README.md`                          |
| `prompt_components.payload.content_above_cursor` | string  | yes      | The content above cursor (max_len: **100,000**)                                                    | `import numpy as np`                 |
| `prompt_components.payload.content_below_cursor` | string  | yes      | The content below cursor (max_len: **100,000**)                                                    | `def __main__:\n`                    |
| `prompt_components.payload.language_identifier`  | string  | no       | [Language identifier](https://code.visualstudio.com/docs/languages/identifiers) (max_len: **255**) | `python`                             |
| `prompt_components.payload.model_provider`       | string  | no       | The model engine that should be used for the completion                                            | `anthropic`                          |
| `prompt_components.payload.model_name`           | string  | no       | The name of the model   | `claude-3-5-sonnet-20241022`              |
| `prompt_components.payload.stream`               | boolean | no       | Enables streaming response, if applicable (default: false)                                         | `true`                               |
| `prompt_components.payload.prompt`               | string  | no       | An optional pre-built prompt to be passed directly to the model (max_len: **400,000**)             | `Human: You are a code assistant...` |
| `prompt_components.payload.prompt_id`            | string  | no       | The ID of the prompt             | `123456` |
| `prompt_components.payload.prompt_version`       | string  | no       | The version of the prompt             | `1` |
| `prompt_components.payload.prompt_enhancer`      | JSON    | no       | Parameters to enhance the prompt, eg, examples, contexts, libraries, instructions                                                |`{"examples_array": [], "trimmed_content_above_cursor": "", "trimmed_content_below_cursor": "", "related_files": [],  "related_snippets": [], "libraries": []}`                          |
| `prompt_components.metadata.source`              | string  | no       | Source of the completionrequest (max_len: **255**)                                                 | `GitLab EE`                          |
| `prompt_components.metadata.version`             | string  | no       | Version of the source (max_len: **255**)                                                           | `16.3`                               |

```shell
curl --request POST \
  --url "http://localhost:5052/v3/code/completions" \
  --header 'Authorization: Bearer <access_token>' \
  --header 'X-Gitlab-Authentication-Type: oidc' \
  --header 'Content-Type: application/json' \
  --data-raw '{
      "prompt_components": [
        {
          "type": "code_editor_generation",
          "payload": {
            "file_name": "test",
            "content_above_cursor": "func hello_world(){\n\t",
            "content_below_cursor": "\n}",
            "model_provider": "anthropic",
            "language_identifier": "go",
            "prompt": "Human: Write a golang function that prints hello world.",
            "prompt_enhancer": {
              "examples_array":[
                  {
                    "example":"// calculate the square root of a number",
                    "response":"<new_code>var primes []int\n  for _, num := range list {\n    isPrime := true\n    for i := 2; i <= num/2; i++ {\n      if num%i == 0 {\n        isPrime = false\n        break\n      }\n    }\n    if isPrime { primes = append(primes, num) }\n  }",
                    "trigger_type":"comment"
                  }
              ],
              "trimmed_content_above_cursor":"package client\n\n// write a function to find min abs value from an array\n",
              "trimmed_content_below_cursor":"",
              "related_files":[
                  "<file_content file_name=\"client/tgao.go\">\n// write </file_content>",
              ],
              "related_snippets":[
                  "<snippet_content name=\"code snippet1\">\n//def test</snippet_content>",
              ],
              "libraries":[
                  "bytes",
                  "context"
              ],
              "user_instruction":"// write a function to find min abs value from an array"
            }
          },
          "metadata": {
            "source": "Gitlab EE",
            "version": "16.3"
          }
        }
      ]
    }'
```

**For self-hosted model**

```shell
curl --request POST \
  --url "http://localhost:5052/v3/code/completions" \
  --header 'Authorization: Bearer <access_token>' \
  --header 'X-Gitlab-Authentication-Type: oidc' \
  --header 'Content-Type: application/json' \
  --data-raw '{
      "prompt_components": [
        {
          "type": "code_editor_generation",
          "payload": {
            "file_name": "test",
            "content_above_cursor": "func hello_world(){\n\t",
            "content_below_cursor": "\n}",
            "model_provider": "model_provider", // Required
            "model_name": "model_name", // Required
            "language_identifier": "go",
            "prompt": "Human: Write a golang function that prints hello world.",
          "metadata": {
            "source": "Gitlab EE",
            "version": "16.3"
          }
        }
      ]
    }'
```

Example response:

```json
{
  "choices": [
    {
      "text": "\n\nHere is a golang function that prints \"Hello World\":\n\n [...] printing \"Hello World\" to the console.",
      "index": 0,
      "finish_reason": "length"
    }
  ],
  "metadata": {
    "model": {
      "engine": "anthropic",
      "name": "claude-3-5-sonnet-20241022",
      "lang": "go"
    },
    "timestamp": 1702389469
  }
}
```

Example streaming response:

````shell


Here is a golang function that prints "Hello World":

```go
package main

import "fmt"

func main() {
  fmt.Println("Hello World")
}

[...]

This will compile and execute the program, printing "Hello World" to the console.
````

#### Responses

- `200: OK` if the service returns some completions.
- `401: Unauthorized` if the service fails to authenticate using the access token.
- `422: Unprocessable Entity` if the required attributes are missing or the number of `prompt_component` objects is not adequate.

### V2

Deprecated. Use [`/v4/code/suggestions`](#v4). Removal is planned for GitLab 21.0 ([tracking issue](https://gitlab.com/gitlab-org/gitlab/-/issues/605661)).

#### Completions

Given a prompt, the service will return one suggestion. This endpoint supports
two versions of payloads.

- If `vertex-ai` model provider is selected, we use `codestral-2508`.
- If `anthropic` model provider is selected, we use `claude-3-5-sonnet-20241022`.

```plaintext
POST /v2/completions
POST /v2/code/completions
```

##### V1 Prompt

This performs some pre-processing of the content before forwarding it to the
third-party model provider.

| Attribute                           | Type   | Required | Description                                                                                                      | Example                   |
| ----------------------------------- | ------ | -------- | ---------------------------------------------------------------------------------------------------------------- | ------------------------- |
| `prompt_version`                    | int    | yes      | The version of the prompt (option: 1).                                                                                       | `1`                       |
| `project_path`                      | string | no       | The name of the project (max_len: **255**).                                                                      | `gitlab-orb/gitlab-shell` |
| `project_id`                        | int    | no       | The ID of the project.                                                                                           | `33191677`                |
| `stream`                      | boolean | no       | Enables streaming response, if applicable (default: false)      | `true` |
| `model_provider`                    | string | no       | The name of the model provider. Valid values are: `anthropic` and `vertex-ai`.                                   | `vertex-ai`               |
| `model_name`                      | string | no       | The name of the model (max_length: **50**). | `claude-3-5-sonnet-20241022` |
| `model_endpoint`                     | string | no       | The endpoint for the model. | `https://api.example.com/v3` |
| `model_api_key`                     | string | no       | The API key for the model. | `x3iJ-this-Is-key34EXam!pl3` |
| `model_identifier`                     | string | no       | The identifier for the model. | `36381667` |
| `model_iam_role`                     | string | no       | The ARN of an AWS IAM role to assume for Amazon Bedrock. Used only for the `litellm` and `codestral` providers when custom models are enabled. See [Amazon Bedrock assume role](bedrock_assume_role.md). | `arn:aws:iam::123456789012:role/my-bedrock-role` |
| `current_file`                      | hash   | yes      | The data of the current file.                                                                                    |                           |
| `current_file.file_name`            | string | yes      | The name of the current file (max_len: **255**).                                                                 | `README.md`               |
| `current_file.language_identifier`  | string | no       | The language identifier defined from editor (max_len: **255**). This overrides language detected from file name. | `python`                  |
| `current_file.content_above_cursor` | string | yes      | The content above cursor (max_len: **100,000**).                                                                 | `import numpy as np`      |
| `current_file.content_below_cursor` | string | yes      | The content below cursor (max_len: **100,000**).                                                                 | `def __main__:\n`         |
| `choices_count`                     | int    | no       | The number of code completion choices to return (max_len: **4**). Only applies for `vertex-ai`. Does not support streaming.        | `2`                                   |
| `telemetry`                         | array  | no       | The list of telemetry data from previous request (max_len: **10**).                                              |                           |
| `telemetry.model_engine`            | string | no       | The model engine used for completions (max_len: **50**).                                                         | `vertex-ai`               |
| `telemetry.model_name`              | string | no       | The model name used for completions (max_len: **50**).                                                           | `codestral-2508`              |
| `telemetry.lang`                    | string | no       | The language used for completions (max_len: **50**).                                                             | `python`                  |
| `telemetry.requests`                | int    | yes      | The number of previously requested completions.                                                                  | `1`                       |
| `telemetry.accepts`                 | int    | yes      | The number of previously accepted completions.                                                                   | `1`                       |
| `telemetry.errors`                  | int    | yes      | The number of previously failed completions.                                                                     | `0`                       |

```shell
curl --request POST \
  --url "http://localhost:5052/v2/code/completions" \
  --header 'Authorization: Bearer <access_token>' \
  --header 'X-Gitlab-Authentication-Type: oidc' \
  --header 'Content-Type: application/json' \
  --data-raw '{
    "prompt_version": 1,
    "project_path": "gitlab-org/gitlab-shell",
    "project_id": 33191677,
    "current_file": {
      "file_name": "test.py",
      "content_above_cursor": "def is_even(n: int) ->",
      "content_below_cursor": ""
    },
    "choices_count": 2,
    "telemetry": [
      {
        "model_engine": "vertex-ai",
        "model_name": "codestral-2508",
        "lang": "python",
        "requests": 1,
        "accepts": 1,
        "errors": 0
      }
    ]
  }'
```

Example response:

```json
{
  "id": "id",
  "model": {
    "engine": "vertex-ai",
    "name": "codestral-2508",
    "lang": "python"
  },
  "experiments": [],
  "object": "text_completion",
  "created": 1682031100,
  "choices": [
    {
      "text": " bool:\n    return n % 2 == 0\n\n\ndef is_odd",
      "index": 0,
      "finish_reason": "length"
    },
    {
      "text": " bool:\n    return n % 2 == 0\n\n\ndef is_number_odd",
      "index": 0,
      "finish_reason": "length"
    }
  ]
}
```

##### V2 Prompt

This accepts a pre-built `prompt` and forwards it directly to third-party provider. Prebuilt `prompt`s only supports the `anthropic` model provider.

| Attribute                           | Type   | Required | Description                                                                    | Example                              |
| ----------------------------------- | ------ | -------- | ------------------------------------------------------------------------------ | ------------------------------------ |
| `prompt_version`                    | int    | yes      | The version of the prompt (options: 1 or 2).                                                    | `2`                                  |
| `project_path`                      | string | no       | The name of the project (max_len: **255**)                                     | `gitlab-orb/gitlab-shell`            |
| `project_id`                        | int    | no       | The ID of the project                                                          | `33191677`                           |
| `stream`                      | boolean | no       | Enables streaming response, if applicable (default: false) | `true` |
| `model_provider`                    | string | no       | The name of the model provider. Valid values are: `anthropic` and `vertex-ai`. | `anthropic`                          |
| `model_name`                      | string | no       | The name of the model (max_length: **50**). | `claude-3-5-sonnet-20241022` |
| `model_endpoint`                     | string | no       | The endpoint for the model. | `https://api.example.com/v3` |
| `model_api_key`                     | string | no       | The API key for the model. | `x3iJ-this-Is-key34EXam!pl3` |
| `model_identifier`                     | string | no       | The identifier for the model. | `36381667` |
| `model_iam_role`                     | string | no       | The ARN of an AWS IAM role to assume for Amazon Bedrock. Used only for the `litellm` and `codestral` providers when custom models are enabled. See [Amazon Bedrock assume role](bedrock_assume_role.md). | `arn:aws:iam::123456789012:role/my-bedrock-role` |
| `current_file`                      | hash   | yes      | The data of the current file                                                   |                                      |
| `current_file.file_name`            | string | yes      | The name of the current file (max_len: **255**)                                | `README.md`                          |
| `current_file.content_above_cursor` | string | yes      | The content above cursor (max_len: **100,000**)                                | `import numpy as np`                 |
| `current_file.content_below_cursor` | string | yes      | The content below cursor (max_len: **100,000**)                                | `def __main__:\n`                    |
| `prompt`                            | string | no      | The content of a pre-built prompt                                               | `Human: You are a code assistant...` |
| `choices_count`                     | int    | no       | The number of code completion choices to return (max_len: **4**). Only applies for `vertex-ai`. Does not support streaming. **Note:** The response may return a number of choices less than the `choices_count` as we drop suggestions with low scores.      | `2`                                   |
| `telemetry`                         | array  | no       | The list of telemetry data from previous request (max_len: **10**)             |                                      |
| `telemetry.model_engine`            | string | no       | The model engine used for completions (max_len: **50**)                        | `vertex-ai`                          |
| `telemetry.model_name`              | string | no       | The model name used for completions (max_len: **50**)                          | `codestral-2508`                         |
| `telemetry.lang`                    | string | no       | The language used for completions (max_len: **50**)                            | `python`                             |
| `telemetry.requests`                | int    | yes      | The number of previously requested completions                                 | `1`                                  |
| `telemetry.accepts`                 | int    | yes      | The number of previously accepted completions                                  | `1`                                  |
| `telemetry.errors`                  | int    | yes      | The number of previously failed completions                                    | `0`                                  |

```shell
curl --request POST \
  --url "http://localhost:5052/v2/code/completions" \
  --header 'Authorization: Bearer <access_token>' \
  --header 'X-Gitlab-Authentication-Type: oidc' \
  --header 'Content-Type: application/json' \
  --data-raw '{
    "prompt_version": 2,
    "choices_count": 0,
    "project_path": "gitlab-org/gitlab-shell",
    "project_id": 33191677,
    "model_provider": "anthropic",
    "model_name": "claude-3-5-sonnet-20241022",
    "current_file": {
      "file_name": "test.py",
      "content_above_cursor": "def is_even(n: int) ->",
      "content_below_cursor": ""
    }
    "telemetry": [
      {
        "model_engine": "anthropic",
        "model_name": "claude-3-5-sonnet-20241022",
        "lang": "python",
        "experiments": [],
        "requests": 1,
        "accepts": 1,
        "errors": 0
      }
    ]
  }'
```

**For self-hosted model**

```shell
curl --request POST \
  --url "http://localhost:5052/v2/code/completions" \
  --header 'Authorization: Bearer <access_token>' \
  --header 'X-Gitlab-Authentication-Type: oidc' \
  --header 'Content-Type: application/json' \
  --data-raw '{
    "prompt_version": 2,
    "choices_count": 0,
    "project_path": "gitlab-org/gitlab-shell",
    "project_id": 33191677,
    "model_provider": "model_provider", // Required
    "model_name": "model_name", // Required
    "current_file": {
      "file_name": "test.py",
      "content_above_cursor": "def is_even(n: int) ->",
      "content_below_cursor": ""
    }
  }'
```

Example response:

```json
{
  "id": "id",
  "model": {
    "engine": "anthropic",
    "name": "claude-3-5-sonnet-20241022",
    "lang": "python"
  },
  "experiments": [],
  "object": "text_completion",
  "created": 1682031100,
  "choices": [
    {
      "text": " bool:\n    return n % 2 == 0\n\n\ndef is_odd",
      "index": 0,
      "finish_reason": "length"
    }
  ]
}
```

##### V3 Prompt

This accepts a pre-built `prompt` and forwards it directly to a third-party provider. Prebuilt `prompt`s only supports the `anthropic` model provider.

| Attribute                           | Type   | Required | Description                                                                    | Example                              |
| ----------------------------------- | ------ | -------- | ------------------------------------------------------------------------------ | ------------------------------------ |
| `prompt_version`                    | int    | yes      | The version of the prompt (options: 1, 2 or 3).                                                    | `3`                                  |
| `project_path`                      | string | no       | The name of the project (max_len: **255**)                                     | `gitlab-orb/gitlab-shell`            |
| `project_id`                        | int    | no       | The ID of the project                                                          | `33191677`                           |
| `stream`                      | boolean | no       | Enables streaming response, if applicable (default: false) | `true` |
| `model_provider`                    | string | no       | The name of the model provider. Valid values are: `anthropic` and `vertex-ai`. | `anthropic`                          |
| `model_name`                      | string | no       | The name of the model (max_length: **50**). | `claude-3-5-sonnet-20241022` |
| `model_endpoint`                     | string | no       | The endpoint for the model. | `https://api.example.com/v3` |
| `model_api_key`                     | string | no       | The API key for the model. | `x3iJ-this-Is-key34EXam!pl3` |
| `model_identifier`                     | string | no       | The identifier for the model. | `36381667` |
| `model_iam_role`                     | string | no       | The ARN of an AWS IAM role to assume for Amazon Bedrock. Used only for the `litellm` and `codestral` providers when custom models are enabled. See [Amazon Bedrock assume role](bedrock_assume_role.md). | `arn:aws:iam::123456789012:role/my-bedrock-role` |
| `current_file`                      | hash   | yes      | The data of the current file                                                   |                                      |
| `current_file.file_name`            | string | yes      | The name of the current file (max_len: **255**)                                | `README.md`                          |
| `current_file.content_above_cursor` | string | yes      | The content above cursor (max_len: **100,000**)                                | `import numpy as np`                 |
| `current_file.content_below_cursor` | string | yes      | The content below cursor (max_len: **100,000**)                                | `def __main__:\n`                    |
| `prompt`                            | [hash, array] | no      | The content of a pre-built prompt built with a role (options: system, user and assistant) and string content                                             |  |
| `choices_count`                     | int    | no       | The number of code completion choices to return (max_len: **4**). Only applies for `vertex-ai`. Does not support streaming. **Note:** The response may return a number of choices less than the `choices_count` as we drop suggestions with low scores.      | `2`                                   |
| `telemetry`                         | array  | no       | The list of telemetry data from previous request (max_len: **10**)             |                                      |
| `telemetry.model_engine`            | string | no       | The model engine used for completions (max_len: **50**)                        | `vertex-ai`                          |
| `telemetry.model_name`              | string | no       | The model name used for completions (max_len: **50**)                          | `codestral-2508`                         |
| `telemetry.lang`                    | string | no       | The language used for completions (max_len: **50**)                            | `python`                             |
| `telemetry.requests`                | int    | yes      | The number of previously requested completions                                 | `1`                                  |
| `telemetry.accepts`                 | int    | yes      | The number of previously accepted completions                                  | `1`                                  |
| `telemetry.errors`                  | int    | yes      | The number of previously failed completions                                    | `0`                                  |

```shell
curl --request POST \
  --url "http://localhost:5052/v2/code/completions" \
  --header 'Authorization: Bearer <access_token>' \
  --header 'X-Gitlab-Authentication-Type: oidc' \
  --header 'Content-Type: application/json' \
  --data-raw '{
    "prompt_version": 3,
    "choices_count": 0,
    "project_path": "gitlab-org/gitlab-shell",
    "project_id": 33191677,
    "current_file": {
      "file_name": "test.py",
      "content_above_cursor": "def is_even(n: int) ->",
      "content_below_cursor": ""
    }
  }'
```

**For self-hosted model**

```shell
curl --request POST \
  --url "http://localhost:5052/v2/code/completions" \
  --header 'Authorization: Bearer <access_token>' \
  --header 'X-Gitlab-Authentication-Type: oidc' \
  --header 'Content-Type: application/json' \
  --data-raw '{
    "prompt_version": 3,
    "choices_count": 0,
    "project_path": "gitlab-org/gitlab-shell",
    "project_id": 33191677,
    "model_provider": "model_provider", // Required
    "model_name": "model_name", // Required
    "current_file": {
      "file_name": "test.py",
      "content_above_cursor": "def is_even(n: int) ->",
      "content_below_cursor": ""
    }
  }'
```

Example response:

```json
{
  "id": "id",
  "model": {
    "engine": "anthropic",
    "name": "claude-3-5-sonnet-20241022",
    "lang": "python"
  },
  "experiments": [],
  "object": "text_completion",
  "created": 1682031100,
  "choices": [
    {
      "text": " bool:\n    return n % 2 == 0\n\n\ndef is_odd",
      "index": 0,
      "finish_reason": "length"
    }
  ]
}
```

##### Responses

- `200: OK` if the service returns some completions.
- `422: Unprocessable Entity` if the required attributes are missing.
- `401: Unauthorized` if the service fails to authenticate using the access token.

#### Generations

Given a prompt, the service will return one suggestion. This endpoint supports
two versions of payloads.

- If `anthropic` model provider is selected, we uses `claude-2.0`.
- Requests without `prompt_id` whose `model_provider` is neither `anthropic` nor `litellm`
  (including `vertex-ai` or an omitted provider) return `422 Unprocessable Content`.

```plaintext
POST /v2/code/generations
```

##### V1 Prompt

This performs some pre-processing of the content before forwarding it to the
third-party model provider.

| Attribute                           | Type   | Required | Description                                                                                                                                                                            | Example                   |
| ----------------------------------- | ------ | -------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------- |
| `prompt_version`                    | int    | yes      | The version of the prompt (option: 1).                                                                                                                                                             | `1`                       |
| `project_path`                      | string | no       | The name of the project (max_len: **255**).                                                                                                                                            | `gitlab-orb/gitlab-shell` |
| `project_id`                        | int    | no       | The ID of the project.                                                                                                                                                                 | `33191677`                |
| `model_provider`                    | string | no       | The name of the model provider. Valid values are: `anthropic` and `litellm`.                                                                                                           | `anthropic`               |
| `model_name`                        | string | no       | The name of the model name. Valid values are: `claude-3-5-sonnet-20241022`, `claude-3-5-sonnet-20240620` if model_provider is `anthropic`. | `claude-3-5-sonnet-20241022` |
| `current_file`                      | hash   | yes      | The data of the current file.                                                                                                                                                          |                           |
| `current_file.file_name`            | string | yes      | The name of the current file (max_len: **255**).                                                                                                                                       | `README.md`               |
| `current_file.content_above_cursor` | string | yes      | The content above cursor (max_len: **100,000**).                                                                                                                                       | `import numpy as np`      |
| `current_file.content_below_cursor` | string | yes      | The content below cursor (max_len: **100,000**).                                                                                                                                       | `def __main__:\n`         |
| `telemetry`                         | array  | no       | The list of telemetry data from previous request (max_len: **10**).                                                                                                                    |                           |
| `telemetry.model_engine`            | string | no       | The model engine used for completions (max_len: **50**).                                                                                                                               | `vertex-ai`               |
| `telemetry.model_name`              | string | no       | The model name used for completions (max_len: **50**).                                                                                                                                 | `codestral-2508`              |
| `telemetry.lang`                    | string | no       | The language used for completions (max_len: **50**).                                                                                                                                   | `python`                  |
| `telemetry.requests`                | int    | yes      | The number of previously requested completions.                                                                                                                                        | `1`                       |
| `telemetry.accepts`                 | int    | yes      | The number of previously accepted completions.                                                                                                                                         | `1`                       |
| `telemetry.errors`                  | int    | yes      | The number of previously failed completions.                                                                                                                                           | `0`                       |

```shell
curl --request POST \
  --url "http://localhost:5052/v2/code/generations" \
  --header 'Authorization: Bearer <access_token>' \
  --header 'X-Gitlab-Authentication-Type: oidc' \
  --header 'Content-Type: application/json' \
  --data-raw '{
    "prompt_version": 1,
    "project_path": "gitlab-org/gitlab-shell",
    "project_id": 33191677,
    "current_file": {
      "file_name": "test.py",
      "content_above_cursor": "// Create a Python function to generate prime numbers\n",
      "content_below_cursor": ""
    }
    "telemetry": [
      {
        "model_engine": "anthropic",
        "model_name": "claude-3-5-sonnet-20241022",
        "lang": "python",
        "requests": 1,
        "accepts": 1,
        "errors": 0
      }
    ]
  }'
```

Example response:

```json
{
  "id": "id",
  "model": {
    "engine": "anthropic",
    "name": "claude-3-5-sonnet-20241022",
    "lang": "python"
  },
  "experiments": [],
  "object": "text_completion",
  "created": 1682031100,
  "choices": [
    {
      "text": " bool:\n    return n % 2 == 0\n\n\ndef is_odd",
      "index": 0,
      "finish_reason": "length"
    }
  ]
}
```

##### V2 Prompt

This accepts a pre-built `prompt` and forwards it directly to the third-party provider.

| Attribute                           | Type   | Required | Description                                                                                                                                                                            | Example                              |
| ----------------------------------- | ------ | -------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------ |
| `prompt_version`                    | int    | yes      | The version of the prompt (options: 1 or 2)                                                                                                                                                             | `2`                                  |
| `prompt_id`            | string  | no       | The ID of the prompt             | `123456` |
| `project_path`                      | string | no       | The name of the project (max_len: **255**)                                                                                                                                             | `gitlab-orb/gitlab-shell`            |
| `project_id`                        | int    | no       | The ID of the project                                                                                                                                                                  | `33191677`                           |
| `model_provider`                    | string | no       | The name of the model provider. Valid values are: `anthropic` and `litellm`.                                                                                                           | `anthropic`                          |
| `model_name`                        | string | no       | The name of the model name. Valid values are: `claude-3-5-sonnet-20241022`, `claude-3-5-sonnet-20240620` if model_provider is `anthropic`. | `claude-3-5-sonnet-20241022`                         |
| `model_endpoint`                     | string | no       | The endpoint for the model. | `https://api.example.com/v3` |
| `model_api_key`                     | string | no       | The API key for the model. | `x3iJ-this-Is-key34EXam!pl3` |
| `model_identifier`                   | string | no       | The identifier for the model. | `36381667` |
| `current_file`                      | hash   | yes      | The data of the current file                                                                                                                                                           |                                      |
| `current_file.file_name`            | string | yes      | The name of the current file (max_len: **255**)                                                                                                                                        | `README.md`                          |
| `current_file.content_above_cursor` | string | yes      | The content above cursor (max_len: **100,000**)                                                                                                                                        | `import numpy as np`                 |
| `current_file.content_below_cursor` | string | yes      | The content below cursor (max_len: **100,000**)                                                                                                                                        | `def __main__:\n`                    |
| `prompt`                            | string | yes      | The content of a pre-built prompt                                                                                                                                                       | `Human: You are a code assistant...` |
| `telemetry`                         | array  | no       | The list of telemetry data from previous request (max_len: **10**)                                                                                                                     |                                      |
| `telemetry.model_engine`            | string | no       | The model engine used for completions (max_len: **50**)                                                                                                                                | `vertex-ai`                          |
| `telemetry.model_name`              | string | no       | The model name used for completions (max_len: **50**)                                                                                                                                  | `codestral-2508`                         |
| `telemetry.lang`                    | string | no       | The language used for completions (max_len: **50**)                                                                                                                                    | `python`                             |
| `telemetry.requests`                | int    | yes      | The number of previously requested completions                                                                                                                                         | `1`                                  |
| `telemetry.accepts`                 | int    | yes      | The number of previously accepted completions                                                                                                                                          | `1`                                  |
| `telemetry.errors`                  | int    | yes      | The number of previously failed completions                                                                                                                                            | `0`                                  |

```shell
curl --request POST \
  --url "http://localhost:5052/v2/code/generations" \
  --header 'Authorization: Bearer <access_token>' \
  --header 'X-Gitlab-Authentication-Type: oidc' \
  --header 'Content-Type: application/json' \
  --data-raw '{
    "prompt_version": 2,
    "project_path": "gitlab-org/gitlab-shell",
    "project_id": 33191677,
    "model_provider": "anthropic",
    "current_file": {
      "file_name": "test.py",
      "content_above_cursor": "// Create a Python function to generate prime numbers\n",
      "content_below_cursor": ""
    },
    "prompt": "Human: You are a code assistant...",
    "telemetry": [
      {
        "model_engine": "anthropic",
        "model_name": "claude-2.0",
        "lang": "python",
        "requests": 1,
        "accepts": 1,
        "errors": 0
      }
    ]
  }'
```

**For self-hosted model**

```shell
curl --request POST \
  --url "http://localhost:5052/v2/code/generations" \
  --header 'Authorization: Bearer <access_token>' \
  --header 'X-Gitlab-Authentication-Type: oidc' \
  --header 'Content-Type: application/json' \
  --data-raw '{
    "prompt_version": 2,
    "project_path": "gitlab-org/gitlab-shell",
    "project_id": 33191677,
    "model_provider": "model_provider", // Required
    "model_name": "model_name", // Required
    "current_file": {
      "file_name": "test.py",
      "content_above_cursor": "// Create a Python function to generate prime numbers\n",
      "content_below_cursor": ""
    },
    "prompt": "Human: You are a code assistant...",
  }'
```

Example response:

```json
{
  "id": "id",
  "model": {
    "engine": "anthropic",
    "name": "claude-2.0",
    "lang": "python"
  },
  "experiments": [],
  "object": "text_completion",
  "created": 1682031100,
  "choices": [
    {
      "text": "def generate_primes(n):\n",
      "index": 0,
      "finish_reason": "length"
    }
  ]
}
```

##### Responses

- `200: OK` if the service returns some completions.
- `422: Unprocessable Entity` if the required attributes are missing.
- `401: Unauthorized` if the service fails to authenticate using the access token.

## Embeddings

### Code embeddings

Generate embeddings for a list of code snippets. The access token must have the `generate_embeddings_codebase` unit primitive.

Both paths are handled by the same logic: they accept the same payload and return the same response.

```plaintext
POST /v1/embeddings/code_embeddings/index
POST /v1/embeddings/code_embeddings/search
```

| Attribute                   | Type             | Required                            | Description                                                                                                                                                              | Example                            |
| --------------------------- | ---------------- | ----------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ---------------------------------- |
| `model_metadata`            | hash             | yes                                 | Metadata of the model used to generate the embeddings.                                                                                                                   |                                    |
| `model_metadata.provider`   | string           | yes                                 | The model provider. Valid values are `gitlab` for GitLab-managed models and `litellm` for self-hosted models.                                                            | `gitlab`                           |
| `model_metadata.identifier` | string           | yes                                 | For the `gitlab` provider, the `gitlab_identifier` of an entry in `ai_gateway/model_selection/models.yml`. For the `litellm` provider, the self-hosted model identifier. | `text_embedding_005_vertex`        |
| `model_metadata.name`       | string           | Required for the `litellm` provider | Must be `embedding`. Do not set it for the `gitlab` provider.                                                                                                            | `embedding`                        |
| `model_metadata.endpoint`   | string           | Required for the `litellm` provider | The endpoint of the self-hosted model.                                                                                                                                   | `https://api.example.com/v1`       |
| `model_metadata.api_key`    | string           | no                                  | The API key of the self-hosted model.                                                                                                                                    | `x3iJ-this-Is-key34EXam!pl3`       |
| `contents`                  | array of strings | yes                                 | The list of texts to generate embeddings for.                                                                                                                            | `["def is_even(n: int) -> bool:"]` |
| `dimensions`                | int              | no                                  | The number of dimensions of the returned embeddings. Passed through to the model.                                                                                        | `768`                              |
| `litellm_drop_params`       | boolean          | no                                  | Passed to LiteLLM as `drop_params`. When `true`, LiteLLM drops parameters that the model does not support instead of raising an error.                                   | `true`                             |

Any `model_metadata.provider` other than `gitlab` or `litellm` is rejected with a `422` status code.

For the `litellm` provider, `model_metadata.identifier` follows LiteLLM's `provider/model` convention. An identifier without a `provider/` prefix is treated as `custom_openai`.

```shell
curl --request POST \
  --url "http://localhost:5052/v1/embeddings/code_embeddings/index" \
  --header 'Authorization: Bearer <access_token>' \
  --header 'X-Gitlab-Authentication-Type: oidc' \
  --header 'Content-Type: application/json' \
  --data-raw '{
    "model_metadata": {
      "provider": "gitlab",
      "identifier": "text_embedding_005_vertex"
    },
    "contents": [
      "def is_even(n: int) -> bool:",
      "return n % 2 == 0"
    ]
  }'
```

**For self-hosted model**

```shell
curl --request POST \
  --url "http://localhost:5052/v1/embeddings/code_embeddings/index" \
  --header 'Authorization: Bearer <access_token>' \
  --header 'X-Gitlab-Authentication-Type: oidc' \
  --header 'Content-Type: application/json' \
  --data-raw '{
    "model_metadata": {
      "provider": "litellm",
      "name": "embedding",
      "identifier": "custom_openai/my-embedding-model",
      "endpoint": "https://api.example.com/v1"
    },
    "contents": [
      "def is_even(n: int) -> bool:",
      "return n % 2 == 0"
    ]
  }'
```

Example response:

```json
{
  "model": {
    "engine": "litellm_embedding",
    "name": "text-embedding-005",
    "identifier": "text_embedding_005_vertex"
  },
  "predictions": [
    {
      "embedding": [-0.017, 0.043, 0.0072, -0.025, 0.031, 0.018],
      "index": 0
    },
    {
      "embedding": [0.022, -0.019, 0.035, 0.012, -0.028, 0.041],
      "index": 1
    }
  ]
}
```

Each `predictions[].index` is the position of the corresponding entry in the request's `contents` array.

#### Responses

- `200: OK` if the service returns embeddings.
- `400: Bad Request` if the model provider rejects the request.
- `401: Unauthorized` if the service fails to authenticate using the access token, or the model provider rejects the credentials.
- `422: Unprocessable Entity` if the required attributes are missing, or `model_metadata` is invalid. For example, an unsupported `provider`, or a missing `name` or `endpoint` for the `litellm` provider.
- `429: Too Many Requests` if the model provider rate-limits the request.
- `504: Gateway Timeout` if the request to the model provider times out.

## Model provider proxy

The proxy routes forward a request to a model provider and stream the response back. The request names a unit primitive
in the `X-Gitlab-Unit-Primitive` header, and the access token must have it.

| Route                      | Provider  |
|----------------------------|-----------|
| `POST /v1/proxy/anthropic/` | Anthropic |
| `POST /v1/proxy/openai/`    | OpenAI    |
| `POST /v1/proxy/vertex_ai/` | Vertex AI |

### Per-actor limit on in-flight requests

The proxy routes use the same per-actor limit on in-flight requests as the code suggestion and prompt routes.
The gateway counts the limit on each process, and the proxy routes have their own counters, so proxy requests do not
use up the limit of the other route groups. Every request counts against its user. A request from a self-managed
instance also counts against that instance, and a GitLab.com request counts against its root namespace.

The limit is off by default, so a self-hosted AI Gateway never rejects a request unless you turn it on. Set the mode
with `AIGW_PROXY_ENDPOINTS__ACTOR_LIMIT_MODE`:

- `off` (default): no check.
- `log`: serve every request, and log and count the requests that would be rejected.
- `enforce`: answer `429: Too Many Requests` with an `x-gitlab-rate-limit: proxy_actor_limit` header when any counter
  is at its limit.

| Environment variable                            | Default | Description                                                                                             |
|-------------------------------------------------|---------|---------------------------------------------------------------------------------------------------------|
| `AIGW_PROXY_ENDPOINTS__ACTOR_LIMIT_MODE`        | `off`   | `off`, `log`, or `enforce`.                                                                             |
| `AIGW_PROXY_ENDPOINTS__USER_LIMIT`              | `5`     | Maximum in-flight requests per user.                                                                    |
| `AIGW_PROXY_ENDPOINTS__INSTANCE_LIMIT`          | `20`    | Maximum in-flight requests per self-managed instance.                                                   |
| `AIGW_PROXY_ENDPOINTS__INSTANCE_LIMIT_PER_SEAT` | `0.05`  | In-flight requests per Duo seat of a self-managed instance, used when it exceeds the instance limit.    |
| `AIGW_PROXY_ENDPOINTS__NAMESPACE_LIMIT`         | `20`    | Maximum in-flight requests per GitLab.com root namespace.                                               |

The `429` response is not the same as a `429` from the model provider. The rejected request never reaches the provider.
