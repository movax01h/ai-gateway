# Tests

This project uses [Pytest](https://docs.pytest.org/en/stable/) for testing.
Additionally, we use several Pytest plugins to enhance our testing capabilities:

- `pytest-asyncio`: For testing asynchronous code.
- `pytest-cov`: For code coverage reporting.
- `pytest-randomly`: For randomizing test order to detect inter-dependencies.
- `pytest-watcher`: For running tests in watch mode.
- `pytest-xdist`: For running tests in parallel.

## Testing guide

Every code change must be accompanied by unit tests that cover 100% of the changes. This is verified at the
end of the `tests:unit` CI job on merge requests.

For code changes that introduce or affect the interface between the Duo Workflow Service and external components there
must be at least one test that demonstrates the entire flow involving the code change. This includes changes that
introduce new API endpoints or gRPC methods, or code that interacts with critical components of the GitLab
infrastructure, like internal events and billing events. These "request" tests should aim to use mocks as minimally as
possible to exercise as much of the code stack involved as possible. Using mocks to simulate interactions with external
components (like calls to LLM providers or to Snowplow) is acceptable. As an example, see these tests that assert that
billing events are emitted from
[HTTP API calls](https://gitlab.com/gitlab-org/modelops/applied-ml/code-suggestions/ai-assist/-/blob/d1cbc37924cf2e1ddb614b64cd297d98767033d2/tests/api/v1/proxy/test_anthropic.py#L94-153)
and
[gRPC calls](https://gitlab.com/gitlab-org/modelops/applied-ml/code-suggestions/ai-assist/-/blob/6d461a8f888e2fdf980907213abb0c9056287b09/tests/duo_workflow_service/test_server.py#L527-638).

## Unit test

To run the entire unit test suite, you can use the following command:

```shell
make test
```

To run the tests in watch mode, use the following command:

```shell
make test-watch
```

To see test coverage, you can run the following command:

```shell
make test-coverage
```

This will run all the tests, output coverage in the terminal and generate an HTML report.
You can view the HTML report by running:

```shell
open htmlcov/index.html
```

Coverage is measured through [`sys.monitoring`](https://docs.python.org/3/library/sys.monitoring.html)
rather than coverage.py's default C trace function, set by `core = "sysmon"` under
`[tool.coverage.run]` in `pyproject.toml`. It reports the same line numbers and costs far less:
on `tests/api` the overhead of adding `--cov` drops from +98% to +18%. Because it lives in the
config file, any invocation picks it up, including a bare `poetry run pytest --cov`.

If you need the old behavior, for example to compare against a historical measurement, override
it for a single run:

```shell
COVERAGE_CORE=ctrace poetry run pytest --cov --cov-report term
```

`sys.monitoring` cannot measure branches on Python 3.12. Coverage only measures lines here, but if
`branch = true` is ever added to `[tool.coverage.run]`, coverage.py warns and falls back to the C
tracer by itself.

-**Important**: To prevent issues with `pytest-xdist` failing on `capture_logs` [requests](https://www.structlog.org/en/stable/testing.html) and leaking state in test environment, we've disabled `cache_logger_on_first_use=False` for testing purposes to preserve event state.

### Running a single test file

Tests run in parallel by default for speed. If you need to debug a specific test, it's recommended to run it
individually. To run a single test file, use the following command:

```shell
poetry run pytest -vv -W default {name of test file}
```

If you run into an error `command not found: pytest` try to run `make install-test-deps` first. This command:

1. Installs `pytest`.
1. Makes your shell ready to run the tests.

## Integration test

Integration tests verify that the API endpoints correctly handle requests and return appropriate responses.
Unlike unit testing, integration tests send requests to the server as a black-box component without mocking application code.

- Integration tests are located at `integration_tests` directory.
- Integration tests are slower than unit tests. Adding too many test cases could result in slower CI pipelines, which could affect productivity negatively.
- According to [the GitLab testing guide](https://docs.gitlab.com/ee/development/testing_guide/testing_levels.html#white-box-tests-at-the-system-level-formerly-known-as-system--feature-tests),
  it's ideal to just cover happy path, unhappy path and regression cases. The rest of the low-level testing should be covered in unit testing.

### Run integration test locally

Update your [application settings](application_settings.md) file:

```shell
# .env

# Enable authentication and authorization by default.
# It can be skipped only when "Bypass-Auth" header is specified. We use it for getting the self-signed JWT at the initial request.
AIGW_AUTH__BYPASS_EXTERNAL=false
AIGW_AUTH__BYPASS_EXTERNAL_WITH_HEADER=true
```

Restart you local AI GW: `poetry run ai_gateway`. You need local AI GW up and running during the test:

```shell
poetry run ai_gateway
```

Open a new terminal and run the following command:

```shell
# Adjust `AI_GATEWAY_URL` for your local AI GW url

export AI_GATEWAY_URL=http://localhost:5052
make test-integration
```

## LiteLLM parameter tests

LiteLLM parameter tests check that LiteLLM accepts the parameters our code sends for every LiteLLM model in `models.yml`.
They run LiteLLM's real code against a fake HTTP transport, so they need no credentials.
They are located in the `litellm_param_tests/` directory and run in the `tests:litellm-params` job on Renovate LiteLLM bump merge requests.
See [LiteLLM parameter tests](litellm_param_tests.md).

## Agent tests

Agent tests validate Duo Workflow Service agent behavior by executing against a real Anthropic LLM.
Unlike integration tests, agent tests exercise the agent classes directly (for example, `ChatAgent` and `PromptAdapter`)
rather than sending requests through the DWS server API.
Tests can use deterministic assertions (tool calls, response structure) and, optionally,
an LLM-as-judge for semantic validation of response quality.

Here is an example of an agent test:

```python
@pytest.mark.asyncio
async def test_how_many_open_issues(analytics_agent, initial_state, mock_gitlab_client):
    mock_glql_response(mock_gitlab_client, glql_response(SAMPLE_ISSUES, count=42))

    result = await ask_agent(
        analytics_agent, initial_state,
        "How many open issues are there in the gitlab-org group?",
    )

    # Deterministic assertions on tool usage
    result.assert_has_tool_calls().assert_called_tool("run_glql_query")

    # Optional: LLM-as-judge semantic validation
    await result.assert_llm_validates(["Response says 42 open issues"])
```

- Agent tests are located in the `agent_tests/` directory.
- Shared fixtures and helpers (LLM setup, `ask_agent`, LLM-as-judge validator) live at the `agent_tests/` root.
- Agent-specific test suites live in subdirectories (for example, `agent_tests/analytics_agent/`).
- Agent tests require the `ANTHROPIC_API_KEY` environment variable.
- The execution and validation models are configurable via `--execution-model` and `--validation-model` CLI options
  (Anthropic models only).
- A pass rate per test file is printed at the end of each run and written to
  `.test-reports/agent_tests/<suite>-summary.md` and `.json`, so results are comparable across runs
  and across agent variants. Skipped tests are excluded from the denominator, and `--reruns` retries
  are counted once.
- Some suites cache the agent responses they score on disk, so that several test files can score the
  same response without generating it twice. Pass `--refresh-cache` to regenerate.
- `agent_tests/flow_creator/` is the benchmark baseline for the Flow Creation
  foundational agent. See its
  [README](../agent_tests/flow_creator/README.md) before interpreting its scores.

### Run agent tests locally

Run all agent tests:

```shell
export ANTHROPIC_API_KEY=<your-key>
make test-agents
```

Run tests for a specific agent by setting `AGENT_TEST_DIR`:

```shell
AGENT_TEST_DIR=analytics_agent/ make test-agents
```

To override the models used for execution and validation:

```shell
EXECUTION_MODEL=claude-haiku-4-5-20251001 VALIDATION_MODEL=claude-haiku-4-5-20251001 make test-agents
```

### CI

Agent tests run as manual jobs in CI (for example, `tests:agents:analytics`).
Each agent has its own CI job extending the `.tests:agents` base template.
The jobs require the `ANTHROPIC_API_KEY` CI variable to be configured.
A job runs automatically on merge request pipelines that change the agent's flow config or its tests.
Pass-rate summaries, generated artifacts, and a JUnit report are published as job artifacts.

## Sanity test

The sanity test submits a SWE-bench evaluation to the
[CEF service](https://cef.runway.gitlab.net) via `scripts/submit_cef_eval.sh` and polls until it
completes. It runs in a child pipeline (`.gitlab/ci/sanity-check.gitlab-ci.yml`) started by the
`sanity-check-trigger` job (`.gitlab/ci/test.gitlab-ci.yml`) on MR pipelines and pushes to
`main` that change Duo Workflow Service dependencies. The child pipeline has two jobs:

1. `sanity-tests:register` registers the evaluation and passes its request ID to the next job
   in a dotenv report. It takes a few seconds.
1. `sanity-tests` starts 20 minutes later (`when: delayed`) and polls every 60 seconds until
   the evaluation completes or fails. CEF needs about 20 minutes to set up its VM, so no runner
   waits during that time. If the registration fails, `sanity-tests` does not run.

To run the evaluation again, retry `sanity-tests:register`, then retry `sanity-tests`. A retry of
`sanity-tests` alone polls the same evaluation again. Use it after a failed status request or a
timeout.

The trigger waits for `tests:unit` and
then succeeds as soon as the child pipeline starts (fire-and-forget), so the ~30 min eval never
blocks or delays the parent pipeline; the result appears as a downstream pipeline. The wait on
unit tests is deliberate: a registered CEF experiment cannot be canceled and consumes a
dedicated VM, so the delay lets rapidly superseded pipelines auto-cancel before submitting.
On a Draft merge request, the job is manual. Marking the merge request as ready does not
start a pipeline, so to get the eval before merge, push again, run a new pipeline, or start
the manual job.
The trigger also runs on MR pipelines that change `.gitlab/ci/sanity-check.gitlab-ci.yml` or
`scripts/submit_cef_eval.sh`, so a change to the eval pipeline can be tested in its own merge
request.

### Triaging sanity-check failures

The AI Core Infra group (`category:model evaluation infra`) triages failures of the child
pipeline, distinguishing:

- Infra/setup failures in CEF (GDK provisioning, CEF service availability, LLM provider quota,
  GCP infra quota): fixed by the group.
- Legit failures caused by the code changes in the MR: routed back to the MR author.

Tracking the false-failure rate is a prerequisite for making the job blocking (Phase 3, see
[ai-evaluation#1019](https://gitlab.com/gitlab-org/modelops/ai-model-validation-and-research/ai-evaluation/prompt-library/-/work_items/1019)).

### `CEF_SERVICE_ACCOUNT_PAT`

Authentication uses a GitLab PAT read from Vault at job runtime via JWT (OIDC) auth: the job
requests a `VAULT_ID_TOKEN` for `https://vault.gitlab.net` and exposes the secret as
`CEF_SERVICE_ACCOUNT_PAT`. The secret lives at the canonical project's shared path:

```plaintext
gitlab-com/gitlab-org/modelops/applied-ml/code-suggestions/ai-assist/shared/cef-service-account
```

with the PAT in the `personal_access_token` field (browse the enclosing
[`shared/` directory in Vault](https://vault.gitlab.net/ui/vault/secrets/ci/kv/list/gitlab-com/gitlab-org/modelops/applied-ml/code-suggestions/ai-assist/shared/)).

That path is written out in full in `.gitlab/ci/sanity-check.gitlab-ci.yml` on purpose. Building it
from the `VAULT_SECRETS_PATH`/`VAULT_SECRETS_SHARED_PATH` variables provisioned for the job does not
work, because those are derived from `CI_PROJECT_PATH`: pipelines in the
[security mirror](https://gitlab.com/gitlab-org/security/modelops/applied-ml/code-suggestions/ai-assist)
would resolve `gitlab-com/gitlab-org/security/modelops/.../shared/cef-service-account`, where no
such secret exists. Both projects share the one canonical secret, so keep the path literal.

- **How to rotate**: from the
  [AI Evaluation](https://gitlab.com/groups/gitlab-org/modelops/ai-model-validation-and-research/ai-evaluation/-/settings/service_accounts)
  group's service account settings, open `cef-service-prod` and generate a new access token
  (`read_api` scope), then update the `personal_access_token` field of the Vault secret above.
  Revoke the old token once the new one is confirmed working.
- **Who/cadence**: managed by the AI Core Infra group. The token belongs to the `cef-service-prod`
  service account in the
  [AI Evaluation](https://gitlab.com/groups/gitlab-org/modelops/ai-model-validation-and-research/ai-evaluation/)
  group (token name `ai-gateway-ci-pat`). GitLab PATs expire at most 365 days after creation;
  rotate before the current token's expiry date to avoid a silent `sanity-tests` failure.
- **Proposed improvement**: OIDC ID-token auth for CI jobs is being proposed in
  [ai-evaluation#962](https://gitlab.com/gitlab-org/modelops/ai-model-validation-and-research/ai-evaluation/prompt-library/-/work_items/962),
  which would remove the need for a stored PAT entirely.

## Merge train

The MR pipeline runs the full suite on the merged result, so a merge train into `main` does not run it again. It runs:

- `feature-tests`, the DAP feature tests in `gitlab-org/gitlab`. They run automatically only on the merge train.
- `pre-merge-checks`, which fails unless an MR pipeline tested the current commit, passed, and is under 24 hours old.
  If it fails, kick off a new MR pipeline and add the merge request to the merge train again.
  Renovate and other fork merge requests need a pipeline in the parent project first, because `pre-merge-checks` counts
  only pipelines in this project. Run it from the **Pipelines** tab of the merge request, see
  [Run pipelines in the parent project](https://docs.gitlab.com/ci/pipelines/merge_request_pipelines/#run-pipelines-in-the-parent-project).
- The dependency scanning job that the project's security settings add. SAST and secret detection already ran on the
  merged result in the MR pipeline.

Merge trains into stable branches and in the security fork still run the full pipeline.

## Code guidelines

- Avoid using [provider overriding](https://python-dependency-injector.ets-labs.org/providers/overriding.html),
  since it can lead to divergences between test and runtime behavior. See
  [this issue](https://gitlab.com/gitlab-org/modelops/applied-ml/code-suggestions/ai-assist/-/issues/511)
  for more details.
- If you need to use a fixture in a test but the value of the fixture is not used within the test itself, use
  `@pytest.mark.usefixtures` instead of adding an unused argument. See
  [the pytest docs](https://docs.pytest.org/en/7.1.x/how-to/fixtures.html#use-fixtures-in-classes-and-modules-with-usefixtures)
  for more details.
