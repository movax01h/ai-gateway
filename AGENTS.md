# AGENTS.md

This file provides guidance to GitLab Duo when working with this repository.

Before you commit or open an MR, read [Commit Guidelines](#commit-guidelines): commit messages and
MR titles must be Conventional Commits, or `lint:commit` fails.

## Architectural Overview

### Project Structure

This repository contains two main services:

1. **AI Gateway** (`ai_gateway/`): Standalone service providing AI features (Code Suggestions, Duo Chat) to all GitLab instances (SaaS, self-managed, dedicated)
1. **Duo Workflow Service** (`duo_workflow_service/`): Python-based LangGraph service managing AI-powered workflows, handling communication between UI, LLM providers, and executors

### Design Patterns

**Clean Architecture**: The project follows [The Clean Architecture](https://blog.cleancoder.com/uncle-bob/2012/08/13/the-clean-architecture.html) paradigm with clear layer separation and dependencies flowing inward.

**Dependency Injection**: Uses [Dependency Injector](https://python-dependency-injector.ets-labs.org/) framework extensively. Container definitions are in `**/container.py` files. `ai/platform/container.py` holds the providers that both apps use, and `ai/apps/{aigw,dws}/container.py` add the providers of one app. `ai_gateway/container.py` is the union of both app containers, and the entrypoints still use it.

**Module boundaries**: `lib/` is the lowest layer, so new code in it must not import from `ai/`, `ai_gateway/` or `duo_workflow_service/` (see [`docs/module_boundaries.md`](docs/module_boundaries.md)). Such an import can work in an isolated `python -c "import ..."` and still fail CI with a circular import; the container wiring tests (`tests/lib/test_container_wiring.py`, `tests/ai/**/test_container.py`) catch it.

**LangGraph Abstraction Layers** (Duo Workflow Service):

- **LangGraph APIs Layer**: Low-level LangGraph package interactions
- **Components Layer**: Reusable graph components built on LangGraph APIs (`duo_workflow_service/components/`, `duo_workflow_service/agent_platform/`)
- **Workflows Layer**: Ready-to-use workflow configurations combining components (`duo_workflow_service/workflows/`)

Each layer only uses entities from the layer directly below it (enforced via CI static scanning).

**GitLab GraphQL version compatibility** (Duo Workflow Service): Add new fields to the newest file in `duo_workflow_service/gitlab/queries/versioned/` with `@gl_introduced(version: "X.Y.0")` instead of creating a new versioned file. See `duo_workflow_service/gitlab/queries/README.md`.

### Key Dependencies

- **FastAPI**: Web framework for API endpoints
- **Pydantic**: Data validation and settings management
- **LangGraph** + **LangChain** ecosystem (Anthropic, Community, Google Vertex AI, OpenAI): Workflow orchestration and LLM provider integrations
- **LiteLLM**: Unified interface for multiple LLM providers
- **Anthropic**: Claude model integration
- **Google Cloud AI Platform**: Vertex AI integration
- **Tree-sitter** + tree-sitter-language-pack: Code parsing for suggestions
- **Transformers**: Tokenization
- **gRPC**: Communication protocol for Duo Workflow Service
- **Python-GitLab**: GitLab API client
- **Prometheus** (`prometheus-client`, `prometheus-fastapi-instrumentator`): Metrics collection

> See `pyproject.toml` for exact pinned versions (updated frequently via Renovate).

### Component Interactions

**AI Gateway**:

- API endpoints (`ai_gateway/api/v{1,2,3,4}/`) handle HTTP requests
- Middleware (`ai_gateway/api/middleware/`) processes authentication, feature flags, internal events, usage quotas
- Code Suggestions flow: API → Processing (pre/post) → Model Engine → Prompt Builder → LLM
- Prompts are versioned templates using Jinja2, in `ai/features/<domain>/<feature>/prompts/` (new) and
  `ai_gateway/prompts/definitions/` (legacy, frozen)

**Duo Workflow Service**:

- gRPC server receives workflow requests
- Workflows (`duo_workflow_service/workflows/`) compile LangGraph graphs from components
- Checkpointer (`duo_workflow_service/checkpointer/`) saves state to GitLab
- Tools (`duo_workflow_service/tools/`) provide LLM capabilities (filesystem, Git, GitLab API, etc.)
- Agents (`duo_workflow_service/agents/`) orchestrate planning and execution

**Configuration**: Environment-based using Pydantic Settings with `AIGW_` prefix. See `ai_gateway/config.py` and `example.env`.

## Essential Commands

### Development Setup

```shell
# Install dependencies
poetry install

# Activate virtualenv
. ./.venv/bin/activate
# or, in bash/zsh: eval $(poetry env activate)

# Copy environment template
cp example.env .env
# Edit .env with required credentials (ANTHROPIC_API_KEY, GCP auth, etc.)

# Authenticate with GCP
gcloud auth application-default login
```

**Agent environment notes:**

- Python dependencies (e.g. `yaml`) live in the project virtualenv, not the
  system `python3`. Activate it first (`. ./.venv/bin/activate`) or use
  `poetry run python ...` before importing them.
- `jq` is provided for parsing `glab api` JSON output; if it is ever
  unavailable, fall back to `python3 -c 'import json,sys; ...'`.
- `make` may print `TMPDIR value /tmp/...: No such file or directory`; it
  falls back to `/tmp` and succeeds — this warning is benign.
- `check-pylint` may print `Unable to create directory /root/.cache/pylint`;
  pylint cannot persist its cache in a read-only home — the lint result is
  unaffected.
- In the Duo agent sandbox, commands run under `/bin/sh` (dash), not bash:
  process substitution (`<(...)`) and other bashisms fail with
  `Syntax error: "(" unexpected`. Write to temp files and `diff`/`comm` them
  instead.
  `${PIPESTATUS[0]}` also fails (`Bad substitution`) and `${PIPESTATUS}` expands
  empty. Not every `/bin/sh` supports `set -o pipefail` (older dash rejects it), so don't
  rely on it. To keep a command's exit status past a pipe (`tail`, `grep`, `head`), redirect
  its output to a file, save `$?` before reading the file, and report the saved value, for
  example `make test > /tmp/out.log 2>&1; status=$?; tail -n 50 /tmp/out.log; echo "exit=$status"`.

### Running Services

```shell
# AI Gateway (with hot reload)
poetry run ai_gateway
# or: poetry run ai-gateway

# Duo Workflow Service
poetry run duo-workflow-service

# Local development with Docker Compose
make develop-local
```

### Testing

```shell
# Run all tests (parallel)
make test
# or: poetry run pytest -n auto

# Run specific test file/directory
poetry run pytest tests/path/to/test_file.py

# Run with coverage
make test-coverage

# Run integration tests
make test-integration

# Watch mode (auto-rerun on changes)
make test-watch
```

`make test` and `pytest tests` skip `integration_tests/` (outside pytest's `testpaths`), and CI's
`tests:integration` job runs it. `make test` also skips `agent_tests/` and `litellm_param_tests/`. When you
remove or rename code, run `git grep <symbol>` over the whole repo. To run the in-process Duo Workflow tests,
use `poetry run pytest integration_tests/duo_workflow_service/`. The rest of `integration_tests/` needs a
running AI Gateway (see `docs/tests.md`), so `make test-integration` fails without one.

On merge requests, `tests:unit` also checks that every changed line has test
coverage (`diff-cover --fail-under=100`), so 100% of the lines you add or change
must be covered. Run the same check locally before you push:

```shell
git fetch origin main
make test-coverage-ci      # full suite; writes .test-reports/coverage.xml
make test-undercoverage    # lists the uncovered changed lines
```

`make test-coverage-ci` exits with a non-zero status when a test fails, but it
still writes the report. Run `make test-undercoverage` anyway.

For a faster check, write the report from only the tests for your change. Lines
that only other tests cover then show as uncovered, so confirm those with the
full run.

```shell
poetry run pytest tests/path/to/test_file.py --cov --cov-report xml:.test-reports/coverage.xml
make test-undercoverage
```

To skip the check on an MR, add the
`pipeline:skip-undercoverage` label.

### Linting and Formatting

```shell
# Run all linters (code + docs)
make lint

# Auto-fix formatting issues (codespell, ruff, docformatter)
make format

# Individual linters
make check-ruff          # Ruff lint + format check
make check-pylint        # Custom pylint checkers only (ruff owns general rules)
make check-mypy          # Type checking
make check-codespell     # Spell checking
make check-docformatter  # Docstring formatting
make check-editorconfig  # Editorconfig conformance
make check-yamllint      # YAML linting
make check-graphql       # GraphQL schema validation
make lint-proto          # buf lint for protobuf contracts

# Auto-format code
make ruff-format    # ruff format (fixes what check-ruff's format check flags)
make ruff-fix       # ruff check --fix only; does not format
make docformatter
make codespell      # Auto-fix spelling

# Lint documentation (all docs, a few seconds)
make lint-doc  # Runs vale + markdownlint + lychee
make markdownlint
make vale
make lychee
```

Always run these `make` targets rather than invoking `pytest`, `mypy`,
`ruff`, `pylint`, or the doc linters directly. The doc linters come from
`.tool-versions` via mise, not npm, so `npx markdownlint-cli2` fails even
though `make markdownlint` works. Exception: `make test` always runs the full
suite and takes no path argument, so to run specific tests use
`poetry run pytest <path>`. When piping output from any command whose exit
status matters through tools such as `tail` or `grep`, enable `set -o pipefail`
in bash, or otherwise preserve the producer's exit status (under `/bin/sh`, see the
dash note in Development Setup) so a failing command cannot appear successful
because the final pipeline command succeeded. `make test`,
`check-mypy`, `check-ruff`, and `check-pylint` install required dependencies
first via `install-test-deps`/`install-lint-deps`, and `check-mypy` also passes an
`--exclude` flag for `scripts/vendor/*` that a bare `mypy` invocation would
silently skip, causing local results to disagree with CI.

The `install-*-deps` steps (and `duo-workflow-docs`/`duo-workflow-flow-schema`)
run `poetry install`, which needs network
access. In network-restricted environments (e.g. agent sandboxes) with a
pre-installed `.venv`, prefix the make target with `CI=true` (e.g.
`CI=true make check-mypy ...`) — the Makefile skips the install step when
`CI=true` and `.venv` exists. This also applies to other targets that run
`poetry install`. The same prefix fixes lefthook hooks that fail in the
install step (`CI=true git commit ...`); prefer it over `LEFTHOOK=0`, which
skips the checks entirely.

The pre-installed `.venv` matches the `poetry.lock` of the commit the session
started on. After you check out or rebase onto another ref, run
`git diff --stat <start-sha> HEAD -- poetry.lock`. If the lock changed, run
`poetry install --with test,lint`. If that can't reach the network, the
`.venv` is stale, so run the same tests on the base ref to find failures that
come from the environment and not your change. Report those tests as
unverified.

`check-mypy` and `check-pylint` scan the whole repo by default and can exceed
sandbox timeouts. For local checks, set `LINT_WORKING_DIR` to the changed Python
files so the Makefile keeps the CI options. For scoped docformatter checks,
pass a directory instead; the Makefile runs docformatter recursively (`-r`).

```shell
CI=true MYPY_NUM_WORKERS=0 make -k check-mypy check-pylint LINT_WORKING_DIR="path/to/changed_file.py tests/path/to/test_changed_file.py"
```

In an agent sandbox, the sockets mypy's parallel workers use are blocked, so
`check-mypy` and the lefthook mypy hook fail with `Failed to establish connection
with worker` (or a `PermissionError` from `socket`). Set `MYPY_NUM_WORKERS=0`
from the start, for `make check-mypy` and as a prefix to `git commit` (for
example `CI=true MYPY_NUM_WORKERS=0 git commit ...`), to check in-process.

Run the full-repo `check-mypy` or `check-pylint` only when you can allow a longer timeout;
never weaken the check to make it pass.

### Pre-commit Hooks

```shell
# Install Lefthook hooks
lefthook install

# Run pre-commit manually
lefthook run pre-commit

# Disable temporarily
LEFTHOOK=0 git commit ...
```

Don't pipe `git commit` output (`| tail`): the pipeline reports `tail`'s exit
status and hides a lefthook failure. If a commit's outcome is unclear, never
`sleep` and retry blind: verify with `git log --oneline -1` (and
`git rev-parse -q --verify MERGE_HEAD` during a merge) before retrying or
pushing.

### Protocol Buffers

```shell
# Generate all proto files (Python, Go, Ruby, Node)
make gen-proto

# Generate specific language
make gen-proto-python
make gen-proto-go
make gen-proto-ruby
make gen-proto-node

# Clean proto artifacts
make clean-proto
```

After changing `contract/contract.proto` (including resolving merge conflicts in it), regenerate
the clients with these targets instead of hand-editing them: the `check-proto-*` CI jobs fail on
any byte diff. Each changed client also needs a version higher than the one on `origin/main`.
`gen-proto-node` bumps `clients/node/package.json` only when its output changes during that run, so
compare the Node version with `origin/main` yourself. Bump
`clients/ruby/lib/gitlab/duo_workflow_service/version.rb` and `clients/ruby/Gemfile.lock` by hand.
Check both versions again after merging `main`.

> **Apple Silicon (arm64) note:** `make gen-proto-ruby` runs `grpc_tools_ruby_protoc`
> from the `grpc-tools` gem, which ships an **x86_64-only** `protoc`/`grpc_ruby_plugin`.
> On Apple Silicon you must have Rosetta 2 installed to execute it, otherwise the step
> fails with `Bad CPU type in executable`. Install it once with:
>
> ```shell
> softwareupdate --install-rosetta --agree-to-license
> ```
>
> The Makefile runs the Ruby generator via `bundle exec` against `clients/ruby/Gemfile`,
> so it uses the **pinned** `grpc-tools` version (matching CI) rather than any globally
> installed gem. Don't substitute Homebrew's `protoc` — its protoc version differs and
> produces a diff (e.g. `::Google::Protobuf` vs `Google::Protobuf`) that breaks the
> `check-proto-ruby` CI job.

### Other Utilities

```shell
# Generate Duo Workflow graph documentation
make duo-workflow-docs

# Validate model selection config
poetry run validate-model-selection-config
```

`docs/duo_workflow_service_graphs.md` is generated from the flow configs in
`duo_workflow_service/agent_platform/{v1,experimental}/flows/configs/` and
`ai/features/*/*/config/`, and from the legacy workflows in
`duo_workflow_service/workflows/`, so never hand-edit it: run
`make duo-workflow-docs` after changing any of these sources. To resolve merge
conflicts in the generated doc, first resolve any conflicts in those sources,
then run `make duo-workflow-docs`. Regeneration replaces the doc, so either
conflicted version is fine as a starting point.

## Code Style

### Formatting Rules

- **Line length**: `ruff format` targets 88 characters (default); not hard-enforced as a lint error (`E501` is ignored) — Pylint and docformatter allow up to 120 characters
- **Import sorting**: Handled by Ruff's `isort`-compatible rule group (`I`), configured in `[tool.ruff.lint.isort]`
- **Code formatter**: `ruff format`
- **Docstrings**: Google-style for public classes, functions, and methods. Keep
  `Args:` in sync when parameters change. Format with `docformatter` (max 120 chars).
- **Indentation**: `check-editorconfig` requires every line of a `.py` file to be indented in multiples of 4,
  including lines inside multi-line string literals; build such text from single-line strings instead

### Python Conventions

Use type hints (mypy enforced incrementally).

```python
# Good
def process_data(data: str, transform: bool = True) -> str:
    return data.upper() if transform else data

# Bad
def process_data(data, transform=True):
    return data.upper() if transform else data
```

Use Pydantic models for configuration and validation instead of raw
dicts or ad hoc `os.environ` reads.

```python
# Good
class ConfigLogging(BaseModel):
    level: str = "INFO"
    format_json: bool = True

# Bad
LOGGING_LEVEL = os.environ.get("LOGGING_LEVEL", "INFO")
LOGGING_FORMAT_JSON = os.environ.get("LOGGING_FORMAT_JSON", "true") == "true"
```

Wire dependencies through the container with `@inject`/`Provide[...]`
rather than importing and instantiating them directly.

```python
# Good
@inject
def __init__(
    self,
    model: BaseModel = Provide[ContainerModels.model],
):
    self._model = model

# Bad
def __init__(self):
    self._model = build_model_from_config(load_config())
```

Use structured logging with bound context instead of string-formatted
messages.

```python
# Good
self.log = structlog.stdlib.get_logger("component").bind(request_id=request_id)
self.log.info("Processing request", user_id=user_id)

# Bad
logging.info(f"Processing request {request_id} for user {user_id}")
```

Use async/await for I/O operations; don't block the event loop with
synchronous clients.

```python
# Good
async def fetch_data(self, url: str) -> dict:
    async with httpx.AsyncClient() as client:
        response = await client.get(url)
        return response.json()

# Bad
def fetch_data(self, url: str) -> dict:
    response = requests.get(url)
    return response.json()
```

### Naming Conventions

- **Files**: `snake_case.py` (test files: `test_*.py`)
- **Classes**: `PascalCase`
- **Functions/methods**: `snake_case`
- **Constants**: `UPPER_SNAKE_CASE`; prefix with `_` when only the defining module uses them (tests may import them)
- **Private members**: `_leading_underscore`
- **Environment variables**: `AIGW_SECTION__SUBSECTION__KEY` (double underscore for nesting)

### Linting Suppressions

**Avoid inline pylint/mypy/ruff disables** (`# pylint: disable=...`, `# type: ignore`, `# noqa`). They negate agreed-upon code standards. If absolutely necessary, provide a comment explaining why:

```python
# Protobuf generated code can't be parsed by pylint
# pylint: disable=no-name-in-module
from contract.contract_pb2 import Action
```

### Testing Conventions

- Test files mirror source structure: `tests/path/to/test_module.py` for `path/to/module.py`.
  `check-pylint` (W5003, `file-naming-for-tests`) fails a test file with no matching source module. For a
  cross-cutting test, add `# pylint: disable=file-naming-for-tests` on the first line, as
  `tests/prompts/test_shipped_model_families.py` does.
- Prefer `@pytest.mark.parametrize` over multiple near-identical test functions that only vary
  in input/expected values. This convention is used extensively already, but it requires actively
  noticing and restructuring duplicated tests — no linter flags the alternative, so don't default
  to a new test function per case.

```python
# Good
@pytest.mark.parametrize("value,expected", [("a", "A"), ("b", "B")])
def test_upper(value, expected):
    assert value.upper() == expected

# Bad
def test_upper_a():
    assert "a".upper() == "A"

def test_upper_b():
    assert "b".upper() == "B"
```

- Enable feature flags in tests with the root `enable_feature_flags` fixture, not a bare
  `current_feature_flag_context.set(...)` or a custom fixture with manual token reset; the autouse
  `reset_feature_flag_context` fixture already isolates tests (see `docs/feature_flags.md`).
- Name fixtures with `@pytest.fixture(name="...")` so call sites reference them as plain values,
  keeping the defining function's name free to describe its implementation.

```python
# Good
@pytest.fixture(name="mock_app_dependencies")
def mock_app_dependencies_fixture():
    ...

def test_something(mock_app_dependencies):
    ...

# Bad
@pytest.fixture
def mock_app_dependencies():
    ...
```

## Git Workflow

Use `glab` for MR/issue CLI operations (or the GitLab MCP tools, if available).

### Agent Environment Notes

- Worktrees usually check out a single branch, so local `main` may not exist.
  Diff against `origin/main` (for example `git fetch origin main`, then
  `git diff origin/main...HEAD`), and never assume `main` resolves locally.
- For conflict-resolution tasks with a restricted file scope, use
  `git diff --name-only --diff-filter=U` to identify conflicts. After
  `git merge origin/<target>`, `git diff --cached --name-only` lists every
  file the target brought in, so it is not a scope check. Commit locally, then
  confirm `git diff-tree --cc --name-only -r HEAD` (files that differ from both
  parents) only lists conflicted files before pushing; stop if it does not.
- Shell commands have a default timeout (often ~120s). A `git commit` or
  `git push` that runs lefthook hooks can take over 60s (a 120s timeout was
  hit on a merge commit), so give it 300s. Don't block a single call with a long `sleep`. Instead,
  request a longer timeout if your tool supports it, and poll in a bounded loop with an early break:
  `for i in $(seq 1 5); do glab ci get ... | grep -q '^status:.*success' && break; sleep 30; done`.
  Budget the timeout when looping tests (`for i in $(seq 1 30); do pytest ...`): a run of
  ~10s each already exceeds 300s. Use fewer iterations or a longer timeout, and split a
  loop's pass/fail tally from a full output capture run.

### Branch Naming

No strict convention enforced, but descriptive names recommended:

- `feature/add-new-tool`
- `fix/authentication-bug`
- `refactor/cleanup-prompts`

### Commit Guidelines

**Conventional Commits** enforced via `commitlint`:

```plaintext
<type>(<scope>): <subject>

<body>

<footer>
```

**Types**: `feat`, `fix`, `docs`, `style`, `refactor`, `perf`, `test`, `chore`, `ci`, `build`, `revert`

**Examples**:

```plaintext
feat(duo-chat): add support for custom models

fix(code-suggestions): handle empty prefix correctly

docs: update AGENTS.md with architecture details
```

MR titles follow the same `<type>(<scope>): <subject>` format, for example
`fix(auth): resolve JWT signature validation`. MR titles are linted in CI
(`lint:commit` job runs commitlint against `$CI_MERGE_REQUEST_TITLE`) with the
same rules as commit messages, including a 100-character header limit. The job
removes a draft prefix (`Draft:`, `[Draft]` or `(Draft)`) before it lints the
title, so a failure fails the pipeline on draft MRs as well as ready ones. If
the job log shows commitlint failing on a message that is not one of your
commits, that message is the MR title. Edit the title, then run a new pipeline,
because editing the title does not start one.

### Pre-commit Checklist

Lefthook automatically runs on commit (skipped on `main`), scoped to staged files:

1. **Python files** (`*.py`): `check-mypy`, `check-ruff`, `check-pylint`, `check-codespell`, `check-docformatter`, `check-editorconfig`
1. **GraphQL files** (`*.graphql`): `check-graphql`
1. **YAML files** (`*.yml`, `*.yaml`): `check-yamllint`
1. **Proto files** (`contract/*.proto`): `lint-proto` (buf lint)
1. **Markdown files** (`*.md`): `lint-doc` (vale, markdownlint, lychee)
1. **All other files**: `check-codespell`, `check-editorconfig`
1. **Path-scoped checks**: `check-legacy-roots` when legacy prompt or flow roots change,
   `check-duo-workflow-flow-schema` when flow config or schema sources change, and
   `check-dws-dependencies` when Duo Workflow Service or `ai_gateway` files change. If
   `check-dws-dependencies` fails, stage `.gitlab/ci/dws-dependencies.yml` and commit again.
   `check-dws-dependencies` is a lefthook hook only, with no `make` target of the same name.
   To regenerate `.gitlab/ci/dws-dependencies.yml` before committing, run
   `make duo-workflow-service-dependencies`.
1. **Pre-push**: `lint-commit` validates commit messages with `commitlint` against `main`

`lint-commit` checks every commit since the merge base, not only the ones you
push. If it fails only on commits already on the remote branch that you didn't
author, push with `LEFTHOOK_EXCLUDE=lint-commit git push ...` (other hooks still
run) and report that CI `lint:commit` will keep failing until those commits are
reworded, which rewrites history and needs the author's approval.

**Before committing**:

```shell
# Run auto-formatters
make format

# Run linters
make lint
```

### Pushing

A branch checked out locally (including an existing MR source branch) may have
no upstream tracking ref, so a bare `git push` fails with `fatal: ... has no
upstream branch`. Push with an explicit upstream instead — safe whether or not
the branch already exists on the remote:

```shell
git push --set-upstream origin <branch-name>
```

When working on an existing MR, push to its `source_branch` (find it with
`glab mr view <iid> --output json`). Before reporting the change complete, verify
the intended diff is committed, pushed, and included in the MR's latest commit;
a working-tree diff alone is not enough. Don't guess remote state: check
`git branch -a` or `glab` rather than enabling `push.autoSetupRemote` or
retrying blindly.

Never force push the shared default branch. When a force push is the agreed fix
(for example dropping an out-of-scope commit from your own MR branch after review
feedback):

1. Push without forcing: `git push origin <branch>`. If the remote rejects any push of `<branch>`,
   including the forced push below, stop and report it. Do not fetch or record a new
   `<expected-sha>` to retry.
1. Before any rewrite, record the local head as `<expected-sha>` with `git rev-parse <branch>`
   and push a named backup: `git push origin <branch>:refs/heads/duo-developer-backup/<branch>`.
1. After rewriting, run `git push --force-with-lease=<branch>:<expected-sha> origin <branch>` —
   never plain `--force`. A bare lease fails with `(stale info)` if the remote-tracking ref is
   missing. Don't fetch just to refresh the lease: that can let you overwrite unseen commits.
1. Post a comment on the MR explaining what was rewritten and where the backup is.

### MR Template

Base every MR description on a template in `.gitlab/merge_request_templates/`, using `Default.md`
unless a more specific template fits. Fill in every section unless its HTML comment marks it
optional, and follow the instructions in those comments, including writing each section for humans
first. Some tools don't apply the template when you give them a description, so read the template
file yourself.

**Labels**: `Default.md` applies none (its only quick action is `/assign me`). Add `/label` quick
actions yourself: the owning group's `group::` label (for example `~"group::ai core infra"`) and
exactly one type label: `~"type::bug"`, `~"type::feature"`, or `~"type::maintenance"`.

### Review Process

**Streamlined process** (differs from standard GitLab guidelines):

1. **Reviewers**: All AI Engineering department engineers (no prerequisites)
1. **Maintainers**: Senior+ Backend/Full Stack/ML engineers in AI Engineering
1. **Review flow**: Reviewer → Maintainer (or directly to Maintainer for urgent MRs)
1. **Deployment**: Merged MRs auto-deploy via [Runway](https://handbook.gitlab.com/handbook/engineering/infrastructure/platforms/tools/runway/)

**Required practices**:

- Authors cannot approve their own MRs
- Never merge code you don't understand
- Request second review for: unfamiliar code, complex areas (auth/authz), or when author requests

**Domain expertise**:

- Recommendations: See `Dangerfile`
- Requirements: See `.gitlab/CODEOWNERS`

### CI/CD

Pipelines defined in `.gitlab-ci.yml` and `.gitlab/ci/*.gitlab-ci.yml`:

- **Lint**: Code style, type checking, documentation
- **Test**: Unit tests with coverage, integration tests
- **Build**: Docker images for AI Gateway and Duo Workflow Service
- **Deploy**: Automatic deployment to staging/production via Runway

Merge requests that change only files under `docs/` and `.gitlab/duo/` run a short pipeline without the image builds,
the code tests and the scans. The exception is a doc that a test reads, such as `docs/flow_registry/experimental.md`,
which keeps the full pipeline. See `workflow:rules` in `.gitlab-ci.yml` for the exact paths.

`danger-review` fails merge requests of 1000 or more changed lines unless they carry the
`pipeline::skip-large-diff` label (`danger/large_diff/Dangerfile`). If a change is large but can't be
split (for example deleting a feature and its tests), add the label when you create the MR.

Waiting for a pipeline: `glab ci get` is a point-in-time read — prefer
`glab ci status --wait --branch <branch>` (or poll the API with backoff) over
tight `sleep && glab ci get` loops. A parent pipeline stays `running` while a
`strategy: depend` downstream bridge (e.g. `feature-tests`) runs even when
all its own jobs have finished; check the bridge status before concluding the
pipeline is stuck.

MR pipelines run on the merged result (`refs/merge-requests/<iid>/merge`), not
your pushed commit, so find them via the MR: `glab ci get --merge-request <iid>`
or `glab api projects/:id/merge_requests/<iid>/pipelines`. Looking a pipeline up
by your commit SHA can instead return a `duo_workflow` pipeline
(`refs/workloads/...`) with only a `workload` job.

Validating a branch's CI config with the lint API: `workflow:rules` allow
pipelines only for MRs, schedules, `main`, and stable branches, so a dry run in
the context of a feature branch always fails with `The pipeline did not run`.
A dry run reads `.gitlab-ci.yml` from `content_ref` (default: `main`), but
reads local includes (`.gitlab/ci/*.yml`) from `dry_run_ref`.

```shell
# Static check: reads every file from the branch. Shows syntax errors and all
# jobs, including jobs in .gitlab/ci/*.yml, without rules evaluated.
glab api "projects/39903947/ci/lint?content_ref=<branch>&include_jobs=true"
# Dry run as a main pipeline: rules evaluated, but local includes come from
# main. Use it only for changes to .gitlab-ci.yml itself.
glab api "projects/39903947/ci/lint?content_ref=<branch>&dry_run=true&dry_run_ref=main&include_jobs=true"
```

Don't use `ref=<branch>&dry_run=true`. It reads `.gitlab-ci.yml` from `main`
and local includes from the branch, so it fails when the two differ. To check
rules of jobs in `.gitlab/ci/*.yml`, use the MR pipeline.

## Project-Specific Details

### Prompt Management

New prompts and flows go under `ai/features/<domain>/<feature>/`. The legacy roots
`ai_gateway/prompts/definitions/` and `duo_workflow_service/agent_platform/v1/flows/configs/`
accept new versions of existing features only, and `make check-legacy-roots` rejects new
directories there. Read [`docs/adding_and_moving_features.md`](docs/adding_and_moving_features.md)
before you add or move a prompt or flow.

Prompts are versioned Jinja2 templates. The legacy root uses this layout, and a feature's
`prompts/` directory uses the same layout without the feature level:

```plaintext
prompts/definitions/
├── chat/
│   ├── explain_code/
│   │   ├── base/1.0.0.yml          # Base config
│   │   ├── system/1.0.0.jinja      # System prompt template
│   │   └── user/1.0.0.jinja        # User prompt template
```

**Updating prompts**: Use `scripts/update_prompt_version.sh` to create new versions. It asks
questions, so pipe the answers: `printf 'y\n' | scripts/update_prompt_version.sh -v minor -d . <prompt_id>`.
When the prompt has more than one version directory, such as `base/` and `amazon_q/`, the script
first lists them, sorted by path, and asks which one to update. Pipe that number before the `y`. For example, `base/`
is 2 after `amazon_q/` (`printf '2\ny\n'`) but 1 before `claude/`.
It copies only the latest `.yml` of the selected directory, which still includes the old `.jinja` files. Copy the
templates you change to the new version and point the include in each copied `.yml` at them.

**Duo Developer**: Before changing the Duo Developer flow
(`ai/features/code/developer/config/`) or its shared
system prompt (`ai/features/code/developer/prompts/common/`), read and follow
[`ai/features/code/developer/config/PRINCIPLES.md`](ai/features/code/developer/config/PRINCIPLES.md).

### Flow Registry

The Flow Registry (`duo_workflow_service/agent_platform/`) is a public API of AI
Gateway. Before changing anything under it, read and follow
[`docs/flow_registry/contribution_guidelines.md`](docs/flow_registry/contribution_guidelines.md).
Most critical rules:

- **`v1` is stable**: all changes must be backwards compatible. Don't rename
  components, remove or rename parameters, change parameter types
  incompatibly, or add required parameters. Build new components in
  `experimental/` first.
- **No direct state access**: components and routers read and write state only
  through `IOKey` and `IOKeyTemplate`. Put dynamic data under `context`.
- **Declare outputs**: list every state path a component mutates in `_outputs`,
  using `IOKeyTemplate` for component-scoped paths.
- **Integration-style tests**: attach the component to a real `StateGraph`,
  then compile and invoke it. Mock node classes and external dependencies,
  not the graph.
- **Documentation in the same MR**: update the version page (for example
  `docs/flow_registry/v1.md`) when a component, parameter, or constraint changes.

### Model Selection

Model configuration in `ai_gateway/model_selection/models.yml`:

- Defines available models per feature and deployment type
- Unit primitives in `unit_primitives.yml`
- Validate with: `poetry run validate-model-selection-config`
- **Effort levels on a new model**: check the provider's effort control on the API path the gateway calls (Bedrock
  Converse and the OpenAI-compatible API can differ), declare the accepted levels in `effort_levels`, and test the
  model picker with the `duo_chat_effort_selection` feature flag on. A model with no levels shows "This model has a
  single effort level."

### Deployment Environments

- **Production**: `https://cloud.gitlab.com/ai` (via Cloudflare) → `https://ai-gateway.runway.gitlab.net`
- **Staging**: Automatic deployment on merge to `main`
- **Monitoring**: [Service overview dashboard](https://dashboards.gitlab.net/d/ai-gateway-main/ai-gateway-overview)

### Internal Events

Track events using GitLab Internal Events:

- Event definitions: `config/events/*.yml`
- Client: `lib/internal_events/client.py`
- Enum: `lib/internal_events/event_enum.py`

### Security

- **Authentication**: JWT-based (Cloud Connector), bypass options for local dev
- **Prompt security**: Tools in `duo_workflow_service/security/` validate and sanitize prompts

### Troubleshooting

```shell
# Mock model responses (no LLM calls)
AIGW_MOCK_MODEL_RESPONSES=true poetry run ai_gateway

# Enable debug logging
AIGW_LOGGING__LEVEL=debug poetry run ai_gateway

# Troubleshoot self-hosted installation
poetry run troubleshoot

# Check Poetry dependency conflicts
poetry sync --with test,lint
```

### Documentation

- **API docs**: `docs/api.md`
- **Architecture**: `docs/duo_workflow_service.md`, [Blueprint](https://docs.gitlab.com/ee/architecture/blueprints/duo_workflow/)
- **Testing**: `docs/tests.md`
- **Authentication**: `docs/auth.md`
- **Monitoring**: `docs/duo_workflow_service_monitoring.md` (Prometheus metrics), `docs/operations.md`
- **Workflows**: `docs/workflows/*.md`
- **Markdown linting**: Uses `markdownlint-cli2` with config in `.markdownlint-cli2.yaml`
