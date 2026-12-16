ROOT_DIR := $(shell pwd)
AI_GATEWAY_DIR := ${ROOT_DIR}/ai_gateway
DUO_WORKFLOW_SERVICE_DIR := ${ROOT_DIR}/duo_workflow_service
DOC_DIR := ${ROOT_DIR}/docs
LIB_DIR := ${ROOT_DIR}/lib
LINTS_DIR := ${ROOT_DIR}/lints
SCRIPTS_DIR := ${ROOT_DIR}/scripts
TESTS_DIR := ${ROOT_DIR}/tests
INTEGRATION_TESTS_DIR := ${ROOT_DIR}/integration_tests
LITELLM_PARAM_TESTS_DIR := ${ROOT_DIR}/litellm_param_tests

PYTEST_SLOWEST_TESTS_COUNT ?= 10
# mypy worker processes; 0 type-checks in-process (for sandboxes that block sockets).
MYPY_NUM_WORKERS ?= auto

LINT_WORKING_DIR ?= ${AI_GATEWAY_DIR} \
	ai \
	conftest.py \
	${DUO_WORKFLOW_SERVICE_DIR} \
	${LIB_DIR} \
	${LINTS_DIR} \
	${SCRIPTS_DIR} \
	${TESTS_DIR} \
	${INTEGRATION_TESTS_DIR} \
	${LITELLM_PARAM_TESTS_DIR}

EDITORCONFIG_LINT_WORKING_DIR ?=
CODESPELL_LINT_WORKING_DIR ?=
YAMLLINT_WORKING_DIR ?= .
COMPOSE_FILES := -f docker-compose.dev.yaml
ifneq (,$(wildcard docker-compose.override.yaml))
COMPOSE_FILES += -f docker-compose.override.yaml
endif
COMPOSE := docker-compose $(COMPOSE_FILES)
ifeq (, $(shell command -v $(COMPOSE) 2> /dev/null))
COMPOSE := docker compose $(COMPOSE_FILES)
endif
TEST_PATH_ARG ?=

# grpc

PROTOC_VERSION := 27.3
PROTOC_GEN_GO_VERSION := v1.35.1
PROTOC_GEN_GO_GRPC_VERSION := v1.5.1

UNAME_S := $(shell uname -s)
ifeq ($(UNAME_S),Linux)
	OS := linux
else ifeq ($(UNAME_S),Darwin)
	OS := osx
else
	$(error Unsupported operating system: $(UNAME_S))
endif

UNAME_M := $(shell uname -m)
ifeq ($(UNAME_M),x86_64)
	ARCH := x86_64
else ifeq ($(UNAME_M),arm64) # macOS aarch64
	ARCH := aarch_64
else ifeq ($(UNAME_M),aarch64) # linux aarch64
	ARCH := aarch_64
else
	$(error Unsupported architecture: $(UNAME_M))
endif

.PHONY: gen-proto
gen-proto: gen-proto-python gen-proto-go gen-proto-ruby gen-proto-node

.PHONY: gen-proto-python
gen-proto-python: install-test-deps
	poetry run python -m grpc_tools.protoc \
		-I ./ \
		--python_out=./ \
		--pyi_out=./ \
		--grpc_python_out=./ \
		./contract/contract.proto

.PHONY: gen-proto-ruby
gen-proto-ruby:
	(cd clients/ruby; bundle install)
	BUNDLE_GEMFILE=clients/ruby/Gemfile bundle exec grpc_tools_ruby_protoc -I contract --ruby_out=clients/ruby/lib/proto --grpc_out=clients/ruby/lib/proto contract/contract.proto
	sed -i.bak "s/require 'contract_pb'/require_relative 'contract_pb'/" clients/ruby/lib/proto/contract_services_pb.rb
	rm clients/ruby/lib/proto/contract_services_pb.rb.bak

.PHONY: gen-proto-go
gen-proto-go: gen-proto-go-install bin/protoc
	bin/protoc -I tmp/protoc-${PROTOC_VERSION}/include -I ./ \
		--go_out=clients/gopb --go_opt=paths=source_relative \
		--go-grpc_out=clients/gopb --go-grpc_opt=paths=source_relative \
		./contract/contract.proto

.PHONY: gen-proto-go-install
gen-proto-go-install:
	go install google.golang.org/protobuf/cmd/protoc-gen-go@$(PROTOC_GEN_GO_VERSION)
	go install google.golang.org/grpc/cmd/protoc-gen-go-grpc@$(PROTOC_GEN_GO_GRPC_VERSION)

.PHONY: gen-proto-node
gen-proto-node: bin/protoc
	(cd clients/node; npm install)
	(cd clients/node; npm run before_generate)
	bin/protoc --plugin=protoc-gen-ts_proto=./clients/node/node_modules/.bin/protoc-gen-ts_proto \
		-I tmp/protoc-${PROTOC_VERSION}/include \
		--proto_path=./contract \
		--ts_proto_out=clients/node/src/grpc \
		--ts_proto_opt=env=node,useAbortSignal=true,esModuleInterop=true,outputServices=grpc-js,snakeToCamel=false \
		./contract/contract.proto
		@echo "Building Node client after generating proto files..."
		@(cd clients/node; npx tsc)
		@(cd clients/node; npm run after_generate)

tmp/protoc-${PROTOC_VERSION}/bin/protoc:
	$(eval URL := https://github.com/protocolbuffers/protobuf/releases/download/v$(PROTOC_VERSION)/protoc-$(PROTOC_VERSION)-$(OS)-$(ARCH).zip)
	$(eval ZIP := tmp/protoc-$(PROTOC_VERSION)-$(OS)-$(ARCH).zip)
	@if command -v wget >/dev/null 2>&1; then \
		wget $(URL) -O $(ZIP); \
		elif command -v curl >/dev/null 2>&1; then \
		curl -L $(URL) -o $(ZIP); \
		else \
		echo "Error: Neither wget nor curl found"; exit 1; \
		fi

	unzip $(ZIP) "bin/protoc" "include/*" -d tmp/protoc-${PROTOC_VERSION}

bin/protoc: tmp/protoc-${PROTOC_VERSION}/bin/protoc
	cp tmp/protoc-${PROTOC_VERSION}/bin/protoc bin/protoc


.PHONY: lint-proto
lint-proto:
	@echo "Running buf lint check..."
	@BUF_CACHE_DIR="$${BUF_CACHE_DIR:-$(CURDIR)/.cache/buf}" buf lint contract/

.PHONY: clean-proto
clean-proto:
	@echo "Cleaning protoc installation and generated files..."
	@rm -rf tmp/protoc-*
	@rm -f bin/protoc
	@echo "Protoc installation cleaned. Run 'make gen-proto' to regenerate."

.PHONY: develop-local
develop-local:
	$(COMPOSE) up --build --remove-orphans

.PHONY: test-local
test-local:
	$(COMPOSE) run -v "$(ROOT_DIR):/app" api bash -c 'poetry install --with test && poetry run pytest $(TEST_PATH_ARG)'

.PHONY: lint-local
lint-local:
	$(COMPOSE) run -v "$(ROOT_DIR):/app" api bash -c 'poetry install --with lint && poetry run ruff check ai_gateway'

.PHONY: clean
clean:
	$(COMPOSE) rm -s -v -f

.PHONY: install-lint-deps
install-lint-deps:
	@echo "Installing lint dependencies..."
	@test "$$CI" = "true" -a -d .venv || poetry install --with lint,test # Install all relevant dependencies so pylint has access to them

.PHONY: codespell
codespell: install-lint-deps
	@echo "Running codespell fix..."
	@poetry run codespell -w

.PHONY: ruff-format
ruff-format: install-lint-deps
	@echo "Running ruff format..."
	@poetry run ruff format ${LINT_WORKING_DIR}

.PHONY: ruff-fix
ruff-fix: install-lint-deps
	@echo "Running ruff check --fix..."
	@poetry run ruff check --fix ${LINT_WORKING_DIR}

.PHONY: docformatter
docformatter: install-lint-deps
	@echo "Running docformatter format..."
	@# docformatter exits 3 when it rewrote files; only other codes are failures.
	@poetry run docformatter -i -r ${LINT_WORKING_DIR} || [ $$? -eq 3 ]

.PHONY: check-model-selection
check-model-selection:
	@test "$$CI" = "true" -a -d .venv || poetry install
	@poetry run validate-model-selection-config

.PHONY: check-pricing-multipliers
check-pricing-multipliers:
	@echo "Verifying pricing multipliers sync with CustomersDot..."
	@test "$$CI" = "true" -a -d .venv || poetry install
	@poetry run verify-pricing-multipliers

.PHONY: format
# Run every formatter with --keep-going, so that an error that ruff can't fix
# does not stop docformatter. The target still fails at the end.
format:
	@$(MAKE) --no-print-directory --keep-going codespell ruff-format ruff-fix docformatter

# The lint targets run every check with --keep-going and fail at the end, so one
# run reports all failures, not only the first one.
.PHONY: lint
lint:
	@$(MAKE) --no-print-directory --keep-going lint-code lint-doc

LINT_CODE_CHECKS := check-ruff check-pylint check-mypy check-codespell check-docformatter check-editorconfig check-yamllint check-graphql lint-proto

.PHONY: lint-code
lint-code:
	@$(MAKE) --no-print-directory --keep-going $(LINT_CODE_CHECKS)

.PHONY: lint-commit
lint-commit:
	@npm install
	@git fetch origin main 2>/dev/null || true
	@npx commitlint --from=$$(git merge-base origin/main HEAD 2>/dev/null || git rev-parse --verify --quiet origin/main || git rev-parse --verify --quiet main) --git-log-args='--first-parent --no-merges' --help-url

.PHONY: check-ruff
check-ruff: install-lint-deps
	@echo "Running ruff linter and formatter check..."
	@poetry run ruff format --check ${LINT_WORKING_DIR}
	@poetry run ruff check ${LINT_WORKING_DIR}

.PHONY: check-pylint
check-pylint: install-lint-deps
	@echo "Running custom pylint checkers (W5001-W5003, W9002, W9003)..."
	@poetry run pylint ${LINT_WORKING_DIR} --ignore=vendor --disable=all --enable=W5001,W5002,W5003,W9002,W9003

.PHONY: check-mypy
check-mypy: install-lint-deps
	@echo "Running mypy check..."
	@poetry run mypy -n ${MYPY_NUM_WORKERS} ${LINT_WORKING_DIR} --exclude "scripts/vendor/*"

.PHONY: check-codespell
check-codespell: install-lint-deps
	@echo "Running codespell check..."
	@poetry run codespell ${CODESPELL_LINT_WORKING_DIR}

.PHONY: check-docformatter
check-docformatter: install-lint-deps
	@echo "Running docformatter check..."
	@poetry run docformatter -c -r ${LINT_WORKING_DIR}

.PHONY: check-editorconfig
check-editorconfig: install-lint-deps
	@echo "Running editorconfig check..."
	@poetry run ec ${EDITORCONFIG_LINT_WORKING_DIR}

.PHONY: check-yamllint
check-yamllint: install-lint-deps
	@echo "Running yamllint check..."
	@poetry run yamllint --strict ${YAMLLINT_WORKING_DIR}

.PHONY: check-graphql
check-graphql:
	@echo "Running GraphQL validation..."
	@poetry run python scripts/validate_graphql.py

# Git ref whose allowlist is the baseline; additions since it fail. Empty skips that check.
LEGACY_ROOTS_BASE ?=
.PHONY: check-legacy-roots
check-legacy-roots:
	@poetry run python scripts/check_legacy_roots.py $(if $(LEGACY_ROOTS_BASE),--base $(LEGACY_ROOTS_BASE))

# Git ref whose served include names are the baseline; a name it served must still resolve.
INCLUDE_NAMES_BASE ?=
.PHONY: check-include-names
check-include-names:
	@poetry run python -m scripts.check_include_names $(if $(INCLUDE_NAMES_BASE),--base $(INCLUDE_NAMES_BASE))

# Needs GITLAB_API_TOKEN, a token with the read_api scope. Set GITLAB_MCP_URL to check another instance than gitlab.com.
GITLAB_MCP_URL ?=
.PHONY: check-gitlab-mcp-tool-names
check-gitlab-mcp-tool-names:
	@poetry run python -m scripts.check_gitlab_mcp_tool_names $(if $(GITLAB_MCP_URL),--gitlab-url $(GITLAB_MCP_URL))

.PHONY: install-test-deps
install-test-deps:
	@echo "Installing test dependencies..."
	@test "$$CI" = "true" -a -d .venv || poetry install --with test

.PHONY: test
test: install-test-deps
	@echo "Running tests..."
	@poetry run pytest -n auto --durations=${PYTEST_SLOWEST_TESTS_COUNT}

.PHONY: test-watch
test-watch: install-test-deps
	@echo "Running tests in watch mode..."
	@poetry run ptw . -n auto

.PHONY: test-coverage
test-coverage: install-test-deps
	@echo "Running tests with coverage..."
	@poetry run pytest --cov --cov-report term --cov-report html -n auto --durations=${PYTEST_SLOWEST_TESTS_COUNT}

.PHONY: test-coverage-ci
test-coverage-ci: install-test-deps
	@echo "Running tests with coverage on CI..."
	@poetry run pytest --cov --cov-report term --cov-report xml:.test-reports/coverage.xml --junitxml=".test-reports/tests.xml" -n auto --durations=${PYTEST_SLOWEST_TESTS_COUNT}

UNDERCOVERAGE_COMPARE_BRANCH ?= origin/main
UNDERCOVERAGE_DIFF_RANGE_NOTATION ?= ...

.PHONY: test-undercoverage
test-undercoverage: install-test-deps
	@echo "Checking test coverage of changed lines..."
	@poetry run diff-cover .test-reports/coverage.xml --compare-branch=$(UNDERCOVERAGE_COMPARE_BRANCH) --diff-range-notation=$(UNDERCOVERAGE_DIFF_RANGE_NOTATION) --show-uncovered --fail-under=100

.PHONY: test-litellm-params
# Checks that litellm accepts the parameters our code sends for every litellm entry in models.yml. It runs litellm's real
# code against a fake HTTP transport, so it needs no credentials and no network. See docs/litellm_param_tests.md.
# LITELLM_LOCAL_MODEL_COST_MAP must be set before pytest starts: litellm reads it when it is imported.
test-litellm-params: install-test-deps
	@LITELLM_LOCAL_MODEL_COST_MAP=True poetry run pytest litellm_param_tests/ -p no:cacheprovider -v --tb=short

.PHONY: test-integration
# `integration_tests/` drives a deployed AI Gateway over HTTP. The Duo Workflow Service tests in
# `integration_tests/duo_workflow_service/` instead run a gRPC server in-process, reusing fixtures from
# `tests/` via their conftest. `integration_tests/` is outside pytest's `testpaths`, so `make test` skips them.
# There are only a few tests, so they run in one process. Each xdist worker imports the app again, which
# takes longer than the tests.
test-integration: install-test-deps
	@echo "Running integration tests..."
	@poetry run pytest integration_tests/

.PHONY: test-agents
# --dist loadgroup keeps tests that score the same cached LLM response on one
# worker; tests without an xdist group are distributed as they were before.
test-agents: install-test-deps
	@echo "Running agent tests..."
	@poetry run pytest agent_tests/$(AGENT_TEST_DIR) -n 4 --dist loadgroup -v --tb=short --reruns 2 --reruns-delay 5 \
		--junitxml=".test-reports/agent-tests.xml" \
		$(if $(EXECUTION_MODEL),--execution-model=$(EXECUTION_MODEL)) \
		$(if $(VALIDATION_MODEL),--validation-model=$(VALIDATION_MODEL))

.PHONY: lint-doc
lint-doc:
	@$(MAKE) --no-print-directory --keep-going vale markdownlint lychee

.PHONY: vale
vale:
	@echo "Running vale..."
	@vale --minAlertLevel error clients/*/*.md docs *.md

.PHONY: markdownlint
markdownlint:
	@echo "Running markdownlint..."
	@markdownlint-cli2 "clients/*/*.md" "docs/**/*.md" *.md

.PHONY: lychee
lychee:
	@echo "Running lychee..."
	@lychee --offline --include-fragments --root-dir . --exclude-path "node_modules" "**/*.md"

.PHONY: ingest
ingest:
	@echo "Running data ingestion and refreshing for search APIs..."
	@$(ROOT_DIR)/scripts/ingest/gitlab-docs/run.sh

.PHONY: duo-workflow-docs
duo-workflow-docs:
	@echo "Generating Duo Workflow Service graph documentation..."
	@test "$$CI" = "true" -a -d .venv || poetry install
	@poetry run python scripts/generate_graph_docs.py ${DOC_DIR}/duo_workflow_service_graphs.md

.PHONY: duo-workflow-flow-schema
duo-workflow-flow-schema:
	@echo "Generating Duo Agent Platform flow config JSON Schema..."
	@test "$$CI" = "true" -a -d .venv || poetry install
	@poetry run python -m duo_workflow_service.schemas.v1.flow_config_schema

.PHONY: check-duo-workflow-flow-schema
check-duo-workflow-flow-schema: duo-workflow-flow-schema
	@echo "Checking Duo Agent Platform flow config JSON Schema is up to date..."
	@git diff --exit-code -- duo_workflow_service/schemas/v1/flow_config.schema.json

.PHONY: duo-workflow-service-reload
duo-workflow-service-reload:
	poetry run watchmedo auto-restart \
		--directory=./ai/apps/dws \
		--directory=./duo_workflow_service \
		--pattern="*.py" \
		--recursive -- duo-workflow-service

.PHONY: duo-workflow-service-dependencies
duo-workflow-service-dependencies:
	@echo "Generating Duo Workflow Service dependencies for CI configuration..."
	@test "$$CI" = "true" -a -d .venv || poetry install
	@poetry run python scripts/generate_dws_change_patterns.py

.PHONY: duo-workflow-service-memray
duo-workflow-service-memray: install-test-deps
	poetry run memray run -c "from duo_workflow_service.server import run_app; run_app()"
