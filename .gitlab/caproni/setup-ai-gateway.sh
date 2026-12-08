#!/usr/bin/env bash

# setup-ai-gateway.sh - Installs dependencies and configures GitLab to use the
# local AI Gateway.
#
# Runs as the `edit_mode_start` lifecycle hook of the ai-gateway repository
# (see caproni-project.yaml at the repo root). Ported from the deprecated
# caproni-demo project (monolith-edit-mode/scripts/setup.sh).
#
# Prerequisites:
#   - `caproni up` has completed
#   - Model access, one of:
#     - Google Application Default Credentials for Anthropic on Vertex AI
#       (`gcloud auth application-default login`), the default
#     - ANTHROPIC_API_KEY set (only needed on first run)
#
# Usage:
#   ./.gitlab/caproni/setup-ai-gateway.sh

set -euo pipefail

# ANSI color codes for output formatting.
RED='\033[0;31m'
YELLOW='\033[1;33m'
GREEN='\033[0;32m'
NC='\033[0m'

error()   { echo >&2 -e "${RED}ERROR: ${1-}${NC}"; }
warn()    { echo >&2 -e "${YELLOW}WARNING: ${1-}${NC}"; }
success() { echo >&2 -e "${GREEN}${1-}${NC}"; }

# Namespace where GitLab is deployed. Override with GITLAB_NS=<ns> if needed.
GITLAB_NS="${GITLAB_NS:-gitlab}"

# In-cluster AI Gateway URL. gitlab:duo:setup requires AI_GATEWAY_URL and
# writes it to ApplicationSetting#ai_gateway_url; the Rails processes reach
# it via cluster DNS (locally through mirrord's outgoing network).
AI_GATEWAY_URL="${AI_GATEWAY_URL:-http://ai-gateway.ai-gateway.svc.cluster.local}"

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

# ---------------------------------------------------------------------------
# Install dependencies.
# ---------------------------------------------------------------------------

echo ""
echo "==> Installing dependencies..."

AI_GATEWAY_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"
REPOS_DIR="$(cd "$AI_GATEWAY_DIR/.." && pwd)"
cd "$AI_GATEWAY_DIR"

if [ ! -f .env ]; then
  cp example.env .env
fi

override_env() {
  local key="$1" value="$2"
  awk -v k="$key" -v v="$value" 'BEGIN{FS=OFS="="} $1==k {$0=k"="v} 1' .env > .env.tmp && mv .env.tmp .env
}

# These URLs are consumed by ai-gateway and duo-workflow-service, both of which
# run under mirrord in edit mode: DNS and outgoing TCP resolve in the ai-gateway
# pod's network, not the host's. In there the hostname must reach the cluster
# ingress on its in-cluster port, which is 80 regardless of what host port the
# k3d loadbalancer is published on. Keep them portless.
gitlab_host="${CAPRONI_PRIMARY_HOSTNAME:-gitlab.caproni.test}"
gitlab_base_url="http://${gitlab_host}"

override_env AIGW_GITLAB_URL                    "$gitlab_base_url/"
override_env AIGW_GITLAB_API_URL                "${gitlab_base_url}/api/v4/"
override_env DUO_WORKFLOW_AUTH__ENABLED         true
override_env DUO_WORKFLOW_AUTH__OIDC_GITLAB_URL "$gitlab_base_url"

if [[ -n "${ANTHROPIC_API_KEY:-}" ]]; then
  # Undo the keyless path's commented-out placeholder so override_env finds it.
  sed 's|^# ANTHROPIC_API_KEY=<API_KEY>$|ANTHROPIC_API_KEY=<API_KEY>|' .env >.env.tmp && mv .env.tmp .env
  override_env ANTHROPIC_API_KEY "$ANTHROPIC_API_KEY"
fi

# Without an Anthropic key, use the default keyless path: Anthropic models on
# Vertex AI, authenticated with Google Application Default Credentials.
adc_file="${GOOGLE_APPLICATION_CREDENTIALS:-$HOME/.config/gcloud/application_default_credentials.json}"
use_vertex=false
if [[ -z "${ANTHROPIC_API_KEY:-}" && -f "$adc_file" ]]; then
  use_vertex=true
  # The example.env placeholder would otherwise be sent as a real key.
  sed 's|^ANTHROPIC_API_KEY=<API_KEY>$|# ANTHROPIC_API_KEY=<API_KEY>|' .env >.env.tmp && mv .env.tmp .env
fi

# mirrord hides ~/.config/gcloud from the edit-mode processes, so
# caproni-project.yaml points GOOGLE_APPLICATION_CREDENTIALS at this symlink.
if [[ -f "$adc_file" ]]; then
  mkdir -p .caproni
  ln -sfn "$adc_file" .caproni/gcloud-adc.json
fi

echo "BASE URL: $gitlab_base_url"

if ! command -v mise >/dev/null 2>&1; then
  error "mise is not installed. Please install mise first: https://mise.jdx.dev/getting-started.html"
  exit 1
fi

mise install
mise exec -- poetry install

success "  ✓ Dependencies installed."

# ---------------------------------------------------------------------------
# Most features default to Vertex/Fireworks/Bedrock models. With an Anthropic
# key instead of Vertex access, remap them to Anthropic. Edit .env if needed.
# ---------------------------------------------------------------------------

if [[ "$use_vertex" == true ]]; then
  echo ""
  if grep -qE "^#* *AIGW_MODEL_SELECTION__DEFAULT_MODELS='\{\}'" .env; then
    success "==> Using the default Vertex AI models with Google ADC ($adc_file)."
  else
    warn "Using Google ADC ($adc_file), but .env sets AIGW_MODEL_SELECTION__DEFAULT_MODELS, so those models apply instead of the Vertex defaults."
  fi
elif grep -qE "^#* *AIGW_MODEL_SELECTION__DEFAULT_MODELS='\{\}'" .env; then
  echo ""
  echo "==> Switching default models to Anthropic..."

  default_models=$(mise exec -- poetry run python "$SCRIPT_DIR/models-override.py")
  if [[ -n "$default_models" && "$default_models" != "{}" ]]; then
    sed "s|^#* *AIGW_MODEL_SELECTION__DEFAULT_MODELS='{}'|AIGW_MODEL_SELECTION__DEFAULT_MODELS='${default_models}'|" \
      .env >.env.tmp && mv .env.tmp .env
    success "  ✓ Default models set to Anthropic."
  fi
fi

# ---------------------------------------------------------------------------
# Create the Anthropic API key secret if it doesn't already exist.
# ---------------------------------------------------------------------------

echo ""
echo "==> Checking Anthropic API key secret..."

caproni kubectl create namespace ai-gateway 2>/dev/null || true

if caproni kubectl get secret anthropic-api-key --namespace ai-gateway &>/dev/null; then
  success "  ✓ Secret anthropic-api-key already exists – skipping."
elif [[ "$use_vertex" == true ]]; then
  success "  ✓ No ANTHROPIC_API_KEY set – using Vertex AI, no secret needed."
else
  if [[ -z "${ANTHROPIC_API_KEY:-}" ]]; then
    error "No model access: ANTHROPIC_API_KEY is not set and no Google ADC was found."
    error "Run 'gcloud auth application-default login' to use Vertex AI (the default),"
    error "or export ANTHROPIC_API_KEY, then re-run 'caproni run'."
    exit 1
  fi
  caproni kubectl create secret generic anthropic-api-key \
    --namespace ai-gateway \
    --from-literal=ANTHROPIC_API_KEY="$ANTHROPIC_API_KEY"
  success "  ✓ Created secret anthropic-api-key."
fi

# ---------------------------------------------------------------------------
# Skip the (slow) GitLab Duo seeding when it has already completed.
#
# Everything below boots Rails several times via mirrord (~5+ minutes), which
# makes every `caproni run` restart painful. The steps are idempotent, so a
# marker file is enough. Delete it or set CAPRONI_DUO_SETUP_FORCE=1 to re-run
# (needed after recreating the cluster/database).
# ---------------------------------------------------------------------------

DUO_SETUP_MARKER="$AI_GATEWAY_DIR/.caproni-duo-setup-complete"

if [[ -f "$DUO_SETUP_MARKER" && "${CAPRONI_DUO_SETUP_FORCE:-0}" != "1" ]]; then
  echo ""
  success "==> GitLab Duo already seeded – skipping (marker: $DUO_SETUP_MARKER)."
  success "    Set CAPRONI_DUO_SETUP_FORCE=1 (or delete the marker) to re-run, e.g. after recreating the cluster."
  exit 0
fi

# ---------------------------------------------------------------------------
# Sign in to 1Password before the slow steps below.
#
# The EE license step (gitlab's activate-license.sh) signs in with stdin
# closed, so it can only show the 1Password app's approval prompt. Minutes
# into the run nobody is watching, the prompt times out, and the run stops.
# Prompting here instead lets that step reuse this terminal's authorization.
# ---------------------------------------------------------------------------

ONEPASSWORD_ACCOUNT="gitlab.1password.com" # Same account as activate-license.sh.

if command -v op >/dev/null 2>&1 && ! op whoami --account "$ONEPASSWORD_ACCOUNT" </dev/null &>/dev/null; then
  echo ""
  echo "==> Signing in to 1Password for the EE license – approve the prompt in the 1Password app..."
  # The app holds the authorization, so nothing is exported to the steps below.
  if op signin --account "$ONEPASSWORD_ACCOUNT" </dev/null >/dev/null; then
    success "  ✓ Signed in to 1Password."
  else
    warn "1Password sign-in failed. Turn on CLI integration in the 1Password app (Settings > Developer), then run"
    warn "'op signin --account $ONEPASSWORD_ACCOUNT' and re-run 'caproni run', or activate the license manually later."
  fi
fi

# ---------------------------------------------------------------------------
# Locate a running toolbox pod.
# ---------------------------------------------------------------------------

echo ""
echo "==> Waiting for GitLab toolbox to be ready..."

caproni kubectl wait pod -n "$GITLAB_NS" -l app=toolbox \
  --for=condition=ready --timeout=240s

TOOLBOX_POD=$(caproni kubectl get pod -n "$GITLAB_NS" -l app=toolbox \
  -o jsonpath='{.items[0].metadata.name}')

success "  ✓ Found pod: $TOOLBOX_POD"

GITLAB_DIR="$(cd "$REPOS_DIR/gitlab" && pwd)"

# ---------------------------------------------------------------------------
# Run one of gitlab's caproni scripts with gitlab's own toolchain on PATH.
#
# Those scripts assume an activated mise shell: db_migrate.sh parses
# config/database.yml with bare `ruby`. Caproni's hook environment has mise on
# PATH but not activated, so `ruby` resolves to nothing. Resolving through the
# monolith's .tool-versions also covers any other host-side tool those scripts
# reach for later.
# ---------------------------------------------------------------------------

gitlab_script() {
  (cd "$GITLAB_DIR" && mise trust --quiet && RAILS_ENV=development mise exec -- "./.gitlab/caproni/$1")
}

# ---------------------------------------------------------------------------
# Ensure the GitLab repo's cluster-config sync has run first.
#
# caproni processes repository hooks in alphabetical order, so this
# (ai-gateway) hook fires BEFORE gitlab's own edit_mode_start hooks. The
# Rails steps below need config/database.yml etc., which gitlab's
# .gitlab/caproni/setup.sh copies from the cluster.
#
# Always run it, even when config/database.yml already exists: a copy left
# over from a previous cluster carries that cluster's database credentials,
# and every Rails step below would then fail password authentication. The
# script is idempotent — it re-runs harmlessly when gitlab's own hook fires
# later in the same `caproni run` — and this block is only reached when Duo
# seeding is not skipped, so the extra sync is cheap by comparison.
# ---------------------------------------------------------------------------

echo ""
echo "==> Syncing GitLab config from the cluster (gitlab's .gitlab/caproni/setup.sh)..."
gitlab_script setup.sh

# The Rails steps below also need the local checkout's migrations applied:
# the development database is cloned from the chart's stable release, while
# the local checkout is usually newer (e.g. ApplicationSetting validators
# referencing columns added by pending migrations raise NoMethodError).
# db_migrate.sh is idempotent and skips quickly when nothing is pending.

echo ""
echo "==> Ensuring database migrations are up to date..."
gitlab_script db_migrate.sh

run_rake() {
  (cd "$GITLAB_DIR" && mise trust --quiet && RAILS_ENV=development AI_GATEWAY_URL="$AI_GATEWAY_URL" mise exec -- \
    mirrord exec \
      --target "pod/$TOOLBOX_POD/container/toolbox" \
      --target-namespace "$GITLAB_NS" \
      --config-file ".gitlab/caproni/.mirrord/exec.json" \
      -- bundle exec rake "$1")
}

rails_runner() {
  (cd "$GITLAB_DIR" && mise trust --quiet && RAILS_ENV=development mise exec -- \
    mirrord exec \
      --target "pod/$TOOLBOX_POD/container/toolbox" \
      --target-namespace "$GITLAB_NS" \
      --config-file ".gitlab/caproni/.mirrord/exec.json" \
      -- bundle exec rails runner -)
}

# ---------------------------------------------------------------------------
# Configure GitLab Duo.
# ---------------------------------------------------------------------------

echo ""
echo "==> Configuring GitLab Duo..."

rails_runner <<'RUBY'
::ApplicationSetting.current_without_cache.update!(
  self_hosted_duo_agent_platform_service_secure: false,
  duo_agent_platform_service_url: 'ai-gateway.ai-gateway.svc.cluster.local:50052',
  instance_level_ai_beta_features_enabled: true,
  duo_features_enabled: true,
  outbound_local_requests_allowlist_raw: 'ai-gateway.ai-gateway.svc.cluster.local'
)
RUBY

success "  ✓ GitLab Duo configured."

# ---------------------------------------------------------------------------
# Activate the EE license, which gitlab:duo:setup needs.
# ---------------------------------------------------------------------------

echo ""
echo "==> Activating EE license..."

# activate-license.sh never exits non-zero (skips are deliberate no-ops so it
# can't block `caproni run`), so detect success from its output markers and
# fall back to checking License.current directly. gitlab:duo:setup below
# hard-fails with an opaque 'No license found' otherwise, so fail fast here
# with actionable instructions instead.
license_output=$(CAPRONI_ACTIVATE_LICENSE=1 "$GITLAB_DIR/.gitlab/caproni/activate-license.sh" 2>&1) || true
echo "$license_output"

if ! echo "$license_output" | grep -qE "ALREADY_ACTIVE|SUCCESS"; then
  echo ""
  echo "==> License activation skipped or failed – verifying a license is active..."
  if ! rails_runner <<'RUBY' | grep -q "LICENSE_PRESENT"
puts(License.current ? "LICENSE_PRESENT" : "LICENSE_MISSING")
RUBY
  then
    error "No active EE license found — gitlab:duo:setup requires an EE Ultimate license."
    error "Run 'op signin' and re-run 'caproni run', or activate manually at:"
    error "  ${gitlab_base_url}/admin/subscription"
    exit 1
  fi
  success "  ✓ License already active."
fi

# ---------------------------------------------------------------------------
# Run gitlab:duo:setup.
# ---------------------------------------------------------------------------

echo ""
echo "==> Running gitlab:duo:setup..."
run_rake "gitlab:duo:setup"

success "  ✓ gitlab-duo/test created, feature flags enabled."

# ---------------------------------------------------------------------------
# Run gitlab:duo:onboard_dap.
# ---------------------------------------------------------------------------

echo ""
echo "==> Running gitlab:duo:onboard_dap..."
run_rake "gitlab:duo:onboard_dap"

success "  ✓ Duo Agent Platform onboarded."

# ---------------------------------------------------------------------------
# Disable use_mock_dot_api_for_usage_quota so credit checks use the real
# CustomerDot instead of the mock server (localhost:4567) we don't run.
# ---------------------------------------------------------------------------

echo ""
echo "==> Disabling use_mock_dot_api_for_usage_quota..."
rails_runner <<'RUBY'
Feature.disable(:use_mock_dot_api_for_usage_quota)
puts "use_mock_dot_api_for_usage_quota enabled? #{Feature.enabled?(:use_mock_dot_api_for_usage_quota, :instance)}"
RUBY
success "  ✓ Usage-quota mock disabled (uses real CustomerDot)."

# ---------------------------------------------------------------------------
# Seed AI catalog items and ItemConsumers.
# ---------------------------------------------------------------------------

echo ""
echo "==> Seeding AI catalog items and ItemConsumers..."

rails_runner <<'RUBY'
org = Organizations::Organization.find_by_id(1)
::Ai::Catalog::Flows::SeedFoundationalFlowsService.new(organization: org).execute if ::Ai::Catalog::Item.none?
group = Group.find_by!(path: 'gitlab-duo')
group.namespace_settings.update!(duo_foundational_flows_enabled: true)
ids = ::Ai::Catalog::Item.pluck(:id)
user = User.admins.first
[group, Project.find_by_full_path('gitlab-duo/test')].each do |c|
  ::Ai::Catalog::FoundationalFlows::SyncService.new(container: c, target_ids: ids).execute!
  ::Ai::Catalog::Flows::SyncFoundationalFlowsService.new(c, current_user: user).execute
end
RUBY

success "  ✓ AI catalog configured."

# ---------------------------------------------------------------------------
# Tag the instance runner with `gitlab--duo` so it picks up Duo flow runs.
# ---------------------------------------------------------------------------

echo ""
echo "==> Tagging instance runner..."

rails_runner <<'RUBY'
r = Ci::Runner.instance_type.online.first
if r.nil?
  warn "No online instance runner found to tag. You may need to register a runner first."
else
  r.update!(tag_list: (r.tag_list + [::Ai::DuoWorkflows::Workflow::WORKLOAD_TAG]).uniq)
end
RUBY

success "  ✓ Runner tagged."

touch "$DUO_SETUP_MARKER"

echo ""
success "==> Setup complete."
