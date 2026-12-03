#!/usr/bin/env bash
# duo-workflow-service crashes if it can't reach GitLab's OIDC endpoint at
# startup, so wait for GitLab before launching it (give up after ~60s).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
env_file="$SCRIPT_DIR/../../.env"

normalize_base_url() {
  local url="$1"

  [[ -n "$url" ]] || return 0

  if [[ "$url" != *://* ]]; then
    url="http://$url"
  fi

  while [[ "$url" == */ ]]; do
    url="${url%/}"
  done

  printf '%s' "$url"
}

# Match the URL used by duo-workflow-service: process environment first,
# then the repository .env, then the Caproni hostname, then the default.
base="$(normalize_base_url "${DUO_WORKFLOW_AUTH__OIDC_GITLAB_URL:-}")"

if [[ -z "$base" ]]; then
  dotenv_url="$(
    grep -E '^DUO_WORKFLOW_AUTH__OIDC_GITLAB_URL=' "$env_file" 2>/dev/null |
      tail -n1 |
      cut -d= -f2- |
      tr -d "\"'\r" || true
  )"
  base="$(normalize_base_url "$dotenv_url")"
fi

if [[ -z "$base" ]]; then
  base="$(normalize_base_url "${CAPRONI_PRIMARY_HOSTNAME:-}")"
fi

if [[ -z "$base" ]]; then
  base="http://gitlab.caproni.test"
fi

# This script runs inside the reloader's mirrord session (LD_PRELOAD layer, same
# as duo-workflow-service itself), so DNS and outgoing TCP resolve in the
# ai-gateway pod's network, not the host's. In there the hostname must reach the
# cluster ingress on its in-cluster port, which is 80 regardless of what host
# port the k3d loadbalancer is published on. Do not append a host-side port.
url="${base}/oauth/discovery/keys"

for _ in $(seq 1 30); do
  curl -sf "$url" >/dev/null 2>&1 && exit 0
  echo "waiting for GitLab at $url ..."
  sleep 2
done

echo "Timed out waiting for GitLab OIDC endpoint ($url)" >&2
exit 1
