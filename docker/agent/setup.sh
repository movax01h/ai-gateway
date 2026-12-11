#!/usr/bin/env bash
# Installs the tools and dependencies that Duo agent sessions need in this
# repository. Every step checks what is already installed and changes only
# what differs, so running it again is cheap.
#
# It runs twice:
#
# - docker/agent/Dockerfile runs it with --image to bake the environment into
#   the duo-agent image. Only the default branch publishes that image
#   (build:duo-agent-image), so an MR can never change the image other
#   sessions use.
# - .gitlab/duo/agent-config.yml runs it at session start in the checkout.
#   When the branch changes a dependency (poetry.lock, .tool-versions, the
#   protoc versions in the Makefile, or a version or package below), this run
#   applies the difference on top of the main image. When it changes nothing,
#   every step finds its work already done.
#
# Keep the paths below stable: sessions on older branches run their own copy
# of this script against the newest main image. Branches cut before the script
# existed run the image's copy, /opt/agent/setup.sh, so keep that path too.
#
# Usage: docker/agent/setup.sh [--image]
#   --image  build the image: run in a directory that holds only the files the
#            Dockerfile copies, upgrade the OS packages, and clean up caches.
set -euo pipefail

mode=checkout
if [ "${1:-}" = "--image" ]; then
    mode=image
fi

# Poetry's version comes from .tool-versions, like the rest of the repository's
# tooling (CI and the service Dockerfiles use the same version).
POETRY_VERSION="$(awk '$1 == "poetry" {print $2}' .tool-versions)"
if [ -z "$POETRY_VERSION" ]; then
    echo "duo-agent setup: no poetry version in .tool-versions" >&2
    exit 1
fi
MISE_VERSION=v2026.6.9
SRT_VERSION=0.0.77
# The image's Python venv and protoc downloads. .gitlab/duo/agent-config.yml
# moves the venv into the checkout before it runs this script, and the protoc
# step copies the downloads.
VENV_DIR=/opt/venv
IMAGE_WORKDIR=/opt/agent
MISE_TOOLS=(vale markdownlint-cli2 lefthook nodejs lychee go buf)
# npm is not installed with apt: mise's nodejs provides it.
APT_PACKAGES=(
    git
    build-essential
    libsqlite3-dev
    curl
    ca-certificates
    libcurl4-openssl-dev
    libexpat1-dev
    gettext
    zlib1g-dev
    libssl-dev
    bubblewrap
    socat
    jq
    ripgrep
    unzip
    ruby
    ruby-dev
    ruby-bundler
)

export DEBIAN_FRONTEND=noninteractive
export PIP_DISABLE_PIP_VERSION_CHECK=1
export POETRY_VIRTUALENVS_IN_PROJECT=true
# The Makefile's `go install` puts the Go plugins in GOBIN. Set it explicitly:
# when GOBIN is unset, mise points it at the bin dir of the current Go version,
# which is not on PATH and changes when .tool-versions updates Go.
export GOBIN="$HOME/go/bin"
export PATH="$GOBIN:$HOME/.local/share/mise/shims:$HOME/.local/bin:$PATH"

log() { echo "duo-agent setup: $*"; }

install_apt_packages() {
    local missing=() package
    for package in "${APT_PACKAGES[@]}"; do
        dpkg-query -W -f='${Status}' "$package" 2>/dev/null | grep -q 'install ok installed' ||
            missing+=("$package")
    done
    if [ "$mode" = checkout ] && [ ${#missing[@]} -eq 0 ]; then
        log "apt packages: up to date"
        return
    fi
    log "apt packages: installing ${missing[*]:-(image build)}"
    apt-get update
    if [ "$mode" = image ]; then
        apt-get upgrade -y
    fi
    apt-get install -y --no-install-recommends "${APT_PACKAGES[@]}"
    apt-get clean
    rm -rf /var/lib/apt/lists/*
}

install_poetry() {
    if [ "$(poetry --version 2>/dev/null)" = "Poetry (version $POETRY_VERSION)" ]; then
        log "poetry: $POETRY_VERSION already installed"
        return
    fi
    log "poetry: installing $POETRY_VERSION"
    pip install --no-cache-dir "poetry==$POETRY_VERSION"
}

install_mise_tools() {
    if [ "$(mise --version 2>/dev/null | cut -d ' ' -f 1)" != "${MISE_VERSION#v}" ]; then
        log "mise: installing $MISE_VERSION"
        curl -fsSL https://mise.run | MISE_VERSION="$MISE_VERSION" MISE_INSTALL_PATH="$HOME/.local/bin/mise" sh
    fi
    # Installs only the versions from .tool-versions that are missing.
    mise install "${MISE_TOOLS[@]}"
    mise reshim
}

install_sandbox_runtime() {
    local package installed
    package="$(npm root -g)/@anthropic-ai/sandbox-runtime/package.json"
    installed="$(node -p "require('$package').version" 2>/dev/null || true)"
    if [ "$installed" = "$SRT_VERSION" ]; then
        log "sandbox runtime: $SRT_VERSION already installed"
        return
    fi
    log "sandbox runtime: installing $SRT_VERSION (found: ${installed:-none})"
    npm install -g "@anthropic-ai/sandbox-runtime@$SRT_VERSION"
    mise reshim
}

# The session sandbox blocks the GitHub and Go proxy downloads that
# gen-proto-go and gen-proto-node need, so fetch them now. The Makefile owns
# the versions: its targets do nothing when the versioned files exist.
install_protoc() {
    local dir
    # The Makefile downloads into tmp/ and copies to bin/ without creating them.
    mkdir -p bin tmp
    if [ "$mode" = checkout ] && [ -d "$IMAGE_WORKDIR/tmp" ]; then
        for dir in "$IMAGE_WORKDIR"/tmp/protoc-*/; do
            [ -d "$dir" ] || continue
            [ -e "tmp/$(basename "$dir")" ] || cp -a "$dir" "tmp/$(basename "$dir")"
        done
    fi
    make bin/protoc
    # `go install` rebuilds the plugins even when they are current, which takes
    # about 20s, so run it only when a version differs.
    if [ "$(plugin_version protoc-gen-go)" = "$(make_variable PROTOC_GEN_GO_VERSION)" ] &&
        [ "$(plugin_version protoc-gen-go-grpc)" = "$(make_variable PROTOC_GEN_GO_GRPC_VERSION)" ]; then
        log "protoc Go plugins: up to date"
    else
        make gen-proto-go-install
    fi
}

make_variable() {
    sed -n "s/^$1 := v\{0,1\}//p" Makefile
}

# protoc-gen-go prints "protoc-gen-go v1.35.1", protoc-gen-go-grpc prints
# "protoc-gen-go-grpc 1.5.1".
plugin_version() {
    "$1" --version 2>/dev/null | awk '{print $NF}' | sed 's/^v//'
}

install_python_dependencies() {
    if [ "$mode" = image ]; then
        [ -d "$VENV_DIR" ] || python -m venv "$VENV_DIR"
        ln -sfn "$VENV_DIR" .venv
        # The image has no source code to install, only its dependencies.
        poetry sync --with test,lint --no-root --no-cache --no-interaction --no-ansi
        return
    fi
    # In a session, agent-config.yml has already moved the image's venv to
    # .venv: the move belongs to the session sandbox, so it lives there. When
    # .venv doesn't exist, poetry creates it.
    poetry sync --with test,lint --no-interaction --no-ansi
}

clean_image_caches() {
    rm -rf "$HOME/.cache/pip" "$HOME/.cache/pypoetry" "$HOME/.npm" "$HOME/.cache/go-build" /tmp/*
}

started="$(date +%s)"
install_apt_packages
install_poetry
install_mise_tools
install_sandbox_runtime
install_protoc
install_python_dependencies
if [ "$mode" = image ]; then
    clean_image_caches
fi
log "done in $(($(date +%s) - started))s"
