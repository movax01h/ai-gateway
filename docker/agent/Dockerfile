# Base image for Duo agent sessions in this repository, for
# .gitlab/duo/agent-config.yml. The image only saves time: agent-config.yml
# runs docker/agent/setup.sh again in the checkout, which applies any
# dependency change in the branch on top of this image.
FROM python:3.12.15-slim

# The session keeps PATH, so the tools installed below stay on it.
ENV PATH="/root/go/bin:/root/.local/share/mise/shims:/root/.local/bin:${PATH}"

# Only the files setup.sh reads. The local wheels are required even with
# --no-root, because pyproject.toml declares one as a dependency.
WORKDIR /opt/agent
COPY .tool-versions Makefile pyproject.toml poetry.lock docker/agent/setup.sh ./
COPY vendor/ ./vendor/
RUN ./setup.sh --image \
    && /opt/venv/bin/python -c "import pytest, yaml" \
    && srt --version

# A bare copy of main for git_strategy.reference_repository_path in
# .gitlab/duo/agent-config.yml: a session borrows its objects and fetches only
# the commits made since this build, instead of cloning the whole repository.
# GitLab needs at least one branch in it, so the commit goes to refs/heads/main.
# It is the last layer because it changes with every build. The image is
# rebuilt daily, so a session fetches at most about a day of commits.
ARG REFERENCE_REPOSITORY_URL
ARG REFERENCE_COMMIT
RUN test -n "$REFERENCE_REPOSITORY_URL" && test -n "$REFERENCE_COMMIT" \
    && git init --quiet --bare --initial-branch=main /opt/agent/ref.git \
    && git -C /opt/agent/ref.git fetch --no-tags --quiet "$REFERENCE_REPOSITORY_URL" "$REFERENCE_COMMIT:refs/heads/main" \
    && git -C /opt/agent/ref.git log --oneline -1 main
