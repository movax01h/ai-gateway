# Base image for Duo agent sessions in this repository, for
# .gitlab/duo/agent-config.yml (which switches to it in #4330). The image only
# saves time: agent-config.yml runs docker/agent/setup.sh again in the
# checkout, which applies any dependency change in the branch on top of this
# image.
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
