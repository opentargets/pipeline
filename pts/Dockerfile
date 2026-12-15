FROM scratch AS fastvep-amd64
ADD --checksum=sha256:3b081b9e64711adbc0c2df73560df7d9a7240db05dc442ca811ddd8aa881ce82 \
  https://github.com/Huang-lab/fastVEP/releases/download/v0.5.0/fastVEP-v0.5.0-x86_64-unknown-linux-gnu.tar.gz /fastvep.tar.gz

FROM scratch AS fastvep-arm64
ADD --checksum=sha256:af0d4dbf07ddcf6fe8baa769152e3b17b4cf5df6da390df61c9969848af2c96e \
  https://github.com/Huang-lab/fastVEP/releases/download/v0.5.0/fastVEP-v0.5.0-aarch64-unknown-linux-gnu.tar.gz /fastvep.tar.gz

FROM fastvep-${TARGETARCH} AS fastvep

FROM python:3.12-slim-trixie@sha256:aa943ce411423c7582288f18707ff66eddcbaeb510502d747a72aeb34f30d159 AS base
COPY --from=ghcr.io/astral-sh/uv:0.13.13@sha256:b22461f453ec935bce4a4c3f81f6a0b108868936a28d19ba268187a561bb27af /uv /uvx /bin/

ARG TARGETARCH
RUN apt-get update && \
  apt-get install -y --no-install-recommends git && \
  if [ "$TARGETARCH" = "arm64" ]; then \
    apt-get install -y --no-install-recommends gcc libc6-dev zlib1g-dev; \
  fi && \
  rm -rf /var/lib/apt/lists/*

RUN --mount=type=bind,from=fastvep,target=/fastvep \
  tar -xzf /fastvep/fastvep.tar.gz -C /usr/local/bin --strip-components=1 --wildcards '*/fastvep' && \
  fastvep --version

# pixeltable-pgserver runs postgres under a non-root account when it detects
# uid 0, and creates that account with useradd from PostgresServer.__init__ --
# which runs BEFORE start() takes the interprocess lock. Two concurrent tasks
# would race and the loser would fail. Creating it at build time removes the
# race for good. This cannot be caught in CI, which does not run as root.
RUN useradd -m -s /bin/bash pgserver

WORKDIR /app
ENV UV_LINK_MODE=copy

# Version-free dependency lockfiles: a version bump changes pyproject.toml and
# uv.lock but not these, so the dependency layers below stay cached.
FROM base AS lock
COPY pts/pyproject.toml pts/uv.lock /src/
COPY datamodels/pyproject.toml /datamodels/pyproject.toml
RUN uv export --project /src --quiet --frozen --no-dev --no-emit-workspace --no-emit-package ot-datamodels --format pylock.toml \
    --extra l2g --extra gentropy -o /lock/pylock.lean.toml && \
  uv export --project /src --quiet --frozen --no-dev --no-emit-workspace --no-emit-package ot-datamodels --format pylock.toml \
    --extra l2g --extra gentropy --extra nlp --extra llm -o /lock/pylock.nlp.toml

# Clinical staging steps: NER, stop-reason and LLM extraction.
FROM base AS nlp
COPY --from=lock /lock/pylock.nlp.toml /lock/pylock.nlp.toml
RUN --mount=type=cache,target=/root/.cache/uv \
  uv venv /app/.venv && \
  uv pip install --python /app/.venv --preview-features pylock -r /lock/pylock.nlp.toml
COPY datamodels /datamodels
COPY pts /app
RUN --mount=type=cache,target=/root/.cache/uv \
  uv sync --frozen --no-dev --extra l2g --extra gentropy --extra nlp --extra llm
ENTRYPOINT ["uv", "run", "--frozen", "--no-sync", "pts"]

# Unified pipeline steps. Last stage, so it is the default build target.
FROM base AS lean
COPY --from=lock /lock/pylock.lean.toml /lock/pylock.lean.toml
RUN --mount=type=cache,target=/root/.cache/uv \
  uv venv /app/.venv && \
  uv pip install --python /app/.venv --preview-features pylock -r /lock/pylock.lean.toml
COPY datamodels /datamodels
COPY pts /app
RUN --mount=type=cache,target=/root/.cache/uv \
  uv sync --frozen --no-dev --extra l2g --extra gentropy
ENTRYPOINT ["uv", "run", "--frozen", "--no-sync", "pts"]
