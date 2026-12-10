# Core in `base`, the build base of member images, and a stage per container-run member,
# named after its folder in sources/, holding only that member and the system packages it
# needs. Core runs no step on its own, so only member stages are published.
FROM python:3.11-slim AS base
COPY --from=ghcr.io/astral-sh/uv:0.13.13@sha256:b22461f453ec935bce4a4c3f81f6a0b108868936a28d19ba268187a561bb27af /uv /uvx /bin/

WORKDIR /app
COPY . /app

RUN uv sync --frozen --no-dev
ENV PATH="/app/.venv/bin:$PATH"

ENTRYPOINT ["uv", "run", "--frozen", "--no-sync", "pps"]

FROM base AS smoke_polars
RUN uv sync --frozen --no-dev --package pps-smoke-polars
