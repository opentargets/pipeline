# The image of the member e2e_demo, built by the DAG's setup from this folder at a ref.
FROM python:3.12-slim
# git fetches the up packages (pts, ot-datamodels) the lock pins as git sources
RUN apt-get update && apt-get install -y --no-install-recommends git && rm -rf /var/lib/apt/lists/*
COPY --from=ghcr.io/astral-sh/uv:0.13.13 /uv /uvx /bin/
WORKDIR /app
COPY . /app
# the runtime dependencies only: the dev and test groups stay out of the image
RUN uv sync --frozen --no-default-groups
ENV PATH="/app/.venv/bin:$PATH"
