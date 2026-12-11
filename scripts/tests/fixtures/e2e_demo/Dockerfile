# The image of the pep e2e_demo, built by the DAG's setup from this folder at a ref.
FROM python:3.12-slim
COPY --from=ghcr.io/astral-sh/uv:0.13.13 /uv /uvx /bin/
WORKDIR /app
COPY . /app
RUN uv sync --frozen --no-dev
ENV PATH="/app/.venv/bin:$PATH"
