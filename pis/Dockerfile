FROM python:3.11-slim
COPY --from=ghcr.io/astral-sh/uv:0.13.13@sha256:b22461f453ec935bce4a4c3f81f6a0b108868936a28d19ba268187a561bb27af /uv /uvx /bin/

WORKDIR /app
COPY . /app

RUN uv sync --frozen --no-dev

ENTRYPOINT ["uv", "run", "--frozen", "--no-sync", "pis"]
