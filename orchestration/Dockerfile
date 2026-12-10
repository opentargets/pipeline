FROM apache/airflow:slim-3.4.0-python3.12

COPY --from=ghcr.io/astral-sh/uv:0.13.13@sha256:b22461f453ec935bce4a4c3f81f6a0b108868936a28d19ba268187a561bb27af /uv /bin/uv
COPY pyproject.toml uv.lock README.md ./

# Install exactly the locked versions, wheels only. The base image ships its own uv earlier on PATH.
RUN /bin/uv export --frozen --format requirements.txt --no-dev --no-hashes --no-emit-project -o requirements.txt \
  && /bin/uv pip install --no-deps --only-binary :all: -r requirements.txt
