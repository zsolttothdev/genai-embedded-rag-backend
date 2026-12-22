FROM python:3.14.11-slim

COPY --from=ghcr.io/astral-sh/uv:0.14.0 /uv /uvx /bin/

RUN mkdir -p /tmp/uv-tmp

WORKDIR /app

COPY ./processed_documents ./processed_documents
COPY ./raw_documents ./raw_documents
COPY ./src ./src
COPY ./tests ./tests
COPY ./.python-version ./.python-version
COPY ./pyproject.toml ./pyproject.toml
COPY ./README.md ./README.md
COPY ./uv.lock ./uv.lock

RUN uv sync --frozen

ENV EMBEDDING_PATH="/embedding/models/paraphrase-multilingual-MiniLM-L12-v2"

CMD ["uv", "run", "fastapi", "run", "--host", "0.0.0.0", "--workers=1"]