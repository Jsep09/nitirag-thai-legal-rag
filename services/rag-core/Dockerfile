FROM python:3.11-slim

COPY --from=ghcr.io/astral-sh/uv:0.5 /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy PYTHONUNBUFFERED=1 PATH="/app/.venv/bin:$PATH"
WORKDIR /app

COPY pyproject.toml uv.lock .python-version README.md ./
RUN uv sync --frozen --no-dev --no-install-project

COPY rag_core ./rag_core
COPY eval ./eval
RUN uv sync --frozen --no-dev \
    && useradd --system --uid 10001 app \
    && mkdir -p /app/data && chown -R app /app/data
USER app

ENV PORT=8000
EXPOSE 8000
# The corpus cache (data/corpus.jsonl) must be present: mount a volume or run the ingest CLI.
CMD ["sh", "-c", "uvicorn rag_core.api:app --host 0.0.0.0 --port ${PORT}"]
