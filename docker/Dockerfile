# gridcast API image: FastAPI service that serves issued forecasts (never trains).
# Build from the repo root: docker build -f docker/Dockerfile -t gridcast-api .
FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.9 /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PROJECT_ENVIRONMENT=/app/.venv \
    PATH=/app/.venv/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/tmp/hf

WORKDIR /app
# Dependencies first, so source edits do not invalidate this layer.
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --locked --no-default-groups --group serve --no-install-project
COPY src ./src
RUN uv sync --locked --no-default-groups --group serve

RUN useradd --system --create-home --uid 10001 gridcast \
    && mkdir -p /tmp/hf \
    && chown gridcast:gridcast /tmp/hf
USER gridcast
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://localhost:8000/health', timeout=4).status == 200 else 1)"
CMD ["uvicorn", "gridcast.serve.api:app", "--host", "0.0.0.0", "--port", "8000"]
