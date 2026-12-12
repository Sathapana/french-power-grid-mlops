# gridcast public dashboard (ADR-0012): a Hugging Face Docker Space.
# The deploy workflow stages this file at the Space root next to pyproject.toml, uv.lock,
# src/ and app/. Locally, from the repo root:
#   docker build -f space/Dockerfile -t gridcast-dashboard . && docker run -p 7860:7860 gridcast-dashboard
FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.9 /uv /usr/local/bin/uv
# HF Spaces run the container as uid 1000; the Hub cache must live somewhere it can write.
RUN useradd --create-home --uid 1000 user
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PROJECT_ENVIRONMENT=/app/.venv \
    PATH=/app/.venv/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/home/user/.cache/huggingface \
    HF_HUB_DISABLE_PROGRESS_BARS=1 \
    GRIDCAST_STORE=hf:SathapanaC/fr-grid-archive \
    GRIDCAST_MODEL_CARD=hf:SathapanaC/fr-grid-model

WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --locked --no-default-groups --extra dashboard --no-install-project
COPY src ./src
COPY app ./app
RUN uv sync --locked --no-default-groups --extra dashboard && chown -R user /app

USER user
EXPOSE 7860
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://localhost:7860/_stcore/health', timeout=4).status == 200 else 1)"
CMD ["streamlit", "run", "app/streamlit_app.py", "--server.port", "7860", "--server.address", "0.0.0.0", "--server.headless", "true", "--browser.gatherUsageStats", "false"]
