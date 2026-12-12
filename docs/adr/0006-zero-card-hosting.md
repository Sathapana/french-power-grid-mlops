# ADR-0006: Zero-card hosting

**Status:** accepted (2026-12-09). The Space runs Streamlit only: see ADR-0012.

## Context
The project promises 100% free access with **no credit card**. Every free VM big enough for
the full stack (for example Oracle Always Free A1) requires a card for identity checks. The
dossier's optional AWS ECS Fargate deployment does too.

## Decision
- **Always-on jobs:** GitHub Actions.
- **Archive and production model:** Hugging Face Hub, a dataset repo plus a model repo with a
  `production` tag. MLflow stays the local registry of record; promoted models are exported
  to the Hub.
- **Public demo:** a Hugging Face Space (free Docker CPU) running FastAPI and Streamlit from
  the image CI builds, reading from the Hub. It sleeps after 48 h idle and wakes on visit.
- **Full stack:** local Docker Compose only.
- **AWS Fargate is dropped** from Level 3.

## Consequences
- The p95 latency target for `/predict` applies to the local stack. The free Space has cold
  starts.
- The 5-minute freshness target applies to the local Prefect stack. GitHub cron runs can
  start 10–30 minutes late.
