# MLflow tracking server, Postgres backend store, artifacts on a named volume.
# The official image ships without a Postgres driver; its SQLAlchemy uses psycopg 3.
FROM ghcr.io/mlflow/mlflow:v3.18.1
RUN pip install --no-cache-dir "psycopg[binary]==3.3.10"
