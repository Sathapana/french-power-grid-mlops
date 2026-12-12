"""Load normalised eCO2mix data into Postgres ``raw.*`` tables (sources for dbt).

Tables (all keyed on ``region_code, ts_utc``):

    raw.odre_national_cons_def / raw.odre_regional_cons_def      full refresh per backfill
    raw.odre_national_tr_revisions / raw.odre_regional_tr_revisions
        append-only, PK (region_code, ts_utc, ingested_at_utc); reloading is a no-op

Measure columns are added on the fly (``ALTER TABLE ... ADD COLUMN``) because the upstream
schema drifts; nothing is ever dropped.
"""

from __future__ import annotations

import io
import os

import pandas as pd
import psycopg
from psycopg import sql

from gridcast.ingest.normalize import KEY, measure_columns

DEFAULT_DSN = "postgresql://gridcast:gridcast@localhost:5433/gridcast"
_CHUNK = 200_000


def dsn_from_env() -> str:
    return os.environ.get("GRIDCAST_PG_DSN", DEFAULT_DSN)


def _pg_type(col: str) -> str:
    if col == "region_code" or col == "nature":
        return "text"
    if col in ("ts_utc", "ingested_at_utc"):
        return "timestamptz"
    return "double precision"


def _ensure_table(cur: psycopg.Cursor, table: str, df: pd.DataFrame, pk: list[str]) -> None:
    ident = sql.Identifier("raw", table)
    cols = [*KEY, "nature", *(["ingested_at_utc"] if "ingested_at_utc" in df else [])]
    cols += measure_columns(df)
    cur.execute("CREATE SCHEMA IF NOT EXISTS raw")
    cur.execute(
        sql.SQL(
            "CREATE TABLE IF NOT EXISTS {} ({}, loaded_at_utc timestamptz NOT NULL "
            "DEFAULT now(), PRIMARY KEY ({}))"
        ).format(
            ident,
            sql.SQL(", ").join(
                sql.SQL("{} {}{}").format(
                    sql.Identifier(c),
                    sql.SQL(_pg_type(c)),
                    sql.SQL(" NOT NULL") if c in pk else sql.SQL(""),
                )
                for c in cols
            ),
            sql.SQL(", ").join(map(sql.Identifier, pk)),
        )
    )
    cur.execute(
        "SELECT column_name FROM information_schema.columns "
        "WHERE table_schema = 'raw' AND table_name = %s",
        (table,),
    )
    existing = {r[0] for r in cur.fetchall()}
    for c in cols:
        if c not in existing:
            cur.execute(
                sql.SQL("ALTER TABLE {} ADD COLUMN {} {}").format(
                    ident, sql.Identifier(c), sql.SQL(_pg_type(c))
                )
            )
    if "ingested_at_utc" in pk:
        cur.execute(
            sql.SQL("CREATE INDEX IF NOT EXISTS {} ON {} (ingested_at_utc)").format(
                sql.Identifier(f"{table}_ingested_idx"), ident
            )
        )


def _copy(cur: psycopg.Cursor, target: sql.Composable, df: pd.DataFrame) -> None:
    cols = list(df.columns)
    stmt = sql.SQL("COPY {} ({}) FROM STDIN WITH (FORMAT csv)").format(
        target, sql.SQL(", ").join(map(sql.Identifier, cols))
    )
    with cur.copy(stmt) as cp:
        for start in range(0, len(df), _CHUNK):
            buf = io.StringIO()
            df.iloc[start : start + _CHUNK].to_csv(
                buf, index=False, header=False, date_format="%Y-%m-%dT%H:%M:%S%z"
            )
            cp.write(buf.getvalue())


def load_full_refresh(dsn: str, table: str, df: pd.DataFrame) -> int:
    """Replace ``raw.<table>`` contents with ``df`` in one transaction."""
    with psycopg.connect(dsn) as conn, conn.cursor() as cur:
        _ensure_table(cur, table, df, KEY)
        cur.execute(sql.SQL("TRUNCATE {}").format(sql.Identifier("raw", table)))
        _copy(cur, sql.Identifier("raw", table), df)
    return len(df)


def load_append_idempotent(dsn: str, table: str, df: pd.DataFrame) -> int:
    """Insert revision rows; rows already present (same PK) are skipped. Returns rows inserted."""
    pk = [*KEY, "ingested_at_utc"]
    df = df.drop(columns=["row_hash"], errors="ignore")
    with psycopg.connect(dsn) as conn, conn.cursor() as cur:
        _ensure_table(cur, table, df, pk)
        cur.execute(
            sql.SQL(
                "CREATE TEMP TABLE _incoming (LIKE {} INCLUDING DEFAULTS) ON COMMIT DROP"
            ).format(sql.Identifier("raw", table))
        )
        _copy(cur, sql.Identifier("_incoming"), df)
        cols = sql.SQL(", ").join(map(sql.Identifier, df.columns))
        cur.execute(
            sql.SQL("INSERT INTO {} ({}) SELECT {} FROM _incoming ON CONFLICT DO NOTHING").format(
                sql.Identifier("raw", table), cols, cols
            )
        )
        return cur.rowcount


_TYPES = {"station_id": "text", "region_code": "text", "lead_days": "integer"}


def load_upsert(dsn: str, table: str, df: pd.DataFrame, pk: list[str]) -> int:
    """Insert or update ``raw.<table>`` rows by primary key. For sources that revise recent
    values in place (Météo-France quality control, Open-Meteo archive backfills)."""
    ident = sql.Identifier("raw", table)

    def typ(c: str) -> str:
        if c.endswith("_utc"):
            return "timestamptz"
        return _TYPES.get(c, "double precision")

    cols = list(df.columns)
    df = df.drop_duplicates(subset=pk, keep="last")
    with psycopg.connect(dsn) as conn, conn.cursor() as cur:
        cur.execute("CREATE SCHEMA IF NOT EXISTS raw")
        cur.execute(
            sql.SQL(
                "CREATE TABLE IF NOT EXISTS {} ({}, loaded_at_utc timestamptz NOT NULL "
                "DEFAULT now(), PRIMARY KEY ({}))"
            ).format(
                ident,
                sql.SQL(", ").join(
                    sql.SQL("{} {}{}").format(
                        sql.Identifier(c),
                        sql.SQL(typ(c)),
                        sql.SQL(" NOT NULL") if c in pk else sql.SQL(""),
                    )
                    for c in cols
                ),
                sql.SQL(", ").join(map(sql.Identifier, pk)),
            )
        )
        cur.execute(
            "SELECT column_name FROM information_schema.columns "
            "WHERE table_schema = 'raw' AND table_name = %s",
            (table,),
        )
        existing = {r[0] for r in cur.fetchall()}
        for c in cols:
            if c not in existing:
                cur.execute(
                    sql.SQL("ALTER TABLE {} ADD COLUMN {} {}").format(
                        ident, sql.Identifier(c), sql.SQL(typ(c))
                    )
                )
        cur.execute(
            sql.SQL(
                "CREATE TEMP TABLE _incoming (LIKE {} INCLUDING DEFAULTS) ON COMMIT DROP"
            ).format(ident)
        )
        _copy(cur, sql.Identifier("_incoming"), df)
        names = sql.SQL(", ").join(map(sql.Identifier, cols))
        updates = sql.SQL(", ").join(
            sql.SQL("{} = excluded.{}").format(sql.Identifier(c), sql.Identifier(c))
            for c in [*[c for c in cols if c not in pk], "loaded_at_utc"]
        )
        cur.execute(
            sql.SQL(
                "INSERT INTO {} AS t ({}) SELECT {} FROM _incoming "
                "ON CONFLICT ({}) DO UPDATE SET {} WHERE ({}) IS DISTINCT FROM ({})"
            ).format(
                ident,
                names,
                names,
                sql.SQL(", ").join(map(sql.Identifier, pk)),
                updates,
                sql.SQL(", ").join(sql.SQL("t.{}").format(sql.Identifier(c)) for c in cols),
                sql.SQL(", ").join(sql.SQL("excluded.{}").format(sql.Identifier(c)) for c in cols),
            )
        )
        return cur.rowcount
