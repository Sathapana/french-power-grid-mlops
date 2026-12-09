"""Append-only revision log for provisional (tr) eCO2mix data.

RTE overwrites ``eco2mix-*-tr`` rows in place and keeps no version history, so the only
way to know what was published at a given time is to snapshot it ourselves. Each run:

1. normalises the fetched window,
2. hashes each row's non-null values (so a new, all-null column does not re-trigger rows),
3. keeps only rows whose hash differs from the last one seen for that key,
4. stamps them with ``ingested_at_utc`` and appends them to the log.

Replaying the log with "latest ``ingested_at_utc`` <= t0 per key" gives the exact
as-of view at any t0 since collection started; that is the ``as_of`` macro in dbt.
"""

from __future__ import annotations

import hashlib
from datetime import datetime, timedelta

import pandas as pd

from gridcast.ingest.normalize import KEY, measure_columns

STATE_COLUMNS = [*KEY, "row_hash", "ingested_at_utc"]


def _hash_row(nature: object, values: dict[str, float]) -> str:
    parts = [f"nature={nature}"]
    parts += [f"{k}={v!r}" for k, v in sorted(values.items()) if pd.notna(v)]
    return hashlib.blake2b("|".join(parts).encode(), digest_size=12).hexdigest()


def with_row_hash(snapshot: pd.DataFrame) -> pd.DataFrame:
    """Add ``row_hash``; drop rows with no published value at all (nothing to version)."""
    measures = measure_columns(snapshot)
    df = snapshot.dropna(subset=measures, how="all").copy()
    records = df[measures].to_dict("records")
    natures = df["nature"].tolist()
    df["row_hash"] = [_hash_row(n, r) for n, r in zip(natures, records, strict=True)]
    return df


def empty_state() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "region_code": pd.Series(dtype="string"),
            "ts_utc": pd.Series(dtype="datetime64[us, UTC]"),
            "row_hash": pd.Series(dtype="string"),
            "ingested_at_utc": pd.Series(dtype="datetime64[us, UTC]"),
        }
    )


def changed_rows(hashed: pd.DataFrame, state: pd.DataFrame) -> pd.DataFrame:
    """Rows of ``hashed`` that are new keys or whose content changed since ``state``."""
    prev = state[[*KEY, "row_hash"]].rename(columns={"row_hash": "_prev_hash"})
    merged = hashed.merge(prev, on=KEY, how="left")
    mask = merged["_prev_hash"].isna() | (merged["_prev_hash"] != merged["row_hash"])
    return merged.loc[mask].drop(columns="_prev_hash").reset_index(drop=True)


def stamp(changed: pd.DataFrame, ingested_at: datetime) -> pd.DataFrame:
    out = changed.copy()
    out["ingested_at_utc"] = pd.Timestamp(ingested_at).tz_convert("UTC").as_unit("us")
    return out


def next_state(state: pd.DataFrame, stamped: pd.DataFrame, keep_since: datetime) -> pd.DataFrame:
    """Latest hash per key, pruned to keys at or after ``keep_since``.

    ``keep_since`` must be earlier than the fetch window start, otherwise a key re-enters the
    window with no state and is logged again as a spurious "revision".
    """
    parts = [df[STATE_COLUMNS] for df in (state, stamped) if not df.empty]
    if not parts:
        return empty_state()
    both = pd.concat(parts, ignore_index=True)
    both = both.sort_values([*KEY, "ingested_at_utc"], kind="stable")
    latest = both.drop_duplicates(KEY, keep="last")
    latest = latest[latest["ts_utc"] >= pd.Timestamp(keep_since)]
    return latest.reset_index(drop=True)


def fetch_window(now: datetime, lookback: timedelta) -> tuple[datetime, datetime]:
    """(fetch_start, state_keep_since): state keeps one extra day beyond the fetch window."""
    start = now - lookback
    return start, start - timedelta(days=1)
