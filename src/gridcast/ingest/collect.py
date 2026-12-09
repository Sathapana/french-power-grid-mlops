"""Hourly tr collector: fetch recent window, log revisions, update state. One commit per run.

Archive layout (same for local and HF Hub):

    revisions/<dataset>/date=YYYY-MM-DD/<YYYYMMDDTHHMMSSZ>.parquet   changed rows only
    state/<dataset>.parquet                                         latest hash per key
    runs/collect/date=YYYY-MM-DD/<YYYYMMDDTHHMMSSZ>.json            heartbeat + stats
"""

from __future__ import annotations

import io
import json
from dataclasses import asdict, dataclass
from datetime import UTC, datetime, timedelta

import pandas as pd

from gridcast.ingest import revision_log as rl
from gridcast.ingest.normalize import normalize
from gridcast.ingest.odre import DATASETS, OdreClient, since_filter
from gridcast.store import Store, read_parquet, to_parquet_bytes

DEFAULT_DATASETS = ("national_tr", "regional_tr")
DEFAULT_LOOKBACK = timedelta(days=7)


@dataclass
class CollectResult:
    dataset: str
    fetched_rows: int
    versioned_rows: int
    changed_rows: int
    new_keys: int
    revised_keys: int
    min_ts_utc: str | None
    max_ts_utc: str | None
    quota_remaining: int | None


def _stamp_name(t: datetime) -> str:
    return t.strftime("%Y%m%dT%H%M%SZ")


def collect(
    client: OdreClient,
    store: Store,
    datasets: tuple[str, ...] = DEFAULT_DATASETS,
    lookback: timedelta = DEFAULT_LOOKBACK,
    now: datetime | None = None,
) -> list[CollectResult]:
    now = (now or datetime.now(UTC)).astimezone(UTC).replace(microsecond=0)
    fetch_start, keep_since = rl.fetch_window(now, lookback)
    day = now.strftime("%Y-%m-%d")
    files: dict[str, bytes] = {}
    results: list[CollectResult] = []

    for key in datasets:
        ds = DATASETS[key]
        if ds.vintage != "tr":
            raise ValueError(f"collect only versions provisional tr datasets, not {key}")
        raw_bytes, quota = client.export_parquet(ds.dataset_id, where=since_filter(fetch_start))
        snapshot = normalize(pd.read_parquet(io.BytesIO(raw_bytes)), ds.scope)
        hashed = rl.with_row_hash(snapshot)

        state_path = f"state/{key}.parquet"
        state = read_parquet(store, state_path)
        if state is None:
            state = rl.empty_state()
        changed = rl.changed_rows(hashed, state)
        known = set(map(tuple, state[rl.KEY].astype(str).to_numpy()))
        is_new = [tuple(k) not in known for k in changed[rl.KEY].astype(str).to_numpy()]
        stamped = rl.stamp(changed, now)

        if not stamped.empty:
            files[f"revisions/{key}/date={day}/{_stamp_name(now)}.parquet"] = to_parquet_bytes(
                stamped
            )
        files[state_path] = to_parquet_bytes(rl.next_state(state, stamped, keep_since))

        results.append(
            CollectResult(
                dataset=key,
                fetched_rows=len(snapshot),
                versioned_rows=len(hashed),
                changed_rows=len(stamped),
                new_keys=sum(is_new),
                revised_keys=len(is_new) - sum(is_new),
                min_ts_utc=str(snapshot["ts_utc"].min()) if len(snapshot) else None,
                max_ts_utc=str(snapshot["ts_utc"].max()) if len(snapshot) else None,
                quota_remaining=quota.dataset_remaining,
            )
        )

    heartbeat = {
        "run_at_utc": now.isoformat(),
        "fetch_start_utc": fetch_start.isoformat(),
        "lookback_hours": lookback.total_seconds() / 3600,
        "results": [asdict(r) for r in results],
    }
    files[f"runs/collect/date={day}/{_stamp_name(now)}.json"] = json.dumps(
        heartbeat, indent=2
    ).encode()
    summary = ", ".join(
        f"{r.dataset}: +{r.new_keys} new / {r.revised_keys} revised" for r in results
    )
    store.commit(files, f"collect {now.isoformat()} | {summary}")
    return results
