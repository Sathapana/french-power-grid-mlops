"""Daily issuance: the live-shadow track (ADR-0004).

Runs in GitHub Actions after D-1 12:00 Paris. Reads the tr revision log from the archive,
takes the values *as known at the issue time* (not at run time, so a late cron run is
still honest), forecasts every slot of D with the production model card and writes
``forecasts/date=D/<version>__<issued>.parquet`` in one commit.
"""

from __future__ import annotations

from datetime import date, timedelta

import pandas as pd

from gridcast.forecast import as_of_series, forecast_day
from gridcast.hub import ModelCard
from gridcast.store import Store, read_parquet_tree, to_parquet_bytes
from gridcast.timegrid import PARIS, issue_time

REVISIONS = "revisions/national_tr/"
COLUMNS = [
    "region_code", "target_date", "ts_utc", "ts_paris", "q05", "q50", "q95",
    "model", "model_version", "issue_at_utc", "data_as_of_utc", "issued_at_utc",
]  # fmt: skip


def default_target(now: pd.Timestamp) -> date:
    """Tomorrow in Paris."""
    return (now.tz_convert(PARIS) + pd.Timedelta(days=1)).date()


def issue(
    store: Store,
    card: ModelCard,
    target: date | None = None,
    now: pd.Timestamp | None = None,
    force: bool = False,
) -> dict:
    """Issue the forecast for ``target``; a no-op if this model version already issued it.

    Two triggers (an external cron and GitHub's own schedule) may both fire; the second
    run finds the first file and returns ``skipped`` instead of writing a duplicate.
    ``force`` reissues anyway (the inputs are still as known at the issue time).
    """
    now = pd.Timestamp.now(tz="UTC") if now is None else now
    target = target or default_target(now)
    t0 = issue_time(target)
    if now < t0:
        raise ValueError(f"too early: the forecast for {target} is issued at {t0} (UTC)")
    prefix = f"forecasts/date={target:%Y-%m-%d}/{card.version}__"
    existing = [p for p in store.list(f"forecasts/date={target:%Y-%m-%d}/") if p.startswith(prefix)]
    if existing and not force:
        return {"target_date": str(target), "skipped": "already issued", "path": existing[-1]}
    revisions = read_parquet_tree(store, REVISIONS)
    if revisions.empty:
        raise ValueError(f"no revision log under {REVISIONS} in {store.uri}")
    history = as_of_series(revisions, t0)
    fc = forecast_day(card.forecaster(), history, target, t0=t0, band=card.band())
    if fc["q50"].isna().any():
        raise ValueError(f"forecast for {target} has {int(fc['q50'].isna().sum())} empty slots")
    if t0 - fc["data_as_of_utc"].iloc[0] > timedelta(hours=6):
        raise ValueError(f"stale inputs: last value {fc['data_as_of_utc'].iloc[0]} vs {t0}")

    stamp = now.strftime("%Y%m%dT%H%M%SZ")
    out = fc.assign(
        region_code="FR", model=card.model, model_version=card.version, issued_at_utc=now
    )[COLUMNS]
    path = f"forecasts/date={target:%Y-%m-%d}/{card.version}__{stamp}.parquet"
    store.commit(
        {path: to_parquet_bytes(out)},
        f"issue {target} | {card.version} | as of {t0:%Y-%m-%dT%H:%MZ}",
    )
    return {
        "target_date": str(target),
        "path": path,
        "slots": len(out),
        "model_version": card.version,
        "issue_at_utc": str(t0),
        "data_as_of_utc": str(fc["data_as_of_utc"].iloc[0]),
        "q50_mean_mw": round(float(out["q50"].mean())),
    }


def latest_forecast(store: Store, target: date) -> pd.DataFrame | None:
    """The most recently issued forecast for ``target``, or None."""
    from gridcast.store import read_parquet

    paths = store.list(f"forecasts/date={target:%Y-%m-%d}/")
    if not paths:
        return None
    # File names end in the issue-run stamp, so the lexical max of the stamp is the latest.
    latest = max(paths, key=lambda p: p.rsplit("__", 1)[-1])
    return read_parquet(store, latest)
