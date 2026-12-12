"""Data for the public dashboard (ADR-0012): everything comes from the Hub archive.

The dashboard never forecasts. It reads what the daily issuer and the hourly collector
wrote, and scores the issued forecasts against the actuals the revision log holds now: the
live track, where nothing is optimistic.

- **Forecasts:** for each model version and target date, the latest issued file.
- **Actuals:** the latest value of each (region, slot) in the `tr` revision log.
- **RTE's day-ahead forecast (France):** its latest published value. That is close to, but
  not exactly, what was known at D-1 noon.
- **Alerts:** as written by `gridcast alert`.

Only the partitions of the last ``days`` are read: the revision log is partitioned by
ingestion date, and the collector re-reads 7 days, so a few extra days cover every slot.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, timedelta

import numpy as np
import pandas as pd

from gridcast.live_features import as_of_load
from gridcast.store import Store, read_parquet, read_parquet_trees
from gridcast.timegrid import PARIS

REGION_NAMES = {
    "FR": "France",
    "11": "Île-de-France",
    "24": "Centre-Val de Loire",
    "27": "Bourgogne-Franche-Comté",
    "28": "Normandie",
    "32": "Hauts-de-France",
    "44": "Grand Est",
    "52": "Pays de la Loire",
    "53": "Bretagne",
    "75": "Nouvelle-Aquitaine",
    "76": "Occitanie",
    "84": "Auvergne-Rhône-Alpes",
    "93": "Provence-Alpes-Côte d'Azur",
}
REVISION_LAG_DAYS = 8  # tr rows for D can be ingested up to 7 days after D


@dataclass(frozen=True)
class Window:
    forecasts: pd.DataFrame  # one file's rows per (model_version, target_date)
    actuals: pd.DataFrame  # region_code, ts_utc, y
    rte: pd.DataFrame  # ts_utc, rte_d1_mw (France)
    alerts: pd.DataFrame
    now: pd.Timestamp
    labels: pd.DataFrame = field(default_factory=pd.DataFrame)  # one row per alert issue


def _dates(first: date, last: date) -> list[date]:
    return [first + timedelta(days=k) for k in range((last - first).days + 1)]


def latest_per_version(fc: pd.DataFrame) -> pd.DataFrame:
    """Keep only the newest issue of each (model_version, target_date)."""
    if fc.empty:
        return fc
    last = fc.groupby(["model_version", "target_date"])["issued_at_utc"].transform("max")
    return fc[fc["issued_at_utc"] == last].reset_index(drop=True)


def load_window(store: Store, days: int = 14, now: pd.Timestamp | None = None) -> Window:
    now = pd.Timestamp.now(tz="UTC") if now is None else now
    today = now.tz_convert(PARIS).date()
    fc_days = _dates(today - timedelta(days=days), today + timedelta(days=1))
    rev_days = _dates(today - timedelta(days=days), today)
    fc = read_parquet_trees(store, [f"forecasts/date={d:%Y-%m-%d}/" for d in fc_days])
    nat = read_parquet_trees(store, [f"revisions/national_tr/date={d:%Y-%m-%d}/" for d in rev_days])
    reg = read_parquet_trees(store, [f"revisions/regional_tr/date={d:%Y-%m-%d}/" for d in rev_days])
    al = read_parquet_trees(store, [f"alerts/date={d:%Y-%m-%d}/" for d in fc_days])

    revisions = pd.concat([x for x in (nat, reg) if not x.empty], ignore_index=True)
    actuals = (
        as_of_load(revisions, now).rename(columns={"consumption_mw": "y"})
        if not revisions.empty
        else pd.DataFrame(columns=["region_code", "ts_utc", "y"])
    )
    rte = pd.DataFrame(columns=["ts_utc", "rte_d1_mw"])
    if not nat.empty and "prevision_j1" in nat:
        r = nat.dropna(subset=["prevision_j1"]).sort_values(["ts_utc", "ingested_at_utc"])
        r = r.drop_duplicates("ts_utc", keep="last")
        ts = pd.DatetimeIndex(r["ts_utc"])
        r = r[(ts.minute % 30 == 0)]
        rte = r[["ts_utc"]].assign(rte_d1_mw=r["prevision_j1"].astype(float).to_numpy())
    labels = read_parquet(store, "labels/incidents.parquet")  # tracker.LABELS_PATH
    if labels is None:
        labels = pd.DataFrame()
    return Window(latest_per_version(fc), actuals, rte.reset_index(drop=True), al, now, labels)


def alerts_with_labels(win: Window) -> pd.DataFrame:
    """The window's alerts with their issue link and verdict, where one exists."""
    al = win.alerts.copy()
    if al.empty:
        return al
    al["region"] = al["region_code"].map(REGION_NAMES)
    if win.labels.empty:
        return al.assign(verdict=None, issue_url=None)
    lab = win.labels[["incident_id", "verdict", "issue_url"]]
    return al.merge(lab, on="incident_id", how="left")


def production_version(fc: pd.DataFrame, preferred: str | None = None) -> str | None:
    """``preferred`` if it issued anything in the window, else the newest version issued."""
    if fc.empty:
        return None
    versions = set(fc["model_version"])
    if preferred in versions:
        return preferred
    return fc.sort_values("issued_at_utc")["model_version"].iloc[-1]


def day_frame(win: Window, target: date, region: str, production: str | None) -> pd.DataFrame:
    """One row per slot of ``target`` for ``region``: production band and median, the other
    models' medians (``q50:<version>``), the actual and, for France, RTE."""
    fc = win.forecasts[
        (win.forecasts["target_date"] == pd.Timestamp(target))
        & (win.forecasts["region_code"] == region)
    ]
    if fc.empty:
        return pd.DataFrame()
    out = None
    for version, g in fc.groupby("model_version"):
        g = g[["ts_utc", "ts_paris", "q05", "q50", "q95"]]
        if version != production:
            g = g[["ts_utc", "ts_paris", "q50"]].rename(columns={"q50": f"q50:{version}"})
        out = g if out is None else out.merge(g, on=["ts_utc", "ts_paris"], how="outer")
    act = win.actuals[win.actuals["region_code"] == region][["ts_utc", "y"]]
    out = out.merge(act, on="ts_utc", how="left")
    if region == "FR" and not win.rte.empty:
        out = out.merge(win.rte, on="ts_utc", how="left")
    return out.sort_values("ts_utc").reset_index(drop=True)


def live_scores(win: Window) -> pd.DataFrame:
    """Per model version and region, over the issued slots whose actual exists:
    MAE, MAPE, 90% coverage and the number of slots and days. RTE is a row for France."""
    fc = win.forecasts.merge(win.actuals, on=["region_code", "ts_utc"], how="inner")
    fc = fc.dropna(subset=["y", "q50"])
    rows = []
    for (version, region), g in fc.groupby(["model_version", "region_code"]):
        err = (g["y"] - g["q50"]).abs()
        inside = (g["y"] >= g["q05"]) & (g["y"] <= g["q95"])
        rows.append(
            {
                "model_version": version,
                "region_code": region,
                "region": REGION_NAMES.get(region, region),
                "days": g["target_date"].nunique(),
                "slots": len(g),
                "mae_mw": float(err.mean()),
                "mape_pct": float((err / g["y"]).mean() * 100),
                "coverage90": float(inside.mean()),
            }
        )
    fr = fc[fc["region_code"] == "FR"][["ts_utc", "y", "target_date"]].drop_duplicates("ts_utc")
    r = fr.merge(win.rte, on="ts_utc", how="inner").dropna(subset=["rte_d1_mw"])
    if len(r):
        err = (r["y"] - r["rte_d1_mw"]).abs()
        rows.append(
            {
                "model_version": "RTE prevision_j1",
                "region_code": "FR",
                "region": "France",
                "days": r["target_date"].nunique(),
                "slots": len(r),
                "mae_mw": float(err.mean()),
                "mape_pct": float((err / r["y"]).mean() * 100),
                "coverage90": np.nan,
            }
        )
    cols = ["model_version", "region_code", "region", "days", "slots", "mae_mw", "mape_pct",
            "coverage90"]  # fmt: skip
    return pd.DataFrame(rows, columns=cols)
