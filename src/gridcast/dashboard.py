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


def band_version(win: Window, target: date, region: str, production: str | None) -> str | None:
    """Whose band a day shows: production's, or on a day it did not issue (before its
    promotion), the model that did."""
    fc = win.forecasts[
        (win.forecasts["target_date"] == pd.Timestamp(target))
        & (win.forecasts["region_code"] == region)
    ]
    return production_version(fc, production)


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


# --- backtest history (ADR-0012, amended): the latest backtest, published to the archive ---
BACKTESTS = "backtests/"
BT_COLUMNS = ["model", "region_code", "ts_utc", "target_date", "y", "q05", "q50", "q95"]


def compact_backtest(points: pd.DataFrame, region: str | None = None) -> pd.DataFrame:
    """Backtest points as the dashboard reads them: float32 MW, no derived columns."""
    df = points if region is None else points.assign(region_code=region)
    df = df[BT_COLUMNS].copy()
    for c in ("y", "q05", "q50", "q95"):
        df[c] = df[c].astype("float32")
    df["model"] = df["model"].astype("category")
    df["region_code"] = df["region_code"].astype("category")
    return df.sort_values(["model", "region_code", "ts_utc"]).reset_index(drop=True)


def latest_backtest_id(store: Store) -> str | None:
    """The run ``backtests/latest.json`` names, or None before any publish."""
    import json

    raw = store.read_bytes(f"{BACKTESTS}latest.json")
    return None if raw is None else json.loads(raw)["backtest_id"]


def load_backtest(store: Store, run: str | None = None) -> tuple[pd.DataFrame, dict]:
    """A published backtest's points (national and regional) and its summary.

    ``run`` defaults to the latest; the app passes it so that its cache follows a new publish.
    """
    import json

    run = run or latest_backtest_id(store)
    if run is None:
        return pd.DataFrame(columns=BT_COLUMNS), {}
    frames = [read_parquet(store, f"{BACKTESTS}{run}/{f}.parquet") for f in ("points", "regional")]
    points = pd.concat([f for f in frames if f is not None], ignore_index=True)
    summary = json.loads(store.read_bytes(f"{BACKTESTS}{run}/summary.json") or b"{}")
    points["region_code"] = points["region_code"].astype(str)
    points["model"] = points["model"].astype(str)
    points["ts_paris"] = points["ts_utc"].dt.tz_convert(PARIS).dt.tz_localize(None)
    return points, summary


def monthly_scores(points: pd.DataFrame, region: str) -> pd.DataFrame:
    """Per model and Paris month: MAE, MAPE and 90% coverage over slots with an actual."""
    p = points[(points["region_code"] == region)].dropna(subset=["y", "q50"])
    if p.empty:
        return pd.DataFrame(columns=["model", "month", "mae_mw", "mape_pct", "coverage90"])
    err = (p["y"] - p["q50"]).abs()
    p = p.assign(
        month=p["target_date"].dt.to_period("M").dt.to_timestamp(),
        err=err,
        ape=err / p["y"] * 100,
        inside=((p["y"] >= p["q05"]) & (p["y"] <= p["q95"]))
        .astype(float)
        .where(p["q05"].notna() & p["q95"].notna()),  # RTE and point models: no band
    )
    g = p.groupby(["model", "month"], observed=True)
    out = g.agg(mae_mw=("err", "mean"), mape_pct=("ape", "mean"), coverage90=("inside", "mean"))
    return out.reset_index()


def day_notes(days: pd.Series) -> pd.Series:
    """'public holiday' / 'DST change' / '' for Paris dates (context for an incident)."""
    from gridcast.holidays import public_holidays

    hol = public_holidays()
    d = pd.to_datetime(days)
    last_sunday = (d.dt.day_of_week == 6) & (d.dt.month.isin([3, 10])) & (d.dt.day > 24)
    out = pd.Series("", index=days.index)
    out[last_sunday] = "DST change"
    out[d.dt.date.map(lambda x: x in hol)] = "public holiday"
    return out


def load_backtest_incidents(store: Store, run: str | None = None) -> pd.DataFrame:
    """The live alert rule replayed over a published backtest (default: the latest)."""
    run = run or latest_backtest_id(store)
    if run is None:
        return pd.DataFrame()
    df = read_parquet(store, f"{BACKTESTS}{run}/incidents.parquet")
    return pd.DataFrame() if df is None else df


def incident_list(alerts: pd.DataFrame) -> pd.DataFrame:
    """One row per incident, newest first: when, where, how bad, and its worst slot."""
    if alerts.empty:
        return pd.DataFrame()
    a = alerts.assign(
        region=alerts["region_code"].map(REGION_NAMES),
        gap_mw=alerts["y"] - alerts["q50"],
    )
    worst = a.loc[a.groupby("incident_id")["severity"].idxmax()].set_index("incident_id")
    g = a.groupby("incident_id")
    out = pd.DataFrame(
        {
            "start": g["ts_paris"].min(),
            "end": g["ts_paris"].max(),
            "regions": g["region"].agg(lambda s: ", ".join(sorted(set(s)))),
            "n_regions": g["region_code"].nunique(),
            "alerts": g.size(),
            "severity": g["severity"].max(),
            "side": g["side"].agg(lambda s: "/".join(sorted(set(s)))),
        }
    )
    out["worst_region_code"] = worst["region_code"]
    out["worst_region"] = worst["region"]
    out["worst_gap_mw"] = worst["gap_mw"]
    out["worst_gap_pct"] = worst["gap_mw"] / worst["q50"] * 100
    out["day"] = out["start"].dt.normalize()
    out["note"] = day_notes(out["day"]) if "note" not in a else g["note"].first()
    return out.reset_index().sort_values("start", ascending=False).reset_index(drop=True)


# Likely causes of the replayed nuclear supply incidents, from ADR-0014 (not labels yet).
SUPPLY_CAUSES = {
    "2022-03-14": "reactors shut in quick succession (2022 stress-corrosion checks)",
    "2022-07-18": "summer heat or river-temperature limits",
    "2023-01-17": "first national strike day on the 19th (z -6.5) and the 2 days before",
    "2026-06-23": "summer heat or river-temperature limits",
}


def load_supply_replay(store: Store) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """The nuclear supply detector replayed over history: (alerts, scores, meta)."""
    import json

    raw = store.read_bytes(f"{BACKTESTS}supply/meta.json")
    if raw is None:
        return pd.DataFrame(), pd.DataFrame(), {}
    al = read_parquet(store, f"{BACKTESTS}supply/alerts.parquet")
    sc = read_parquet(store, f"{BACKTESTS}supply/scores.parquet")
    if sc is not None and len(sc):
        sc["ts_paris"] = sc["ts_utc"].dt.tz_convert(PARIS).dt.tz_localize(None)
    return (
        (pd.DataFrame() if al is None else al),
        (pd.DataFrame() if sc is None else sc),
        (json.loads(raw)),
    )


def supply_incident_list(alerts: pd.DataFrame) -> pd.DataFrame:
    """One row per supply incident, newest first: its days, lowest z and deepest shortfall."""
    if alerts.empty:
        return pd.DataFrame()
    g = alerts.groupby("incident_id")
    out = pd.DataFrame(
        {
            "first_day": g["target_date"].min(),
            "last_day": g["target_date"].max(),
            "days_flagged": g.size(),
            "z": g["z"].min(),
            "shortfall_mw": g["residual_mw"].min(),
            "actual_mw": g["actual_mw"].first(),
            "expected_mw": g["expected_mw"].first(),
            "note": g["note"].first() if "note" in alerts else "",
        }
    )
    out["cause"] = (
        out["first_day"].dt.strftime("%Y-%m-%d").map(SUPPLY_CAUSES).fillna("unknown, to label")
    )
    return out.reset_index().sort_values("first_day", ascending=False).reset_index(drop=True)
