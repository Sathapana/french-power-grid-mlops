"""Hourly alerting on the live track (ADR-0011): ``gridcast alert``, after every collect.

For today and yesterday (Paris), take the production model's issued forecast (any model's
latest if production issued none), join the actuals as the revision log holds them now, and
run the ADR-0005 rule (``gridcast.alerts``) per series: France and the 12 regions.

- **Which slots.** A slot is judged once its actual exists, or once it is more than
  ``MISSING_AFTER`` old without one (then it is a DQ "missing" slot). At :17 the tr feed
  holds values up to :00, so 2 h leaves room for one late collector run.
- **Incidents.** Weather and data problems hit several regions at once: on the 2024-2026
  backtest, 223 alerts over 13 series formed 108 incidents. An alert within ``COOLDOWN`` of
  the last alert of an open incident (any region, same family: load or DQ) joins it; only
  a new incident pages.
- **Append-only.** Each run commits only alerts not recorded before (key: target date,
  region, kind, slot) to ``alerts/date=D/<stamp>.parquet``, and commits nothing otherwise.
  A tr revision that later moves an actual back inside the band does not delete an alert:
  what was raised stays raised, like everything else in the archive.
"""

from __future__ import annotations

import hashlib
from datetime import date, timedelta

import pandas as pd

from gridcast import alerts
from gridcast.issue import REGIONAL_REVISIONS, REVISIONS, latest_forecast
from gridcast.store import Store, read_parquet_tree, to_parquet_bytes
from gridcast.timegrid import PARIS

ALERTS = "alerts/"
MISSING_AFTER = pd.Timedelta(hours=2)
COOLDOWN = alerts.COOLDOWN
COLUMNS = [
    "alert_id", "incident_id", "new_incident", "target_date", "region_code", "kind",
    "ts_utc", "ts_paris", "severity", "detail", "y_mw", "q05", "q50", "q95",
    "model_version", "detected_at_utc",
]  # fmt: skip


SUPPLY_COOLDOWN = pd.Timedelta(hours=36)  # a lasting outage scores on consecutive days


def family(kind: str) -> str:
    if kind.startswith("supply"):
        return "supply"
    return "dq" if kind.startswith("dq") else "load"


def cooldown(fam: str) -> pd.Timedelta:
    return SUPPLY_COOLDOWN if fam == "supply" else COOLDOWN


def alert_id(target: date, region: str, kind: str, ts: pd.Timestamp) -> str:
    key = f"{target:%Y-%m-%d}|{region}|{kind}|{pd.Timestamp(ts).isoformat()}"
    return hashlib.sha1(key.encode()).hexdigest()[:16]  # noqa: S324 - an id, not security


def actuals_now(revisions: pd.DataFrame, now: pd.Timestamp) -> pd.DataFrame:
    """region_code, ts_utc, y: the latest value of every key known at ``now``."""
    from gridcast.live_features import as_of_load

    return as_of_load(revisions, now).rename(columns={"consumption_mw": "y"})


def judged_slots(fc: pd.DataFrame, actual: pd.DataFrame, now: pd.Timestamp) -> pd.DataFrame:
    """Forecast rows of one series joined to actuals, keeping the slots that can be judged."""
    g = fc.merge(actual, on=["region_code", "ts_utc"], how="left")
    due = g["y"].notna() | (g["ts_utc"] + pd.Timedelta(minutes=30) <= now - MISSING_AFTER)
    return g[due].sort_values("ts_utc").reset_index(drop=True)


def evaluate_forecast(fc: pd.DataFrame, actual: pd.DataFrame, now: pd.Timestamp) -> pd.DataFrame:
    """Every alert the rule raises on one issued forecast (all its series) at ``now``."""
    rows = []
    for region, f in fc.groupby("region_code"):
        g = judged_slots(f, actual, now)
        if g.empty:
            continue
        by_ts = g.set_index("ts_utc")
        for a in alerts.evaluate(g):
            r = by_ts.loc[a.ts_utc]
            target = pd.Timestamp(r["target_date"]).date()
            rows.append(
                {
                    "alert_id": alert_id(target, region, a.kind, a.ts_utc),
                    "target_date": pd.Timestamp(target),
                    "region_code": region,
                    "kind": a.kind,
                    "ts_utc": a.ts_utc,
                    "ts_paris": a.ts_utc.tz_convert(PARIS).tz_localize(None),
                    "severity": a.severity,
                    "detail": a.detail,
                    "y_mw": float(r["y"]),
                    "q05": float(r["q05"]),
                    "q50": float(r["q50"]),
                    "q95": float(r["q95"]),
                    "model_version": r["model_version"],
                }
            )
    return pd.DataFrame(rows, columns=[c for c in COLUMNS if c not in _DERIVED])


_DERIVED = ("incident_id", "new_incident", "detected_at_utc")


def assign_incidents(new: pd.DataFrame, known: pd.DataFrame) -> pd.DataFrame:
    """incident_id / new_incident for ``new`` alerts, continuing ``known`` incidents.

    Within a family, alerts are taken in time order; one joins the incident whose last alert
    is less than ``COOLDOWN`` before it, otherwise it opens a new incident (its id is the
    family and the first alert's slot).
    """
    out = []
    for fam, g in new.groupby(new["kind"].map(family)):
        prev = known[known["kind"].map(family) == fam] if len(known) else known
        last = {}  # incident_id -> last alert time
        for inc, x in prev.groupby("incident_id") if len(prev) else []:
            last[inc] = x["ts_utc"].max()
        for _, row in g.sort_values("ts_utc").iterrows():
            ts = row["ts_utc"]
            gap = cooldown(fam)
            open_ = [i for i, t in last.items() if pd.Timedelta(0) <= ts - t < gap]
            near = [i for i, t in last.items() if abs(ts - t) < gap]
            match = open_ or near
            if match:
                inc, is_new = sorted(match)[0], False
            else:
                inc, is_new = f"{fam}-{ts:%Y%m%dT%H%MZ}", True
            last[inc] = max(last.get(inc, ts), ts)
            out.append({**row.to_dict(), "incident_id": inc, "new_incident": is_new})
    return pd.DataFrame(out)


def supply_alerts(national: pd.DataFrame, now: pd.Timestamp, targets: list[date]) -> pd.DataFrame:
    """ADR-0014: nuclear output far below what availability and residual demand imply."""
    from gridcast import supply

    grid = supply.latest_values(national, now)
    rows = []
    for a in supply.detect(grid, days=targets):
        target = a.ts_utc.tz_convert(PARIS).date()
        rows.append(
            {
                "alert_id": alert_id(target, "FR", supply.KIND, a.ts_utc),
                "target_date": pd.Timestamp(target),
                "region_code": "FR",
                "kind": supply.KIND,
                "ts_utc": a.ts_utc,
                "ts_paris": a.ts_utc.tz_convert(PARIS).tz_localize(None),
                "severity": a.severity,
                "detail": a.detail,
                "y_mw": a.actual_mw,
                "q05": float("nan"),
                "q50": a.expected_mw,
                "q95": float("nan"),
                "model_version": supply.VERSION,
            }
        )
    return pd.DataFrame(rows, columns=[c for c in COLUMNS if c not in _DERIVED])


def known_alerts(store: Store, targets: list[date]) -> pd.DataFrame:
    frames = [read_parquet_tree(store, f"{ALERTS}date={d:%Y-%m-%d}/") for d in targets]
    frames = [f for f in frames if not f.empty]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=COLUMNS)


def run(store: Store, production_version: str | None, now: pd.Timestamp | None = None) -> dict:
    """Evaluate today's and yesterday's forecasts; commit and report the new alerts."""
    now = pd.Timestamp.now(tz="UTC") if now is None else now
    today = now.tz_convert(PARIS).date()
    targets = [today - timedelta(days=1), today]
    national = read_parquet_tree(store, REVISIONS)
    revisions = pd.concat(
        [national, read_parquet_tree(store, REGIONAL_REVISIONS)], ignore_index=True
    )
    actual = actuals_now(revisions, now) if not revisions.empty else None
    found, used = [], {}
    for d in targets:
        fc = latest_forecast(store, d, version=production_version) if production_version else None
        fc = fc if fc is not None else latest_forecast(store, d)
        if fc is None or actual is None:
            used[str(d)] = None
            continue
        used[str(d)] = str(fc["model_version"].iloc[0])
        found.append(evaluate_forecast(fc, actual, now))
    if not national.empty and "nucleaire" in national:
        found.append(supply_alerts(national, now, targets))
    found = [f for f in found if not f.empty]
    known = known_alerts(store, [*targets, targets[0] - timedelta(days=1)])
    new = pd.concat(found, ignore_index=True) if found else pd.DataFrame()
    if len(new) and len(known):
        new = new[~new["alert_id"].isin(set(known["alert_id"]))]
    summary = {"now_utc": str(now), "forecasts": used, "new_alerts": 0, "new_incidents": 0}
    if not len(new):
        return summary
    new = assign_incidents(new, known).assign(detected_at_utc=now)[COLUMNS]
    stamp = now.strftime("%Y%m%dT%H%M%SZ")
    files = {
        f"{ALERTS}date={pd.Timestamp(d):%Y-%m-%d}/{stamp}.parquet": to_parquet_bytes(g)
        for d, g in new.groupby("target_date")
    }
    pages = new[new["new_incident"]]
    store.commit(files, f"alerts {stamp}: {len(new)} new, {len(pages)} new incidents")
    summary.update(
        new_alerts=len(new),
        new_incidents=len(pages),
        pages=[
            f"{r.incident_id}: {r.kind} {r.region_code} at {r.ts_paris:%Y-%m-%d %H:%M} Paris "
            f"({r.detail}, severity {r.severity:.2f})"
            for r in pages.itertuples()
        ],
        paths=sorted(files),
    )
    return summary
