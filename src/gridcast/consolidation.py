"""Monthly reconciliation of the live (tr) track against RTE's consolidated data (ADR-0016).

Everything live is judged on ``tr``: RTE's real-time figures, overwritten in place, which the
collector snapshots every hour. Months later RTE publishes consolidated figures
(``eco2mix-*-cons-def``, nature "Données consolidées"). Once a whole month is consolidated,
this job answers three questions for it:

1. **Revisions.** How far were the first tr value (the earliest snapshot of a slot) and the
   latest tr value from the consolidated one? MAE, bias, 95th percentile, per series.
2. **Scores.** How different are the issued forecasts' MAE and coverage when scored on tr
   (the live track) and on consolidated data (the truth)?
3. **Alerts.** Which alerts raised on tr does the rule still raise on consolidated data?
   An alert that vanishes points at the data, not the grid (``upstream_data_glitch``).

- **Archive:** the consolidated month goes to ``consolidated/<dataset>/month=YYYY-MM.parquet``.
- **Report:** ``reports/reconcile/month=YYYY-MM.json``.
- **Due months:** a month is due once ODRÉ's consolidated data covers its last slot and no
  report exists. Each month costs 1 records call and 1 export per dataset (about 3,000
  national rows at 15 min and 18,000 regional rows at 30 min).

**Caveat for September to November 2026.** The collector started on 2026-12-09, and its first
run copied the whole tr window. For those months the archive holds one late vintage, not the
first published value. Only slots first seen after the collector began running hourly
(``first_lag`` small) measure first-publication error; the report says how many there are.
"""

from __future__ import annotations

import io

import numpy as np
import pandas as pd

from gridcast import alerts
from gridcast.ingest.normalize import normalize
from gridcast.ingest.odre import DATASETS
from gridcast.issue import REGIONAL_REVISIONS, REVISIONS, issued_history
from gridcast.store import Store, read_parquet_tree, read_parquet_trees, to_parquet_bytes
from gridcast.timegrid import PARIS

CONSOLIDATED = "Données consolidées"
REPORTS = "reports/reconcile/"
PROMPT_LAG = pd.Timedelta(hours=3)  # a first snapshot this soon after the slot is "first"
SOURCES = {"national_cons_def": REVISIONS, "regional_cons_def": REGIONAL_REVISIONS}


def month_bounds(month: str) -> tuple[pd.Timestamp, pd.Timestamp]:
    """UTC [start, end) of a Paris calendar month 'YYYY-MM'."""
    start = pd.Timestamp(f"{month}-01").tz_localize(PARIS)
    end = (start.tz_localize(None) + pd.offsets.MonthBegin(1)).tz_localize(PARIS)
    return start.tz_convert("UTC"), end.tz_convert("UTC")


def vintages(revisions: pd.DataFrame, start, end) -> pd.DataFrame:
    """Per (series, half-hour slot): first and latest tr value and when each was seen."""
    r = revisions[(revisions["ts_utc"] >= start) & (revisions["ts_utc"] < end)]
    r = r.dropna(subset=["consommation"])
    r = r[pd.DatetimeIndex(r["ts_utc"]).minute % 30 == 0]
    if r.empty:
        return pd.DataFrame(
            columns=["region_code", "ts_utc", "y_first", "first_seen", "y_latest", "versions"]
        )
    r = r.sort_values(["region_code", "ts_utc", "ingested_at_utc"])
    g = r.groupby(["region_code", "ts_utc"])
    out = g.agg(
        y_first=("consommation", "first"),
        first_seen=("ingested_at_utc", "first"),
        y_latest=("consommation", "last"),
        versions=("consommation", "nunique"),
    )
    return out.reset_index()


def consolidated(raw_frames: list[pd.DataFrame]) -> pd.DataFrame:
    """Normalized cons-def rows -> region_code, ts_utc, y_cons (consolidated only)."""
    df = pd.concat(raw_frames, ignore_index=True)
    df = df[df["nature"] == CONSOLIDATED].dropna(subset=["consommation"])
    df = df[pd.DatetimeIndex(df["ts_utc"]).minute % 30 == 0]
    out = df[["region_code", "ts_utc", "consommation"]].rename(columns={"consommation": "y_cons"})
    return out.drop_duplicates(["region_code", "ts_utc"]).reset_index(drop=True)


def revision_report(vint: pd.DataFrame, cons: pd.DataFrame) -> list[dict]:
    m = vint.merge(cons, on=["region_code", "ts_utc"], how="inner")
    rows = []
    for reg, g in m.groupby("region_code"):
        e_first = g["y_first"] - g["y_cons"]
        e_latest = g["y_latest"] - g["y_cons"]
        prompt = g[(g["first_seen"] - g["ts_utc"]) <= PROMPT_LAG]
        e_prompt = prompt["y_first"] - prompt["y_cons"]
        rows.append(
            {
                "region_code": reg,
                "slots": len(g),
                "first_mae_mw": float(e_first.abs().mean()),
                "first_bias_mw": float(e_first.mean()),
                "first_p95_abs_mw": float(e_first.abs().quantile(0.95)),
                "latest_mae_mw": float(e_latest.abs().mean()),
                "latest_bias_mw": float(e_latest.mean()),
                "first_mape_pct": float((e_first.abs() / g["y_cons"]).mean() * 100),
                "revised_share": float((g["versions"] > 1).mean()),
                "prompt_slots": len(prompt),
                "prompt_first_mae_mw": float(e_prompt.abs().mean()) if len(prompt) else np.nan,
            }
        )
    return rows


def score_report(fc: pd.DataFrame, vint: pd.DataFrame, cons: pd.DataFrame) -> list[dict]:
    """Issued forecasts scored on tr (latest) and on consolidated data, per version/series."""
    m = fc.merge(vint[["region_code", "ts_utc", "y_latest"]], on=["region_code", "ts_utc"])
    m = m.merge(cons, on=["region_code", "ts_utc"])
    rows = []
    for (version, reg), g in m.groupby(["model_version", "region_code"]):
        out = {"model_version": version, "region_code": reg, "slots": len(g)}
        for name, y in (("tr", g["y_latest"]), ("cons", g["y_cons"])):
            out[f"mae_{name}_mw"] = float((y - g["q50"]).abs().mean())
            out[f"coverage_{name}"] = float(((y >= g["q05"]) & (y <= g["q95"])).mean())
        out["mae_gap_mw"] = out["mae_cons_mw"] - out["mae_tr_mw"]
        rows.append(out)
    return rows


def alert_report(
    recorded: pd.DataFrame,
    fc: pd.DataFrame,
    cons: pd.DataFrame,
    start: pd.Timestamp | None = None,
    end: pd.Timestamp | None = None,
) -> dict:
    """Recorded load alerts that the rule still raises when actuals are consolidated."""
    if len(recorded):
        if start is not None:
            recorded = recorded[recorded["ts_utc"] >= start]
        if end is not None:
            recorded = recorded[recorded["ts_utc"] < end]
    load = recorded[recorded["kind"] == "load"] if len(recorded) else recorded
    if load.empty:
        return {"load_alerts": 0, "kept": 0, "vanished": []}
    kept, vanished = 0, []
    for (version, reg, day), a in load.groupby(["model_version", "region_code", "target_date"]):
        f = fc[
            (fc["model_version"] == version)
            & (fc["region_code"] == reg)
            & (fc["target_date"] == day)
        ]
        g = f.merge(cons.rename(columns={"y_cons": "y"}), on=["region_code", "ts_utc"])
        again = {x.ts_utc for x in alerts.evaluate(g) if x.kind == "load"} if len(g) else set()
        for r in a.itertuples():
            if r.ts_utc in again:
                kept += 1
            else:
                vanished.append({"alert_id": r.alert_id, "incident_id": r.incident_id})
    return {"load_alerts": len(load), "kept": kept, "vanished": vanished}


def issued_versions(store: Store, start, end) -> list[str]:
    """Every model version with a forecast file for a Paris date in [start, end)."""
    days = pd.date_range(start.tz_convert(PARIS).date(), end.tz_convert(PARIS).date())
    keep = {f"date={d:%Y-%m-%d}" for d in days[:-1]} if len(days) > 1 else set()
    out = set()
    for p in store.list("forecasts/"):
        parts = p.split("/")
        if len(parts) == 3 and parts[1] in keep and "__" in parts[2]:
            out.add(parts[2].split("__")[0])
    return sorted(out)


def reconcile_month(
    store: Store, month: str, cons_frames: list[pd.DataFrame], versions: list[str] | None = None
) -> dict:
    start, end = month_bounds(month)
    versions = issued_versions(store, start, end) if versions is None else versions
    revisions = pd.concat(
        [read_parquet_tree(store, REVISIONS), read_parquet_tree(store, REGIONAL_REVISIONS)],
        ignore_index=True,
    )
    if revisions.empty:
        revisions = pd.DataFrame(
            columns=["region_code", "ts_utc", "ingested_at_utc", "consommation"]
        )
    vint = vintages(revisions, start, end)
    cons = consolidated(cons_frames)
    cons = cons[(cons["ts_utc"] >= start) & (cons["ts_utc"] < end)]
    last = (end - pd.Timedelta(seconds=1)).tz_convert(PARIS).date()
    days = (end - start).days + 1
    frames = [issued_history(store, v, last, days) for v in versions]
    frames = [f for f in frames if not f.empty]
    fc = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    if len(fc):
        fc = fc[(fc["ts_utc"] >= start) & (fc["ts_utc"] < end)]
    recorded = read_parquet_trees_month(store, start, end)
    return {
        "month": month,
        "versions": versions,
        "consolidated_slots": len(cons),
        "tr_slots": len(vint),
        "matched_slots": len(vint.merge(cons, on=["region_code", "ts_utc"])),
        "revisions": revision_report(vint, cons),
        "scores": score_report(fc, vint, cons) if len(fc) else [],
        "alerts": (
            alert_report(recorded, fc, cons, start=start, end=end)
            if len(fc)
            else {"load_alerts": 0}
        ),
    }


def read_parquet_trees_month(store: Store, start, end) -> pd.DataFrame:
    days = pd.date_range(
        start.tz_convert(PARIS).date(), end.tz_convert(PARIS).date(), inclusive="left"
    )
    return read_parquet_trees(store, [f"alerts/date={d:%Y-%m-%d}/" for d in days])


# --- fetching (one records call + one export per dataset) ------------------------------
def consolidated_until(http) -> pd.Timestamp:
    """Last consolidated slot ODRÉ publishes (national dataset)."""
    ds = DATASETS["national_cons_def"].dataset_id
    url = f"https://odre.opendatasoft.com/api/explore/v2.1/catalog/datasets/{ds}/records"
    r = http.get(
        url, params={"select": "max(date_heure) as last", "where": f"nature = '{CONSOLIDATED}'"}
    )
    r.raise_for_status()
    return pd.Timestamp(r.json()["results"][0]["last"]).tz_convert("UTC")


def fetch_month(client, month: str) -> dict[str, pd.DataFrame]:
    start, end = month_bounds(month)
    where = (
        f"date_heure >= date'{start:%Y-%m-%dT%H:%M:%SZ}' "
        f"and date_heure < date'{end:%Y-%m-%dT%H:%M:%SZ}'"
    )
    out = {}
    for key in SOURCES:
        ds = DATASETS[key]
        raw, _ = client.export_parquet(ds.dataset_id, where=where)
        out[key] = normalize(pd.read_parquet(io.BytesIO(raw)), ds.scope)
    return out


def due_months(store: Store, until: pd.Timestamp, first: str = "2026-09") -> list[str]:
    """Months from ``first`` whose last slot is consolidated and that have no report."""
    done = {p.split("month=")[1][:7] for p in store.list(REPORTS) if "month=" in p}
    out = []
    month = pd.Period(first, "M")
    while True:
        start, end = month_bounds(str(month))
        if end - pd.Timedelta(minutes=30) > until:
            return out
        if str(month) not in done:
            out.append(str(month))
        month += 1


def run(store: Store, client, http, months: list[str] | None = None):
    import json

    until = consolidated_until(http)
    todo = months or due_months(store, until)
    results = []
    for month in todo:
        frames = fetch_month(client, month)
        report = reconcile_month(store, month, list(frames.values()))
        files = {
            f"consolidated/{k}/month={month}.parquet": to_parquet_bytes(v)
            for k, v in frames.items()
        }
        files[f"{REPORTS}month={month}.json"] = json.dumps(report, indent=1, default=str).encode()
        store.commit(files, f"reconcile {month}: tr vs consolidated")
        results.append({k: report[k] for k in ("month", "consolidated_slots", "matched_slots")})
    return {"consolidated_until_utc": str(until), "months": results}
