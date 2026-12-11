"""Break a LightGBM backtest's national error down by season and special days (ADR-0009).

Usage: uv run python scripts/gbm_report.py [data/backtest/<gbm id>]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

from gridcast.features import _bridge_days
from gridcast.holidays import public_holidays

MODELS = ["lgbm_wls_cqr", "lgbm_global", "mstl", "rte_d1"]
BANDED = ["lgbm_wls_cqr", "mstl"]  # 90% coverage reported for these


def latest_gbm(root: Path = Path("data/backtest")) -> Path:
    runs = [p.parent for p in root.glob("*/summary.json") if '"kind": "gbm"' in p.read_text()]
    return sorted(runs)[-1]


def main() -> None:
    d = Path(sys.argv[1]) if len(sys.argv) > 1 else latest_gbm()
    pts = pd.read_parquet(d / "points.parquet")
    pts = pts[pts["model"].isin(MODELS)].dropna(subset=["y", "q50"])
    common = set.intersection(*(set(g["ts_utc"]) for _, g in pts.groupby("model")))
    pts = pts[pts["ts_utc"].isin(common)].copy()
    day = pd.to_datetime(pts["target_date"]).dt.normalize()
    hol = {pd.Timestamp(h) for h in public_holidays()}
    md = day.dt.month * 100 + day.dt.day
    groups = {
        "all": pd.Series(True, index=pts.index),
        "winter (Dec-Feb)": day.dt.month.isin([12, 1, 2]),
        "summer (Jun-Aug)": day.dt.month.isin([6, 7, 8]),
        "public holidays": day.isin(hol),
        "bridge days": day.isin(_bridge_days(hol)),
        "Christmas week (24 Dec-1 Jan)": (md >= 1224) | (md == 101),
    }
    pts["abs_err"] = (pts["y"] - pts["q50"]).abs()
    pts["inside"] = (pts["y"] >= pts["q05"]) & (pts["y"] <= pts["q95"])
    rows = {}
    for name, mask in groups.items():
        g = pts[mask.to_numpy()]
        cov = g[g["model"].isin(BANDED)].groupby("model")["inside"].mean().round(3)
        rows[name] = {
            **g.groupby("model")["abs_err"].mean().round().astype(int).reindex(MODELS).to_dict(),
            **{f"cov_{m}": float(cov.get(m, float("nan"))) for m in BANDED},
            "days": int(g["target_date"].nunique()),
        }
    table = pd.DataFrame(rows).T[[*MODELS, *(f"cov_{m}" for m in BANDED), "days"]]
    print(table.to_string())
    (d / "report.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
