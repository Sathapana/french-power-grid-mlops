"""How much of the Level 1 error is weather? A sizing check before any Level 2 model (ADR-0008).

1. Forecast skill: national temperature, Open-Meteo 1-/2-day lead and the honest lead-matched
   forecast against Météo-France observations.
2. Signal: MSTL's national error against the temperature change it cannot see, i.e. the
   slot's temperature minus the mean of days D-9..D-2 (MSTL learns from the recent past).
   A linear correction is fitted on 2024 and scored on 2025+, once with the honest forecast
   and once with observed ("oracle") temperature. This bounds what a weather-aware model can
   gain; it is not that model.

Usage: uv run python scripts/weather_signal.py [backtest_dir]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import psycopg

from gridcast.jobs import latest_backtest
from gridcast.pg import dsn_from_env


def main() -> None:
    bt = Path(sys.argv[1]) if len(sys.argv) > 1 else latest_backtest()
    pts = pd.read_parquet(bt / "points.parquet")
    pts = pts[pts["model"].isin(["mstl", "rte_d1"])]
    with psycopg.connect(dsn_from_env()) as c:
        wx = pd.read_sql(
            "select ts_utc, temp_obs_c, temp_fc_c, temp_fc_d1_c, temp_fc_d2_c, fc_lead_days "
            "from intermediate.int_weather_features where region_code = 'FR' "
            "and ts_utc >= '2023-12-01'",
            c,
        )
    wx["ts_utc"] = pd.to_datetime(wx["ts_utc"], utc=True)
    out: dict = {"backtest": bt.name}

    # 1. forecast skill
    s = wx[wx["ts_utc"] >= "2024-02-01"].dropna(subset=["temp_obs_c", "temp_fc_c"])
    out["temp_mae_c"] = {
        k: round(float((s[c] - s["temp_obs_c"]).abs().mean()), 2)
        for k, c in [
            ("lead_1d", "temp_fc_d1_c"),
            ("lead_2d", "temp_fc_d2_c"),
            ("honest", "temp_fc_c"),
        ]
    }
    out["temp_bias_c_honest"] = round(float((s["temp_fc_c"] - s["temp_obs_c"]).mean()), 2)

    # 2. signal: temperature change vs the recent past MSTL learns from
    w = wx.set_index("ts_utc").sort_index()
    daily_obs = w["temp_obs_c"].tz_convert("Europe/Paris").resample("D").mean()
    ref = daily_obs.shift(2).rolling(8, min_periods=6).mean()  # days D-9..D-2
    m = pts[pts["model"] == "mstl"].merge(wx, on="ts_utc", how="inner")
    m["paris_day"] = m["ts_utc"].dt.tz_convert("Europe/Paris").dt.normalize()
    m["ref_c"] = m["paris_day"].map(ref)
    m["err"] = m["y"] - m["q50"]
    m = m.dropna(subset=["err", "ref_c", "temp_obs_c", "temp_fc_c"])
    train = m[m["ts_utc"] < "2025-01-01"]
    test = m[m["ts_utc"] >= "2025-01-01"]
    out["test_period"] = f"{test['ts_utc'].min():%Y-%m-%d} .. {test['ts_utc'].max():%Y-%m-%d}"
    out["mstl_test_mae_mw"] = round(float(test["err"].abs().mean()))
    rte = pts[pts["model"] == "rte_d1"].set_index("ts_utc")
    tr = rte.loc[rte.index.intersection(test["ts_utc"])]
    out["rte_test_mae_mw"] = round(float((tr["y"] - tr["q50"]).abs().mean()))

    def fit(col: str) -> dict:
        def design(d):
            dt = d[col] - d["ref_c"]
            hdd = np.maximum(15 - d[col], 0) - np.maximum(15 - d["ref_c"], 0)
            return np.column_stack([dt, hdd, np.ones(len(d))])

        coef, *_ = np.linalg.lstsq(design(train), train["err"].to_numpy(), rcond=None)
        resid = test["err"].to_numpy() - design(test) @ coef
        return {
            "corrected_mae_mw": round(float(np.abs(resid).mean())),
            # below 15 C, d(err)/dT = dT coef - HDD coef: the extra error per degree colder
            # than the recent past that MSTL leaves on the table
            "missed_gw_per_c_colder": round(float((coef[1] - coef[0]) / 1000), 2),
        }

    out["with_honest_forecast"] = fit("temp_fc_c")
    out["with_observed_oracle"] = fit("temp_obs_c")
    corr = test["err"].corr(test["temp_fc_c"] - test["ref_c"])
    out["corr_err_vs_dT_honest"] = round(float(corr), 3)

    dest = Path("data/analysis/weather_signal.json")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
