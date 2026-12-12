"""Golden-event replays for the served LightGBM pipeline, all 13 series (ADR-0011).

A replay is the alert rule run on one event day's served forecast: ``lgbm_global``, WLS
reconciliation and per-region CQR, each fitted only on what came before. The fixtures hold
that forecast and the actuals, so CI replays need neither Postgres nor boosters. What CI
checks is the alert behaviour; the forecast itself is rebuilt by ``gridcast golden-gbm
--build``:

- ``backtest`` events (2024-02 onwards): the served-pipeline points of the latest gbm
  backtest, with honest forecast weather.
- ``oracle`` events (before the weather-forecast archive starts in January 2024): one
  refit on Paris dates up to R-2, R = D - 58 days, then D-58..D scored with **observed**
  weather, so the rolling calibration window is out of sample too. Observed weather makes
  these replays optimistic about temperature; they are labelled so.

Expectations were set after looking at each replay (as in ADR-0007), not guessed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from gridcast import alerts
from gridcast import features as F

FIXTURES = Path(__file__).resolve().parents[3] / "tests" / "fixtures" / "golden_gbm"
SERVED = "lgbm_wls_cqr"
WINDOW = 56


@dataclass(frozen=True)
class GbmEvent:
    key: str
    target: date
    description: str
    source: str  # "backtest" | "oracle"
    # region -> (min, max) load alerts; regions not listed must raise none.
    expect: dict = field(default_factory=dict)
    expect_dq: tuple = ()  # regions that must raise a DQ alert
    synthetic: str | None = None  # "flatline:<region>"


EVENTS: tuple[GbmEvent, ...] = (
    GbmEvent("dst_spring_2026", date(2026, 3, 29), "Spring DST: 46 slots, no alert", "backtest"),
    GbmEvent("dst_autumn_2025", date(2025, 10, 26), "Autumn DST: no alert", "backtest"),
    GbmEvent("assumption_2025", date(2025, 8, 15), "Assumption Day, a Friday", "backtest"),
    GbmEvent(
        "cold_onset_2025",
        date(2025, 11, 18),
        "Sudden cold: forecast weather did not carry it; France and the west still page",
        "backtest",
        expect={"FR": (1, None), "52": (1, None), "53": (0, None)},
    ),
    GbmEvent(
        "flatline_synthetic",
        date(2025, 10, 14),
        "Brittany's feed frozen 14:00-16:30 Paris: a DQ alert there, no load alert anywhere",
        "backtest",
        expect_dq=("53",),
        synthetic="flatline:53",
    ),
    GbmEvent(
        "storm_ciaran_2023",
        date(2023, 11, 2),
        "Storm Ciarán: outages cut Brittany's load overnight; only Brittany pages",
        "oracle",
        expect={"53": (1, None)},
    ),
    GbmEvent(
        "cold_snap_2022",
        date(2022, 12, 12),
        "Persistent cold, carried by temperature (observed): no alert",
        "oracle",
    ),
)


def _flatline(fx: pd.DataFrame, region: str) -> pd.DataFrame:
    """Freeze ``region``'s actuals from 14:00 to 16:30 Paris (a stuck feed)."""
    fx = fx.copy()
    h = pd.DatetimeIndex(fx["ts_paris"])
    frozen = (
        (fx["region_code"] == region).to_numpy()
        & (h.hour >= 14)
        & ((h.hour < 16) | ((h.hour == 16) & (h.minute <= 30)))
    )
    fx.loc[frozen, "y"] = fx.loc[frozen, "y"].iloc[0]
    return fx


def actuals_for(event: GbmEvent, fx: pd.DataFrame) -> pd.DataFrame:
    if event.synthetic and event.synthetic.startswith("flatline:"):
        return _flatline(fx, event.synthetic.split(":", 1)[1])
    return fx


@dataclass(frozen=True)
class GbmReplay:
    key: str
    load_alerts: dict
    dq_alerts: dict
    alert_times: list
    mae_fr_mw: float
    coverage: float
    passed: bool
    reasons: list


def replay(event: GbmEvent, fx: pd.DataFrame) -> GbmReplay:
    fx = actuals_for(event, fx)
    load, dq, times = {}, {}, []
    for reg, g in fx.groupby("region_code"):
        found = alerts.evaluate(g)
        load[reg] = sum(a.kind == "load" for a in found)
        dq[reg] = sum(a.kind.startswith("dq") for a in found)
        times += [f"{a.kind}:{reg}@{a.ts_utc.tz_convert('Europe/Paris'):%H:%M}" for a in found]
    reasons = []
    for reg in sorted(load):
        lo, hi = event.expect.get(reg, (0, 0))
        if not lo <= load[reg] <= (hi if hi is not None else 10**6):
            reasons.append(f"{reg}: {load[reg]} load alerts, expected {lo}..{hi}")
        if (dq[reg] > 0) != (reg in event.expect_dq):
            want = "some" if reg in event.expect_dq else "none"
            reasons.append(f"{reg}: {dq[reg]} DQ alerts, expected {want}")
    fr = fx[fx["region_code"] == "FR"]
    return GbmReplay(
        key=event.key,
        load_alerts={k: v for k, v in load.items() if v},
        dq_alerts={k: v for k, v in dq.items() if v},
        alert_times=times,
        mae_fr_mw=float(np.nanmean(np.abs(fr["y"] - fr["q50"]))),
        coverage=float(((fx["y"] >= fx["q05"]) & (fx["y"] <= fx["q95"])).mean()),
        passed=not reasons,
        reasons=reasons,
    )


# --- building fixtures (warehouse) ------------------------------------------------------
FIXTURE_COLUMNS = ["region_code", "ts_utc", "ts_paris", "target_date", "y", "q05", "q50", "q95"]


def from_backtest(points: pd.DataFrame, target: date) -> pd.DataFrame:
    p = points[(points["model"] == SERVED) & (points["target_date"] == pd.Timestamp(target))]
    if p.empty:
        raise ValueError(f"the backtest has no {SERVED} points for {target}")
    return p[FIXTURE_COLUMNS].sort_values(["region_code", "ts_utc"], ignore_index=True)


def oracle_points(df: pd.DataFrame, target: date, num_boost_round: int = 400) -> pd.DataFrame:
    """One refit before D-58, D-58..D scored with observed weather, then WLS + CQR."""
    from gridcast.eval.gbm_backtest import GbmBacktestConfig, _points
    from gridcast.models.conformal import rolling_cqr
    from gridcast.models.gbm import QuantileGBM
    from gridcast.models.reconcile import rolling_reconcile

    cfg = GbmBacktestConfig()
    d = pd.Timestamp(target)
    r = d - pd.Timedelta(days=WINDOW + 2)
    X = F.build_features(df, "obs")
    y = F.target_ratio(df)
    usable = df["mean_d9_to_d2_mw"].notna() & df["lag_336h_mw"].notna()
    first = pd.Timestamp(cfg.train_start)
    train = usable & df["paris_date"].between(first, r - pd.Timedelta(days=2))
    score = usable & df["paris_date"].between(r, d) & X["temp"].notna()
    m = QuantileGBM(num_boost_round=num_boost_round).fit(X[train], y[train])
    pts = _points(df, score, m.predict(X[score]), "lgbm_global").drop(columns="model")
    rec = rolling_reconcile(pts, F.REGIONS[1:], cfg.reconcile, WINDOW)
    out = rolling_cqr(rec, WINDOW)
    out = out[out["target_date"] == d].dropna(subset=["q05", "q95"])
    return out[FIXTURE_COLUMNS].sort_values(["region_code", "ts_utc"], ignore_index=True)


def save(key: str, fx: pd.DataFrame, root: Path = FIXTURES) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    path = root / f"{key}.parquet"
    fx.to_parquet(path, index=False)
    return path


def load(key: str, root: Path = FIXTURES) -> pd.DataFrame:
    return pd.read_parquet(root / f"{key}.parquet")


def build(events=EVENTS, backtest_dir: Path | None = None, dsn: str | None = None) -> list[str]:
    """Re-cut the fixtures from the latest gbm backtest and the warehouse."""
    from gridcast import pg
    from gridcast.jobs import latest_backtest

    bt = Path(backtest_dir) if backtest_dir else latest_backtest(kind="gbm")
    points = pd.read_parquet(bt / "points_regional.parquet")
    mart = None
    out = []
    for e in events:
        if e.source == "backtest":
            fx = from_backtest(points, e.target)
        else:
            if mart is None:
                mart = F.load_mart(dsn or pg.dsn_from_env(), start="2020-12-10")
            fx = oracle_points(mart, e.target)
        out.append(str(save(e.key, fx)))
    return out
