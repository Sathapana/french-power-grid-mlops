"""Rolling-origin backtest, national level, historical track (ADR-0004, ADR-0007).

One origin per Paris date D, issued at D-1 12:00 Paris, using only values timestamped
before then. Values come from ``int_grid_latest``, i.e. the consolidated vintage, so this
is the "consolidated inputs (optimistic)" track; the honest live-shadow track is scored
from issued forecasts once they exist. No weather is used yet (Level 2), so every result
is tagged ``weather=none``.

Models:
- ``persistence_168h`` and ``mstl`` are refit here, banded by ``intervals.rolling_bands``;
- ``calendar_band`` (q05/q50/q95) and ``rte_d1`` (point only) come from mart_baselines.
"""

from __future__ import annotations

import json
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from gridcast.eval import metrics
from gridcast.models import build
from gridcast.models.intervals import rolling_bands

REFIT_MODELS = ("persistence_168h", "mstl")
LIVE_CAPABLE = REFIT_MODELS  # calendar_band needs 3 years of history; rte_d1 is not ours
EXPERIMENT = "gridcast-day-ahead"
WINDOW_DAYS = 28


@dataclass(frozen=True)
class BacktestConfig:
    start: date
    end: date
    models: tuple[str, ...] = REFIT_MODELS
    window_days: int = WINDOW_DAYS
    workers: int = max(1, (os.cpu_count() or 2) - 1)
    track: str = "historical"
    weather: str = "none"


def load_national(dsn: str) -> tuple[pd.Series, pd.DataFrame]:
    """National actuals (UTC-indexed) and the mart baselines, from the warehouse."""
    import psycopg

    with psycopg.connect(dsn) as conn, conn.cursor() as cur:
        cur.execute(
            "select ts_utc, consumption_mw from intermediate.int_grid_latest "
            "where region_code = 'FR' order by ts_utc"
        )
        actual = pd.DataFrame(cur.fetchall(), columns=["ts_utc", "y"])
        cur.execute(
            "select ts_utc, rte_d1_mw, cal_band_q05_mw, cal_band_q50_mw, cal_band_q95_mw "
            "from marts.mart_baselines where region_code = 'FR' order by ts_utc"
        )
        base = pd.DataFrame(
            cur.fetchall(), columns=["ts_utc", "rte_d1", "cal_q05", "cal_q50", "cal_q95"]
        )
    actual["ts_utc"] = pd.to_datetime(actual["ts_utc"], utc=True)
    base["ts_utc"] = pd.to_datetime(base["ts_utc"], utc=True)
    return actual.set_index("ts_utc")["y"].astype(float), base.astype(
        {c: float for c in base.columns if c != "ts_utc"}
    )


# --- worker side (one process per core; the history is shipped once per worker) -------
_HISTORY: pd.Series | None = None


def _init_worker(history: pd.Series) -> None:
    global _HISTORY
    _HISTORY = history


def _forecast_one(args: tuple[str, dict, date]) -> pd.DataFrame | None:
    from gridcast.forecast import forecast_day

    name, params, target = args
    try:
        out = forecast_day(build(name, **params), _HISTORY, target)
    except ValueError:
        return None  # not enough history before this origin
    return out.assign(model=name)


def refit_points(
    history: pd.Series, models: dict[str, dict], dates: list[date], workers: int
) -> pd.DataFrame:
    tasks = [(name, params, d) for name, params in models.items() for d in dates]
    if workers <= 1:
        _init_worker(history)
        frames = [_forecast_one(t) for t in tasks]
    else:
        with ProcessPoolExecutor(workers, initializer=_init_worker, initargs=(history,)) as ex:
            frames = list(ex.map(_forecast_one, tasks, chunksize=8))
    frames = [f for f in frames if f is not None]
    return pd.concat(frames, ignore_index=True)


def add_bands(points: pd.DataFrame, window_days: int) -> pd.DataFrame:
    """Attach q05/q95 from each model's own previous ``window_days`` of errors."""
    out = []
    for _, g in points.groupby("model"):
        bands = rolling_bands(g, window_days)
        lo = {d: np.nan if b is None else b.lo for d, b in bands.items()}
        hi = {d: np.nan if b is None else b.hi for d, b in bands.items()}
        g = g.copy()
        g["q05"] = g["q50"] * (1 + g["target_date"].map(lo).astype(float))
        g["q95"] = g["q50"] * (1 + g["target_date"].map(hi).astype(float))
        out.append(g)
    return pd.concat(out, ignore_index=True)


def mart_models(base: pd.DataFrame, slots: pd.DataFrame) -> pd.DataFrame:
    """calendar_band and rte_d1 rows on the same target slots as the refit models."""
    b = slots.merge(base, on="ts_utc", how="left")
    keep = ["target_date", "ts_utc", "ts_paris", "y"]
    cal = b[keep].assign(
        model="calendar_band", q05=b["cal_q05"], q50=b["cal_q50"], q95=b["cal_q95"]
    )
    rte = b[keep].assign(model="rte_d1", q05=np.nan, q50=b["rte_d1"], q95=np.nan)
    return pd.concat([cal, rte], ignore_index=True)


def score(points: pd.DataFrame) -> dict[str, dict]:
    """Per-model metrics on the slots every model covers (a fair, common sample)."""
    usable = points.dropna(subset=["y", "q50", "q05", "q95"])
    usable = usable[usable["model"] != "rte_d1"]
    common = set.intersection(*(set(g["ts_utc"]) for _, g in usable.groupby("model")))
    rte = points[(points["model"] == "rte_d1") & points["ts_utc"].isin(common)]
    rte_mae = metrics.mae(rte["y"], rte["q50"])
    out = {}
    for name, g in points[points["ts_utc"].isin(common)].groupby("model"):
        m = metrics.summarize(g["y"], g["q05"], g["q50"], g["q95"])
        m["mae_ratio_vs_rte"] = m["mae_mw"] / rte_mae
        m["n_slots"] = len(g)
        m["n_days"] = g["target_date"].nunique()
        out[name] = m
    return out


def run(
    cfg: BacktestConfig, history: pd.Series, base: pd.DataFrame, params: dict[str, dict] | None
) -> tuple[pd.DataFrame, dict]:
    """Backtest every model in ``cfg``; returns (per-slot points, summary)."""
    params = params or {}
    warmup = cfg.window_days + 2
    dates = [cfg.start + timedelta(days=i) for i in range(-warmup, (cfg.end - cfg.start).days + 1)]
    refit = {m: params.get(m, {}) for m in cfg.models if m in REFIT_MODELS}
    pts = refit_points(history, refit, dates, cfg.workers)
    pts["y"] = history.reindex(pts["ts_utc"]).to_numpy()
    pts = add_bands(pts, cfg.window_days)
    slots = pts[pts["model"] == next(iter(refit))][["target_date", "ts_utc", "ts_paris", "y"]]
    pts = pd.concat([pts, mart_models(base, slots)], ignore_index=True)
    pts = pts[pts["target_date"] >= pd.Timestamp(cfg.start)].reset_index(drop=True)

    scores = score(pts)
    live = {k: v for k, v in scores.items() if k in LIVE_CAPABLE}
    champion = min(live, key=lambda k: live[k]["pinball_mw"])
    summary = {
        "backtest_id": datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ"),
        "config": {**cfg.__dict__, "start": str(cfg.start), "end": str(cfg.end)},
        "params": {m: build(m, **refit.get(m, {})).params() for m in refit},
        "metrics": scores,
        "champion": champion,
    }
    return pts, summary


def save(points: pd.DataFrame, summary: dict, out_root: Path) -> Path:
    out = out_root / summary["backtest_id"]
    out.mkdir(parents=True, exist_ok=True)
    points.to_parquet(out / "points.parquet", index=False)
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    return out


def log_to_mlflow(summary: dict, out_dir: Path, tracking_uri: str) -> list[str]:
    """One MLflow run per model, tagged with track and weather type."""
    import contextlib
    import sys

    import mlflow

    # MLflow prints "View run ..." lines to stdout; keep stdout for the CLI's JSON.
    with contextlib.redirect_stdout(sys.stderr):
        return _log_runs(summary, out_dir, tracking_uri, mlflow)


def _log_runs(summary: dict, out_dir: Path, tracking_uri: str, mlflow) -> list[str]:
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(EXPERIMENT)
    cfg = summary["config"]
    run_ids = []
    for name, m in summary["metrics"].items():
        with mlflow.start_run(run_name=f"{name}-{summary['backtest_id']}") as r:
            mlflow.set_tags(
                {
                    "model": name,
                    "track": cfg["track"],
                    "weather": cfg["weather"],
                    "backtest_id": summary["backtest_id"],
                    "champion": str(name == summary["champion"]).lower(),
                    "level": "national",
                }
            )
            mlflow.log_params(
                {
                    "start": cfg["start"],
                    "end": cfg["end"],
                    "window_days": cfg["window_days"],
                    **{f"model.{k}": v for k, v in summary["params"].get(name, {}).items()},
                }
            )
            mlflow.log_metrics({k: float(v) for k, v in m.items()})
            mlflow.log_artifact(str(out_dir / "summary.json"))
            run_ids.append(r.info.run_id)
    return run_ids
