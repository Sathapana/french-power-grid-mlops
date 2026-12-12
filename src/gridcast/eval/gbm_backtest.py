"""Backtest of the LightGBM quantile models with honest weather (ADR-0009).

Protocol:
- **Refits** every ``refit_months`` (default 3) at the first day R of the period. Training
  rows: Paris dates from ``train_start`` (2021-01-01, after the 2020 lockdowns) up to R-2,
  the last complete day at the first issue that uses the model (R-1 12:00 Paris).
  Temperatures in training are observations.
- **Scoring** on every day of the period with that frozen model, temperatures from the
  forecast an issue could have used (``temp_fc_c``). Weather track: honest. Load inputs
  (lags, scale) come from consolidated values, so the load track stays "historical",
  like MSTL's.
- Models: ``lgbm_global`` (one model, 12 regions + France, scale-free target),
  ``lgbm_national`` (France rows only), ``lgbm_bottom_up`` (France = sum of the 12 regional
  q50s from lgbm_global; point only).
- Post-processing (ADR-0010), on rolling windows of past errors only:
  ``lgbm_global_cqr`` (raw q50, conformalized q05/q95 per region) and ``lgbm_wls_cqr``
  (WLS-reconciled so France = sum of regions, then conformalized): the serving pipeline.

France is compared with MSTL, persistence, the calendar band and RTE on common slots, using
an existing MSTL backtest's points.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from gridcast import features as F
from gridcast.eval import metrics
from gridcast.eval.backtest import score
from gridcast.models.conformal import rolling_cqr
from gridcast.models.gbm import QuantileGBM
from gridcast.models.reconcile import rolling_reconcile


@dataclass(frozen=True)
class GbmBacktestConfig:
    start: date = date(2024, 2, 1)
    end: date = date(2026, 11, 30)
    train_start: date = date(2021, 1, 1)
    refit_months: int = 3
    num_boost_round: int = 400
    track: str = "historical"
    weather: str = "forecast_honest"
    reconcile: str = "wls"
    calib_window_days: int = 56


def refit_dates(cfg: GbmBacktestConfig) -> list[pd.Timestamp]:
    return list(pd.date_range(cfg.start, cfg.end, freq=f"{cfg.refit_months}MS")) or [
        pd.Timestamp(cfg.start)
    ]


def _points(df: pd.DataFrame, rows, pred: pd.DataFrame, model: str) -> pd.DataFrame:
    scale = df.loc[rows, "mean_d9_to_d2_mw"]
    out = df.loc[rows, ["region_code", "ts_utc", "ts_paris", "paris_date", "consumption_mw"]]
    out = out.rename(columns={"paris_date": "target_date", "consumption_mw": "y"})
    for q in ("q05", "q50", "q95"):
        out[q] = pred[q].to_numpy() * scale.to_numpy()
    return out.assign(model=model)


def run(cfg: GbmBacktestConfig, df: pd.DataFrame, log=print) -> tuple[pd.DataFrame, list]:
    """Per-slot points for every region and model, plus per-refit feature importances."""
    X_obs = F.build_features(df, "obs")
    X_fc = F.build_features(df, "fc")
    y = F.target_ratio(df)
    usable = df["mean_d9_to_d2_mw"].notna() & df["lag_336h_mw"].notna()
    starts = refit_dates(cfg)
    ends = [*starts[1:], pd.Timestamp(cfg.end) + pd.Timedelta(days=1)]
    frames, importances = [], []
    for r, nxt in zip(starts, ends, strict=True):
        train = (
            usable
            & (df["paris_date"] >= pd.Timestamp(cfg.train_start))
            & (df["paris_date"] <= r - pd.Timedelta(days=2))
        )
        test = usable & (df["paris_date"] >= r) & (df["paris_date"] < nxt)
        test &= X_fc["temp"].notna()
        for name, scope in (("lgbm_global", None), ("lgbm_national", "FR")):
            tr = train if scope is None else train & (df["region_code"] == scope)
            te = test if scope is None else test & (df["region_code"] == scope)
            m = QuantileGBM(num_boost_round=cfg.num_boost_round).fit(X_obs[tr], y[tr])
            frames.append(_points(df, te, m.predict(X_fc[te]), name))
            importances.append({"model": name, "refit": str(r.date()), **m.importance().to_dict()})
            log(f"{name} refit {r.date()}: {int(tr.sum()):,} train rows, {int(te.sum()):,} scored")
    pts = pd.concat(frames, ignore_index=True)
    return pts, importances


def bottom_up(pts: pd.DataFrame) -> pd.DataFrame:
    """France as the sum of the 12 regional q50s (only slots where all 12 exist)."""
    reg = pts[(pts["model"] == "lgbm_global") & (pts["region_code"] != "FR")]
    g = reg.groupby(["ts_utc", "ts_paris", "target_date"]).agg(
        q50=("q50", "sum"), n=("q50", "size")
    )
    g = g[g["n"] == 12].reset_index().drop(columns="n")
    fr = pts[(pts["model"] == "lgbm_global") & (pts["region_code"] == "FR")][["ts_utc", "y"]]
    out = g.merge(fr, on="ts_utc", how="inner")
    return out.assign(region_code="FR", model="lgbm_bottom_up", q05=np.nan, q95=np.nan)


def postprocess(pts: pd.DataFrame, cfg: GbmBacktestConfig) -> pd.DataFrame:
    """Add ``lgbm_global_cqr`` and ``lgbm_wls_cqr`` rows (all regions) to ``pts``."""
    g = pts[pts["model"] == "lgbm_global"].drop(columns="model")
    w = cfg.calib_window_days
    cqr = rolling_cqr(g, w).assign(model="lgbm_global_cqr")
    rec = rolling_reconcile(g, F.REGIONS[1:], cfg.reconcile, w)
    rec_cqr = rolling_cqr(rec, w).assign(model=f"lgbm_{cfg.reconcile}_cqr")
    keep = list(pts.columns)
    return pd.concat([pts, cqr[keep], rec_cqr[keep]], ignore_index=True)


def national_comparison(pts: pd.DataFrame, mstl_points: pd.DataFrame) -> pd.DataFrame:
    """France rows of every model in one frame: LightGBM variants + the MSTL backtest."""
    fr = pts[(pts["region_code"] == "FR") & (pts["model"] != "lgbm_bottom_up")]
    fr = fr.drop(columns="region_code")
    other = mstl_points[
        mstl_points["target_date"].between(fr["target_date"].min(), fr["target_date"].max())
    ]
    return pd.concat([fr, other], ignore_index=True)


def national_scores(comp: pd.DataFrame, bu: pd.DataFrame) -> dict:
    scores = score(comp)
    models = [m for m in comp["model"].unique() if m != "lgbm_bottom_up"]
    sets = [set(comp.loc[comp["model"] == m, "ts_utc"]) for m in models]
    common = set.intersection(*sets, set(bu["ts_utc"])) if sets else set()
    rte = comp[(comp["model"] == "rte_d1") & comp["ts_utc"].isin(common)]
    b = bu[bu["ts_utc"].isin(common)]
    if len(b):
        scores["lgbm_bottom_up"] = {
            "mae_mw": metrics.mae(b["y"], b["q50"]),
            "mape_pct": metrics.mape(b["y"], b["q50"]),
            "mae_ratio_vs_rte": metrics.mae(b["y"], b["q50"]) / metrics.mae(rte["y"], rte["q50"]),
            "n_slots": len(b),
        }
    return scores


def regional_scores(pts: pd.DataFrame, df: pd.DataFrame, model: str) -> dict:
    """Per region: ``model`` vs t-168h persistence (regions have no RTE forecast), on the
    slots every post-processed variant covers."""
    common = set(pts.loc[pts["model"] == model, "ts_utc"])
    g = pts[(pts["model"] == model) & pts["ts_utc"].isin(common)].merge(
        df[["region_code", "ts_utc", "lag_168h_mw"]], on=["region_code", "ts_utc"], how="left"
    )
    raw = pts[(pts["model"] == "lgbm_global") & pts["ts_utc"].isin(common)]
    out = {}
    for reg, x in g.groupby("region_code"):
        x = x.dropna(subset=["y", "q05", "q50", "q95", "lag_168h_mw"])
        r_reg = raw[(raw["region_code"] == reg) & raw["ts_utc"].isin(x["ts_utc"])]
        out[reg] = {
            **metrics.summarize(x["y"], x["q05"], x["q50"], x["q95"]),
            "coverage90_raw": metrics.coverage(r_reg["y"], r_reg["q05"], r_reg["q95"]),
            "persistence_mae_mw": metrics.mae(x["y"], x["lag_168h_mw"]),
            "n_slots": len(x),
        }
    return out


COVERAGE_BAND = (0.87, 0.93)


def choose_champion(nat: dict, coherent: set[str], *, strict: bool = False) -> str:
    """Lowest pinball among the models that meet the product requirements: coherent
    (France = sum of regions) and France coverage inside ``COVERAGE_BAND``. Falls back to
    the lowest pinball of all LightGBM models if none qualifies (unless ``strict=True``)."""
    ours = {k: v for k, v in nat.items() if k.startswith("lgbm") and "pinball_mw" in v}
    ok = {
        k: v
        for k, v in ours.items()
        if k in coherent and COVERAGE_BAND[0] <= v["coverage90"] <= COVERAGE_BAND[1]
    }
    if strict and not ok:
        raise ValueError(f"no coherent model inside {COVERAGE_BAND}: {ours}")
    pool = ok or ours
    return min(pool, key=lambda k: pool[k]["pinball_mw"])


def summarize(cfg, pts, imps, comp, bu, df, mstl_id) -> dict:
    nat = national_scores(comp, bu)
    coherent = {f"lgbm_{cfg.reconcile}_cqr"}
    champion = choose_champion(nat, coherent)
    champ_cov = nat.get(champion, {}).get("coverage90", float("nan"))
    champion_fallback = not (
        champion in coherent and COVERAGE_BAND[0] <= champ_cov <= COVERAGE_BAND[1]
    )
    return {
        "backtest_id": datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ"),
        "kind": "gbm",
        "config": {k: str(v) for k, v in cfg.__dict__.items()},
        "mstl_backtest_id": mstl_id,
        "national": nat,
        "regional": regional_scores(pts, df, champion),
        "champion": champion,
        "champion_fallback": champion_fallback,
        "importance_last_refit": {
            i["model"]: dict(
                list({k: v for k, v in i.items() if k not in ("model", "refit")}.items())[:10]
            )
            for i in imps[-2:]
        },
    }


def save(pts: pd.DataFrame, comp: pd.DataFrame, summary: dict, out_root: Path) -> Path:
    out = out_root / summary["backtest_id"]
    out.mkdir(parents=True, exist_ok=True)
    pts.to_parquet(out / "points_regional.parquet", index=False)
    comp.to_parquet(out / "points.parquet", index=False)
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    return out


def log_to_mlflow(summary: dict, out_dir: Path, tracking_uri: str) -> list[str]:
    import contextlib
    import sys

    import mlflow

    with contextlib.redirect_stdout(sys.stderr):
        mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_experiment("gridcast-day-ahead")
        cfg = summary["config"]
        ids = []
        for name, m in summary["national"].items():
            if not name.startswith("lgbm"):
                continue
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
                mlflow.log_params(cfg)
                mlflow.log_metrics({k: float(v) for k, v in m.items()})
                if name == summary["champion"]:
                    for reg, rm in summary["regional"].items():
                        mlflow.log_metric(f"region_{reg}_mae_mw", float(rm["mae_mw"]))
                mlflow.log_artifact(str(out_dir / "summary.json"))
                ids.append(r.info.run_id)
        return ids
