"""Job entry points shared by the CLI, GitHub Actions and Prefect flows (ADR-0003).

Each function does one unit of pipeline work and returns plain data. Orchestrators only
schedule, retry and log these jobs; none of them contain pipeline logic of their own.
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict
from datetime import timedelta
from pathlib import Path

import pandas as pd

from gridcast.ingest.odre import DATASETS, OdreClient

REPO_ROOT = Path(__file__).resolve().parents[2]


def _utc(now=None) -> pd.Timestamp:
    """``now`` (ISO text or Timestamp; naive means UTC) as a UTC Timestamp; None = now."""
    if now is None:
        return pd.Timestamp.now(tz="UTC")
    t = pd.Timestamp(now)
    return t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")


# Editable installs find the project next to src/; containers can point elsewhere.
DBT_DIR = Path(os.environ.get("GRIDCAST_DBT_DIR", REPO_ROOT / "dbt"))
CONS_DEF_KEYS = ("national_cons_def", "regional_cons_def")
TR_KEYS = ("national_tr", "regional_tr")


def collect(store_uri: str, datasets: tuple[str, ...] = TR_KEYS, lookback_hours: int = 168):
    from gridcast.ingest.collect import collect as run_collect
    from gridcast.store import open_store

    with OdreClient() as client:
        results = run_collect(
            client, open_store(store_uri), tuple(datasets), timedelta(hours=lookback_hours)
        )
    return [asdict(r) for r in results]


def backfill(datasets: tuple[str, ...] = CONS_DEF_KEYS, out_dir: Path = Path("data/raw")):
    from gridcast.ingest.backfill import backfill as run_backfill

    out = []
    with OdreClient() as client:
        for key in datasets:
            path, quota = run_backfill(client, key, out_dir)
            out.append(
                {
                    "dataset": key,
                    "path": str(path),
                    "mb": round(path.stat().st_size / 1e6, 1),
                    "quota_remaining": quota.dataset_remaining,
                }
            )
    return out


def load_cons_def(datasets: tuple[str, ...] = CONS_DEF_KEYS, raw_dir: Path = Path("data/raw")):
    from gridcast import pg
    from gridcast.ingest.normalize import normalize

    out = {}
    for key in datasets:
        df = normalize(pd.read_parquet(raw_dir / f"{key}.parquet"), DATASETS[key].scope)
        out[f"raw.odre_{key}"] = pg.load_full_refresh(pg.dsn_from_env(), f"odre_{key}", df)
    return out


def load_revisions(store_uri: str, datasets: tuple[str, ...] = TR_KEYS):
    from gridcast import pg
    from gridcast.store import open_store, read_parquet_tree

    st = open_store(store_uri)
    out = {}
    for key in datasets:
        df = read_parquet_tree(st, f"revisions/{key}/")
        table = f"odre_{key}_revisions"
        out[f"raw.{table}"] = (
            pg.load_append_idempotent(pg.dsn_from_env(), table, df) if not df.empty else 0
        )
    return out


def fetch_holidays(dest: Path = DBT_DIR / "seeds" / "french_public_holidays.csv") -> int:
    from gridcast.ingest.holidays import fetch_holidays as _fetch
    from gridcast.ingest.holidays import write_seed

    return write_seed(_fetch(), dest)


def dbt(*args: str) -> bool:
    """Run a dbt command in-process against the repo's dbt project. Returns success."""
    from dbt.cli.main import dbtRunner

    result = dbtRunner().invoke(
        [*args, "--project-dir", str(DBT_DIR), "--profiles-dir", str(DBT_DIR)]
    )
    if result.exception is not None:
        raise result.exception
    return bool(result.success)


# --- Weekend 3: models, issuance, golden replays (ADR-0007) ---------------------------
BACKTEST_DIR = REPO_ROOT / "data" / "backtest"


def backtest(start, end, models=None, workers=None, mlflow_uri=None, out_root=BACKTEST_DIR):
    from gridcast import pg
    from gridcast.eval import backtest as bt

    cfg = bt.BacktestConfig(start=start, end=end, models=tuple(models or bt.REFIT_MODELS))
    if workers:
        cfg = bt.BacktestConfig(**{**cfg.__dict__, "workers": workers})
    history, base = bt.load_national(pg.dsn_from_env())
    points, summary = bt.run(cfg, history, base, None)
    out = bt.save(points, summary, Path(out_root))
    runs = bt.log_to_mlflow(summary, out, mlflow_uri) if mlflow_uri else []
    return {
        "dir": str(out),
        "champion": summary["champion"],
        "mlflow_runs": runs,
        "metrics": {
            k: {m: round(v, 4) for m, v in d.items()} for k, d in summary["metrics"].items()
        },
    }


def log_backtest(backtest_dir: Path, mlflow_uri: str) -> list[str]:
    """(Re)log a saved backtest to MLflow, e.g. when the server was down during the run."""
    import json

    summary = json.loads((Path(backtest_dir) / "summary.json").read_text())
    if summary.get("kind", "mstl") == "gbm":
        from gridcast.eval import gbm_backtest as bt
    else:
        from gridcast.eval import backtest as bt
    return bt.log_to_mlflow(summary, Path(backtest_dir), mlflow_uri)


def latest_backtest(out_root: Path = BACKTEST_DIR, kind: str = "mstl") -> Path:
    """Newest backtest dir of ``kind``: "mstl" (``gridcast backtest``) or "gbm"."""
    import json

    runs = sorted(
        p
        for p in Path(out_root).glob("*/summary.json")
        if json.loads(p.read_text()).get("kind", "mstl") == kind
    )
    if not runs:
        raise FileNotFoundError(f"no {kind} backtest under {out_root}")
    return runs[-1].parent


def export_model(repo_id=None, backtest_dir=None, model=None, local_path=None):
    from gridcast.hub import card_from_backtest, export_card

    card = card_from_backtest(Path(backtest_dir) if backtest_dir else latest_backtest(), model)
    out = {"version": card.version, "band": [card.band_lo, card.band_hi]}
    if local_path:
        Path(local_path).parent.mkdir(parents=True, exist_ok=True)
        Path(local_path).write_text(card.to_json())
        out["local_path"] = str(local_path)
    if repo_id:
        out["hf_commit"] = export_card(card, repo_id)
        out["hf_repo"] = repo_id
    return out


def promote(card_path, repo_id, keep_previous_as=None, tag=None):
    """Push a model card (and, for LightGBM, the boosters next to it) to the HF model repo
    and tag it ``production``; optionally tag the previous production card."""
    from gridcast.hub import export_card, load_card

    card = load_card(str(card_path))
    commit = export_card(card, repo_id, keep_previous_as=keep_previous_as, tag=tag)
    out = {
        "version": card.version,
        "hf_repo": repo_id,
        "hf_commit": commit,
        "tag": tag or "production",
    }
    if keep_previous_as:
        out["previous_tagged_as"] = keep_previous_as
    return out


def train_gbm(backtest_dir=None, out_dir="data/model/lgbm", train_end=None):
    """Fit the production LightGBM on the whole mart and freeze its calibration (ADR-0010).

    The boosters are trained on Paris dates train_start..``train_end`` (default: the last
    date in the mart) with observed temperatures, like every backtest refit. Reconciliation
    weights and conformal corrections come from the gbm backtest's last
    ``calib_window_days`` of *out-of-sample* errors, so they describe forecast errors, not
    training fit.
    """
    import json
    from dataclasses import asdict

    from gridcast import features as F
    from gridcast import pg
    from gridcast.eval.gbm_backtest import GbmBacktestConfig
    from gridcast.hub import GbmCard
    from gridcast.models.conformal import BandTracking, fit_cqr_by_region
    from gridcast.models.gbm import DEFAULT_PARAMS, QuantileGBM
    from gridcast.models.reconcile import fit_projection, reconcile_frame

    bt = Path(backtest_dir) if backtest_dir else latest_backtest(kind="gbm")
    summary = json.loads((bt / "summary.json").read_text())
    defaults = GbmBacktestConfig()
    conf = summary["config"]
    train_start = pd.Timestamp(conf.get("train_start", str(defaults.train_start)))
    rounds = int(conf.get("num_boost_round", defaults.num_boost_round))
    method = conf.get("reconcile", defaults.reconcile)
    window = int(conf.get("calib_window_days", defaults.calib_window_days))

    df = F.load_mart(pg.dsn_from_env(), start=str((train_start - timedelta(days=21)).date()))
    end = pd.Timestamp(train_end) if train_end else df["paris_date"].max()
    usable = df["mean_d9_to_d2_mw"].notna() & df["lag_336h_mw"].notna()
    rows = usable & df["paris_date"].between(train_start, end) & df["consumption_mw"].notna()
    model = QuantileGBM(num_boost_round=rounds).fit(
        F.build_features(df, "obs")[rows], F.target_ratio(df)[rows]
    )
    out = Path(out_dir)
    model.save(out / GbmCard.BOOSTER_DIR)

    pts = pd.read_parquet(bt / "points_regional.parquet")
    base = pts[pts["model"] == "lgbm_global"].drop(columns="model")
    bottom = F.REGIONS[1:]
    P = fit_projection(base, bottom, method, window)
    last = base["target_date"].max()
    cal = base[base["target_date"] > last - pd.Timedelta(days=window)]
    complete = cal.groupby("ts_utc")["region_code"].transform("size") == len(F.REGIONS)
    rec = reconcile_frame(cal[complete], P, bottom)
    cqr = fit_cqr_by_region(rec, window)
    champion = summary["champion"]
    m = summary["national"][champion]
    card = GbmCard(
        model=champion,
        version=f"{champion}-{pd.Timestamp(end):%Y%m%d}-{summary['backtest_id']}",
        kind="lgbm",
        features=list(F.FEATURES),
        regions=list(F.REGIONS),
        quantiles=list(model.quantiles),
        num_boost_round=rounds,
        params=dict(DEFAULT_PARAMS),
        train_start=str(train_start.date()),
        train_end=str(pd.Timestamp(end).date()),
        reconcile=method,
        projection=P.tolist(),
        cqr={r: [c.c_lo, c.c_hi, c.n] for r, c in cqr.items()},
        tracking=asdict(BandTracking()),
        calib_window=f"{rec['target_date'].min():%Y-%m-%d}..{last:%Y-%m-%d}",
        backtest={
            "id": summary["backtest_id"],
            "start": conf["start"],
            "end": conf["end"],
            "track": conf["track"],
            "weather": conf["weather"],
            **m,
            "rte_d1_mae_mw": summary["national"]["rte_d1"]["mae_mw"],
        },
        created_at_utc=pd.Timestamp.now(tz="UTC").isoformat(),
        root=str(out),
    )
    (out / "model.json").write_text(card.to_json())
    from gridcast.drift import build_reference

    served = pts[pts["model"] == champion]
    build_reference(df, served).to_parquet(out / "reference.parquet", index=False)
    return {
        "dir": str(out),
        "version": card.version,
        "train_rows": int(rows.sum()),
        "train_end": card.train_end,
        "cqr": card.cqr,
    }


def issue(store_uri, model_source, target=None, force=False):
    from gridcast.hub import load_card
    from gridcast.issue import issue as run_issue
    from gridcast.store import open_store

    return run_issue(open_store(store_uri), load_card(model_source), target, force=force)


def alert(store_uri, model_source=None, now=None):
    """Hourly alert check on the live track (ADR-0011)."""
    from gridcast import monitor
    from gridcast.hub import card_version
    from gridcast.store import open_store

    version = card_version(model_source) if model_source else None
    return monitor.run(open_store(store_uri), version, _utc(now) if now is not None else None)


def drift(store_uri, model_source, now=None, open_issue=False):
    """Weekly drift check of the production card, split by weather regime (ADR-0015)."""
    from gridcast import drift as d
    from gridcast.hub import load_card
    from gridcast.store import open_store

    card = load_card(model_source, reference=True)
    ref_path = Path(card.root) / d.REFERENCE
    if not ref_path.exists():
        return {"version": card.version, "skipped": "the card has no drift reference"}
    now = _utc(now)
    store = open_store(store_uri)
    live = d.live_frame(store, card.version, now)
    if live.empty:
        return {"version": card.version, "skipped": "no live features issued yet"}
    report = {
        "version": card.version,
        "now_utc": str(now),
        **d.compare(pd.read_parquet(ref_path), live),
    }
    day = now.tz_convert("Europe/Paris").date()
    store.commit(
        {
            f"reports/drift/date={day:%Y-%m-%d}/{card.version}.json": json.dumps(
                report, indent=1, default=str
            ).encode()
        },
        f"drift report {day} {card.version}",
    )
    if open_issue and report["retrain_recommended"]:
        from gridcast import tracker

        report["issue"] = tracker.drift_issue(tracker.GitHub(), report)
    return report


def site(store_uri, model_source=None, out="site/index.html", space=None, days=14, now=None):
    """Build the static dashboard page; with ``space``, push it to that static Space."""
    from gridcast import dashboard
    from gridcast import site as page
    from gridcast.store import open_store

    production = None
    if model_source:
        try:
            from gridcast.hub import card_version

            production = card_version(model_source)
        except Exception:  # noqa: BLE001 - the page still builds without the card
            production = None
    win = dashboard.load_window(open_store(store_uri), days=days, now=_utc(now))
    production = dashboard.production_version(win.forecasts, production)
    text = page.render(win, production)
    path = Path(out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    result = {"path": str(path), "bytes": len(text.encode()), "production": production,
              "forecasts": len(win.forecasts), "alerts": len(win.alerts)}  # fmt: skip
    if space:
        result["pushed"] = page.publish(space, path)
    return result


def publish_backtest(store_uri, backtest_dir=None):
    """Publish the latest LightGBM backtest to the archive for the dashboard (ADR-0012)."""
    from gridcast.dashboard import BACKTESTS, compact_backtest, day_notes
    from gridcast.monitor import replay_backtest
    from gridcast.store import open_store, to_parquet_bytes

    bt = Path(backtest_dir) if backtest_dir else latest_backtest(kind="gbm")
    run = bt.name
    national = compact_backtest(pd.read_parquet(bt / "points.parquet"), region="FR")
    regional = compact_backtest(pd.read_parquet(bt / "points_regional.parquet"))
    # France rows of models in the regional file are identical in both: keep them once.
    fr_models = set(regional.loc[regional["region_code"] == "FR", "model"].astype(str))
    national = national[~national["model"].astype(str).isin(fr_models)]
    incidents = replay_backtest(regional)  # the live alert rule over the backtest
    if len(incidents):
        incidents["note"] = day_notes(incidents["ts_paris"].dt.normalize())
    files = {
        f"{BACKTESTS}{run}/points.parquet": to_parquet_bytes(national),
        f"{BACKTESTS}{run}/regional.parquet": to_parquet_bytes(regional),
        f"{BACKTESTS}{run}/summary.json": (bt / "summary.json").read_bytes(),
        f"{BACKTESTS}{run}/incidents.parquet": to_parquet_bytes(incidents),
        f"{BACKTESTS}latest.json": json.dumps({"backtest_id": run}).encode(),
    }
    open_store(store_uri).commit(files, f"publish backtest {run}")
    return {"backtest_id": run, "bytes": {k: len(v) for k, v in files.items()}}


def seed_supply_history(store_uri, days=None):
    """Publish the consolidated national history the live supply detector scores on.

    From the warehouse (``int_grid_latest``), the last ``supply.HISTORY_DAYS`` up to the last
    slot ODRE has consolidated; the tr log takes over from there (ADR-0014, correction).
    Months that `gridcast reconcile` archives later take precedence over this seed.
    """
    import httpx
    import psycopg

    from gridcast import consolidation, pg, supply
    from gridcast.store import open_store, to_parquet_bytes

    http = httpx.Client(timeout=60, headers={"User-Agent": "gridcast/0.1"})
    until = consolidation.consolidated_until(http)
    since = until - pd.Timedelta(days=days or supply.HISTORY_DAYS)
    with psycopg.connect(pg.dsn_from_env()) as conn:
        rows = conn.execute(
            f"select {', '.join(supply.COLUMNS)} from intermediate.int_grid_latest "
            "where region_code = 'FR' and ts_utc > %s and ts_utc <= %s order by ts_utc",
            (since.to_pydatetime(), until.to_pydatetime()),
        ).fetchall()
    grid = pd.DataFrame(rows, columns=supply.COLUMNS)
    for c in supply.COLUMNS[1:]:
        grid[c] = grid[c].astype("float32")
    grid["ts_utc"] = pd.to_datetime(grid["ts_utc"], utc=True)
    open_store(store_uri).commit(
        {supply.HISTORY: to_parquet_bytes(grid)},
        f"seed supply history to {until:%Y-%m-%d %H:%M}Z",
    )
    return {"rows": len(grid), "first_utc": str(grid["ts_utc"].min()),
            "last_utc": str(grid["ts_utc"].max())}  # fmt: skip


def publish_supply_replay(store_uri, first="2022-01-01", last=None):
    """Replay the nuclear supply detector over the warehouse's history for the dashboard.

    Writes backtests/supply/{alerts,scores}.parquet and meta.json (ADR-0012, ADR-0014).
    Needs the warehouse (``int_grid_latest``), like the backtests.
    """
    from datetime import date as _date

    import psycopg

    from gridcast import pg, supply
    from gridcast.dashboard import BACKTESTS, day_notes
    from gridcast.monitor import replay_supply
    from gridcast.store import open_store, to_parquet_bytes

    first = _date.fromisoformat(first)
    # A year, not NEEDED_DAYS: the 56-day scale skips unscored days (24 Dec - 2 Jan,
    # holidays), and a short history leaves early January's scale half-filled (3 Jan 2022
    # scores -4.2 from 130 days of history, -4.0 from 7 months or more).
    since = first - timedelta(days=365)
    sql = (
        f"select {', '.join(supply.COLUMNS)} from intermediate.int_grid_latest "
        "where region_code = 'FR' and paris_date >= %s"
        + (" and paris_date <= %s" if last else "")
        + " order by ts_utc"
    )
    with psycopg.connect(pg.dsn_from_env()) as conn:
        rows = conn.execute(sql, (since, last) if last else (since,)).fetchall()
    grid = pd.DataFrame(rows, columns=supply.COLUMNS)
    for c in supply.COLUMNS[1:]:
        grid[c] = grid[c].astype(float)
    alerts_, scores_ = replay_supply(grid, first)
    if len(alerts_):
        alerts_["note"] = day_notes(alerts_["ts_paris"].dt.normalize())
    meta = {
        "version": supply.VERSION,
        "k": supply.K,
        "first": str(first),
        "last": str(scores_["ts_utc"].max().tz_convert("Europe/Paris").date()),
        "alerts": len(alerts_),
        "incidents": int(alerts_["incident_id"].nunique()) if len(alerts_) else 0,
    }
    files = {
        f"{BACKTESTS}supply/alerts.parquet": to_parquet_bytes(alerts_),
        f"{BACKTESTS}supply/scores.parquet": to_parquet_bytes(scores_),
        f"{BACKTESTS}supply/meta.json": json.dumps(meta).encode(),
    }
    open_store(store_uri).commit(files, f"publish nuclear supply replay {first}..{meta['last']}")
    return {**meta, "bytes": {k: len(v) for k, v in files.items()}}


def reconcile(store_uri, months=None):
    """Monthly: tr vs consolidated for every month newly consolidated (ADR-0016)."""
    import httpx

    from gridcast import consolidation
    from gridcast.store import open_store

    http = httpx.Client(timeout=60, headers={"User-Agent": "gridcast/0.1"})
    return consolidation.run(open_store(store_uri), OdreClient(), http, months)


def gate(store_uri, candidate, production, min_days=None, now=None):
    """Promotion gate: the candidate card against production on the shadow track."""
    from gridcast import gate as g
    from gridcast.hub import card_version
    from gridcast.store import open_store

    cand, prod = card_version(str(candidate)), card_version(production)
    now = _utc(now)
    store = open_store(store_uri)
    track = g.shadow_track(store, [cand, prod], now) if cand != prod else pd.DataFrame()
    return g.decide(track, cand, prod, min_days or g.MIN_DAYS)


def open_issues(store_uri, space=None):
    """One GitHub Issue per alert incident of the last days (ADR-0013)."""
    from gridcast import tracker
    from gridcast.store import open_store

    return tracker.open_issues(open_store(store_uri), tracker.GitHub(), space=space)


def sync_labels(store_uri):
    """Copy the verdict labels of alert issues to labels/incidents.parquet (ADR-0013)."""
    from gridcast import tracker
    from gridcast.store import open_store

    return tracker.sync_labels(open_store(store_uri), tracker.GitHub())


def alert_report(store_uri, by="M"):
    """Alert precision and false alarms per 30 days from the synced labels."""
    from gridcast import tracker
    from gridcast.store import open_store, read_parquet

    labels = read_parquet(open_store(store_uri), tracker.LABELS_PATH)
    if labels is None or labels.empty:
        return []
    return tracker.precision(labels, by).to_dict("records")


def golden_supply(build=False):
    from gridcast.eval import supply_golden as g

    if build:
        g.build()
    return [g.replay(e) for e in g.EVENTS]


def golden(build=False, keys=None, workers=4):
    from dataclasses import asdict

    from gridcast.eval import golden as g

    events = [e for e in g.EVENTS if not keys or e.key in keys]
    if build:
        from gridcast import pg
        from gridcast.eval.backtest import load_national

        history, _ = load_national(pg.dsn_from_env())
        for e in events:
            g.save_fixture(e, g.build_fixture(e, history, workers))
    out = []
    for e in events:
        hist, band = g.load_fixture(e)
        r = asdict(g.replay(e, hist, band))
        r["alerts"] = g.alert_times(e, hist, band)
        out.append(r)
    return out


def golden_gbm(build=False, keys=None):
    from dataclasses import asdict

    from gridcast.eval import gbm_golden as g

    events = [e for e in g.EVENTS if not keys or e.key in keys]
    if build:
        g.build(events)
    return [asdict(g.replay(e, g.load(e.key))) for e in events]


# --- Weekend 4: weather covariates (ADR-0008) ---------------------------------------------
WEATHER_RAW = Path("data/raw/weather")


def fetch_weather(start, end, out_dir: Path = WEATHER_RAW, sources=("obs", "previous_runs")):
    from gridcast.ingest import weather

    out = {}
    if "obs" in sources:
        df = weather.fetch_observations(start, end)
        out["obs"] = _weather_summary(
            weather.write_raw(df, out_dir / "meteofrance_obs.parquet"), df
        )
    if "previous_runs" in sources:
        df = weather.fetch_previous_runs(start, end)
        path = weather.write_raw(df, out_dir / "openmeteo_previous_runs.parquet")
        out["previous_runs"] = _weather_summary(path, df)
    return out


def _weather_summary(path: Path, df: pd.DataFrame) -> dict:
    return {
        "path": str(path),
        "rows": len(df),
        "stations": int(df["station_id"].nunique()),
        "min_ts_utc": str(df["ts_utc"].min()),
        "max_ts_utc": str(df["ts_utc"].max()),
    }


def load_weather(raw_dir: Path = WEATHER_RAW, store_uri: str | None = None):
    from gridcast import pg

    dsn = pg.dsn_from_env()
    out = {}
    obs = raw_dir / "meteofrance_obs.parquet"
    if obs.exists():
        out["raw.meteofrance_hourly_obs"] = pg.load_upsert(
            dsn, "meteofrance_hourly_obs", pd.read_parquet(obs), ["station_id", "ts_utc"]
        )
    prev = raw_dir / "openmeteo_previous_runs.parquet"
    if prev.exists():
        out["raw.openmeteo_previous_runs"] = pg.load_upsert(
            dsn,
            "openmeteo_previous_runs",
            pd.read_parquet(prev),
            ["station_id", "ts_utc", "lead_days"],
        )
    if store_uri:
        from gridcast.store import open_store, read_parquet_tree

        snaps = read_parquet_tree(open_store(store_uri), "weather/openmeteo_live/")
        if not snaps.empty:
            out["raw.openmeteo_forecast_snapshots"] = pg.load_upsert(
                dsn,
                "openmeteo_forecast_snapshots",
                snaps,
                ["station_id", "ts_utc", "fetched_at_utc"],
            )
    return out


def weather_snapshot(store_uri: str):
    from gridcast.ingest.weather import snapshot_forecast
    from gridcast.store import open_store

    return snapshot_forecast(open_store(store_uri))


# --- Weekend 5: LightGBM quantile models (ADR-0009) ---------------------------------------
def backtest_gbm(
    start,
    end,
    refit_months=3,
    num_boost_round=400,
    mlflow_uri=None,
    mstl_dir=None,
    reuse_points=None,
):
    """LightGBM backtest. ``reuse_points``: a previous gbm backtest dir whose raw model
    points are post-processed again without retraining (same config otherwise)."""
    import json
    import sys

    from gridcast import features, pg
    from gridcast.eval import gbm_backtest as gb

    cfg = gb.GbmBacktestConfig(
        start=start, end=end, refit_months=refit_months, num_boost_round=num_boost_round
    )
    df = features.load_mart(pg.dsn_from_env(), start=str(cfg.train_start - timedelta(days=21)))
    if reuse_points:
        prev = Path(reuse_points)
        pts = pd.read_parquet(prev / "points_regional.parquet")
        pts = pts[pts["model"].isin(["lgbm_global", "lgbm_national"])]
        old = json.loads((prev / "summary.json").read_text())
        imps = [
            {"model": m, "refit": "reused", **v} for m, v in old["importance_last_refit"].items()
        ]
    else:
        pts, imps = gb.run(cfg, df, log=lambda m: print(m, file=sys.stderr, flush=True))
    bu = gb.bottom_up(pts)
    pts = gb.postprocess(pts, cfg)
    mstl_dir = Path(mstl_dir) if mstl_dir else latest_backtest()
    comp = gb.national_comparison(pts, pd.read_parquet(mstl_dir / "points.parquet"))
    summary = gb.summarize(cfg, pts, imps, comp, bu, df, mstl_dir.name)
    if reuse_points:
        summary["reused_points_from"] = Path(reuse_points).name
    out = gb.save(pd.concat([pts, bu], ignore_index=True), comp, summary, BACKTEST_DIR)
    if mlflow_uri:
        summary["mlflow_run_ids"] = gb.log_to_mlflow(summary, out, mlflow_uri)
    return {"dir": str(out), **{k: summary[k] for k in ("champion", "national", "regional")}}


# --- Archive compaction, weather obs cache, and card verification -------------------------
def compact_archive(
    store_uri: str,
    older_than_days: int = 30,
    dry_run: bool = False,
    prefixes: tuple[str, ...] = (
        "revisions/national_tr/",
        "revisions/regional_tr/",
    ),
) -> dict:
    """Compact hourly Parquet fragments older than ``older_than_days`` to 1 file per day."""
    from datetime import UTC, date, datetime

    from gridcast.store import (
        HubStore,
        _partition_date,
        open_store,
        read_parquet,
        to_parquet_bytes,
    )

    for p in prefixes:
        if p.startswith("weather/openmeteo_live"):
            raise ValueError(
                "weather/openmeteo_live/ must not be compacted: each file is stamped by fetch time"
            )

    st = open_store(store_uri)
    cutoff = datetime.now(UTC).date() - timedelta(days=older_than_days)
    compacted: list[dict] = []
    files_removed = 0

    for prefix in prefixes:
        by_day: dict[date, list[str]] = {}
        for p in st.list(prefix):
            if not p.endswith(".parquet"):
                continue
            d = _partition_date(p)
            if d is not None and d < cutoff:
                by_day.setdefault(d, []).append(p)
        to_write: dict[str, bytes] = {}
        to_delete: list[str] = []
        snap_root: Path | None = None
        if not dry_run and isinstance(st, HubStore) and any(len(v) > 1 for v in by_day.values()):
            pats = [p for paths in by_day.values() if len(paths) > 1 for p in paths]
            snap_root = Path(
                st.api.snapshot_download(st.repo_id, repo_type="dataset", allow_patterns=pats)
            )
        for d, paths in sorted(by_day.items()):
            if len(paths) <= 1:
                continue
            dest = f"{prefix}date={d:%Y-%m-%d}/compacted.parquet"
            old_paths = [p for p in paths if p != dest]
            if not dry_run:
                if snap_root is not None:
                    frames = [pd.read_parquet(snap_root / p) for p in paths]
                else:
                    frames = [read_parquet(st, p) for p in paths]
                frames = [f for f in frames if f is not None and not f.empty]
                if not frames:
                    continue
                merged = pd.concat(frames, ignore_index=True).drop_duplicates()
                if "ts_utc" in merged.columns:
                    merged = merged.sort_values("ts_utc", ignore_index=True)
                to_write[dest] = to_parquet_bytes(merged)
                to_delete.extend(old_paths)
            files_removed += len(old_paths)
            compacted.append({"partition": f"{prefix}date={d:%Y-%m-%d}/", "merged": len(paths)})
        if not dry_run and to_write:
            st.commit(
                to_write,
                f"compact {prefix} ({len(compacted)} partitions before {cutoff})",
                delete=to_delete,
            )
    return {
        "cutoff_date": str(cutoff),
        "dry_run": dry_run,
        "partitions_compacted": len(compacted),
        "files_removed": files_removed,
        "details": compacted,
    }


def cache_weather_obs(store_uri: str, days: int = 30) -> dict:
    from gridcast.ingest.weather import cache_recent_observations
    from gridcast.store import open_store

    return cache_recent_observations(open_store(store_uri), days=days)


def verify_card(
    card_source: str = "models/production/model.json",
    max_mae_ratio_vs_rte: float = 1.0,
) -> dict:
    from gridcast.hub import verify_card as _verify_card

    return _verify_card(card_source, max_mae_ratio_vs_rte=max_mae_ratio_vs_rte)
