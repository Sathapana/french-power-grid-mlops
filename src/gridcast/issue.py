"""Daily issuance: the live-shadow track (ADR-0004).

Runs in GitHub Actions after D-1 12:00 Paris. Reads the tr revision log from the archive,
takes the values *as known at the issue time* (not at run time, so a late cron run is
still honest), forecasts every slot of D with a model card and writes
``forecasts/date=D/<version>__<issued>.parquet`` in one commit.

- MSTL card: France only, refit on the national history (ADR-0007).
- LightGBM card (ADR-0010): France and the 12 regions. Features are rebuilt from the
  national and regional revision logs as of t0, Météo-France observations before t0 and
  the newest Open-Meteo snapshot taken at or before t0 (``gridcast.live_features``); then
  reconciliation and the per-region conformal corrections frozen in the card.
"""

from __future__ import annotations

from datetime import date, timedelta

import pandas as pd

from gridcast import alerts
from gridcast.forecast import HISTORY_DAYS, as_of_series, forecast_day
from gridcast.hub import GbmCard, ModelCard
from gridcast.models.conformal import apply_offsets, tracking_offsets
from gridcast.store import (
    Store,
    read_parquet,
    read_parquet_tree,
    read_parquet_trees,
    to_parquet_bytes,
)
from gridcast.timegrid import PARIS, issue_time

REVISIONS = "revisions/national_tr/"
REGIONAL_REVISIONS = "revisions/regional_tr/"
WEATHER_SNAPSHOTS = "weather/openmeteo_live/"
SNAPSHOT_MAX_AGE = pd.Timedelta(hours=36)
GBM_REQUIRED = ["lag_48h_r", "lag_168h_r", "lag_336h_r", "temp", "temp_lag_168h", "temp_mean_d2"]
LAG_INTERP_COLS = ("lag_48h_r", "lag_168h_r", "lag_336h_r", "temp_lag_168h")
# Hourly observations become half-hour slots, so one missing hour leaves 3 empty slots
# (the hour and the two half-hours either side): fill up to that, refuse anything longer.
MAX_INTERP_LAG_SLOTS = 3
COLUMNS = [
    "region_code", "target_date", "ts_utc", "ts_paris", "q05", "q50", "q95",
    "model", "model_version", "issue_at_utc", "data_as_of_utc", "issued_at_utc",
]  # fmt: skip


class TooEarly(ValueError):
    """The issue time of the target has not come yet: nothing to do, not a failure."""


def default_target(now: pd.Timestamp) -> date:
    """Tomorrow in Paris."""
    return (now.tz_convert(PARIS) + pd.Timedelta(days=1)).date()


def _mstl_forecast(store: Store, card: ModelCard, target: date, t0: pd.Timestamp):
    since = target - timedelta(days=HISTORY_DAYS + 14)
    revisions = read_parquet_tree(store, REVISIONS, since_date=since)
    if revisions.empty:
        raise ValueError(f"no revision log under {REVISIONS} in {store.uri}")
    history = as_of_series(revisions, t0)
    fc = forecast_day(card.forecaster(), history, target, t0=t0, band=card.band())
    if fc["q50"].isna().any():
        raise ValueError(f"forecast for {target} has {int(fc['q50'].isna().sum())} empty slots")
    if t0 - fc["data_as_of_utc"].iloc[0] > timedelta(hours=6):
        raise ValueError(f"stale inputs: last value {fc['data_as_of_utc'].iloc[0]} vs {t0}")
    return fc.assign(region_code="FR"), {}


def weather_snapshot_at(store: Store, t0: pd.Timestamp) -> tuple[str, pd.DataFrame]:
    """The newest Open-Meteo snapshot stamped at or before t0 (and at most 36 h old)."""
    from gridcast.live_features import snapshot_paths_before

    prefixes = tuple(
        f"{WEATHER_SNAPSHOTS}date={(t0 - pd.Timedelta(days=k)).date():%Y-%m-%d}/" for k in range(3)
    )
    paths = [p for p in store.list(WEATHER_SNAPSHOTS) if p.startswith(prefixes)]
    chosen = snapshot_paths_before(paths, t0, SNAPSHOT_MAX_AGE)
    if not chosen:
        raise ValueError(f"no weather snapshot in the {SNAPSHOT_MAX_AGE} before {t0}")
    return chosen[0], read_parquet(store, chosen[0])


def _gbm_forecast(store: Store, card: GbmCard, target: date, t0: pd.Timestamp, observations):
    from gridcast import features as F
    from gridcast import live_features as L
    from gridcast.ingest.weather import stations
    from gridcast.models.reconcile import reconcile_frame

    cfg = card.band_tracking()
    history = (
        issued_history(store, card.version, target - timedelta(days=cfg.lag_days))
        if cfg is not None
        else pd.DataFrame()
    )
    since = target - timedelta(days=L.LOAD_DAYS + 2)
    if not history.empty:
        since = min(
            since,
            pd.to_datetime(history["target_date"]).min().date() - timedelta(days=1),
        )
    revisions = read_parquet_trees(store, [REVISIONS, REGIONAL_REVISIONS], since_date=since)
    if revisions.empty:
        raise ValueError(f"no revision log in {store.uri}")
    load = L.as_of_load(revisions, t0)
    last_known = load.groupby("region_code")["ts_utc"].max().reindex(card.regions)
    present_last = last_known.dropna()
    if not present_last.empty and t0 - present_last.min() > timedelta(hours=6):
        raise ValueError(f"stale inputs: last value {present_last.min()} vs {t0}")
    recent_cut = t0 - pd.Timedelta(hours=6)
    recent = load[load["ts_utc"] >= recent_cut].sort_values("ts_utc")
    flat_regions = [
        reg
        for reg in card.regions
        if alerts._flatline_mask(
            recent.loc[recent["region_code"] == reg, "consumption_mw"].to_numpy(float)
        ).any()
    ]
    if flat_regions:
        raise ValueError(f"flatline detected in inputs before {t0}: {flat_regions}")

    snap_path, snap = weather_snapshot_at(store, t0)
    st = stations()
    obs = observations(target - timedelta(days=L.LOAD_DAYS), t0.date())
    obs = obs[obs["ts_utc"] < t0]
    wind_obs = L.weather_grid(obs, st, "wind_ms") if "wind_ms" in obs.columns else None
    wind_fc = L.weather_grid(snap, st, "wind_ms") if "wind_ms" in snap.columns else None
    rows = L.mart_rows(
        load,
        L.weather_grid(obs, st),
        L.weather_grid(snap, st),
        target,
        card.regions,
        wind_obs=wind_obs,
        wind_fc=wind_fc,
    )
    feats = F.build_features(rows, "fc")
    tgt = (rows["paris_date"] == pd.Timestamp(target)).to_numpy()
    rows, feats = rows[tgt].reset_index(drop=True), feats[tgt].reset_index(drop=True)
    for reg in rows["region_code"].unique():
        idx = rows.index[rows["region_code"] == reg]
        order = idx[rows.loc[idx, "slot_of_day"].argsort().to_numpy()]
        for col in LAG_INTERP_COLS:
            s = feats.loc[order, col]
            n_na = int(s.isna().sum())
            if 0 < n_na <= MAX_INTERP_LAG_SLOTS and int(s.notna().sum()) >= 2:
                feats.loc[order, col] = s.interpolate(method="linear", limit_direction="both")
                if col == "temp_lag_168h":
                    feats.loc[order, "temp_minus_lag_168h"] = (
                        feats.loc[order, "temp"] - feats.loc[order, "temp_lag_168h"]
                    )
    missing = {c: sorted(set(rows.loc[feats[c].isna(), "region_code"])) for c in GBM_REQUIRED}
    missing = {c: r for c, r in missing.items() if r}
    if missing:
        raise ValueError(f"missing inputs for {target}: {missing}")
    pred = card.forecaster().predict(feats[card.features])
    out = rows[["region_code", "ts_utc", "ts_paris"]].copy()
    for q in ("q05", "q50", "q95"):
        out[q] = pred[q].to_numpy() * rows["mean_d9_to_d2_mw"].to_numpy()
    out = reconcile_frame(out, card.projection, card.regions[1:])
    corr = card.corrections()
    for reg, idx in out.groupby("region_code").groups.items():
        lo, hi = corr[reg].apply(*(out.loc[idx, q] for q in ("q05", "q50", "q95")))
        out.loc[idx, "q05"], out.loc[idx, "q95"] = lo, hi
    tracking = {}
    if cfg is not None:
        if not history.empty:
            history = history.merge(
                load.rename(columns={"consumption_mw": "y"}), on=["region_code", "ts_utc"]
            )
        tracking = tracking_offsets(history, target, cfg)
        for reg, idx in out.groupby("region_code").groups.items():
            off_lo, off_hi, _ = tracking.get(reg, (0.0, 0.0, 0))
            lo, hi = apply_offsets(
                *(out.loc[idx, q] for q in ("q05", "q50", "q95")), off_lo, off_hi
            )
            out.loc[idx, "q05"], out.loc[idx, "q95"] = lo, hi
    out["target_date"] = pd.Timestamp(target)
    out["issue_at_utc"] = t0
    out["data_as_of_utc"] = last_known.min()
    live = rows[["region_code", "ts_utc"]].assign(target_date=pd.Timestamp(target))
    live = pd.concat([live, feats[card.features].drop(columns="region")], axis=1)
    meta = {
        "_features": live,  # ADR-0015: kept for drift checks, written next to the forecast
        "regions": len(card.regions),
        "weather_snapshot": snap_path,
        "obs_last_utc": str(obs["ts_utc"].max()),
    }
    if cfg is not None:
        fr = tracking.get("FR", (0.0, 0.0, 0))
        meta["band_tracking"] = {
            "days": fr[2],
            "fr_offset_lo": round(fr[0], 4),
            "fr_offset_hi": round(fr[1], 4),
        }
    return out, meta


def issued_history(store: Store, version: str, last: date, days: int = 400) -> pd.DataFrame:
    """The latest issued file of ``version`` for each target date up to ``last``."""
    first = last - timedelta(days=days)
    paths = {}
    for p in store.list("forecasts/"):
        parts = p.split("/")
        if len(parts) != 3 or not parts[2].startswith(f"{version}__"):
            continue
        d = pd.Timestamp(parts[1].removeprefix("date=")).date()
        if first <= d <= last:
            paths[d] = max(paths.get(d, p), p)  # stamps sort in time order
    frames = [read_parquet(store, p) for _, p in sorted(paths.items())]
    frames = [f for f in frames if f is not None and not f.empty]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def issue(
    store: Store,
    card,
    target: date | None = None,
    now: pd.Timestamp | None = None,
    force: bool = False,
    observations=None,
) -> dict:
    """Issue the forecast for ``target``; a no-op if this model version already issued it.

    Two triggers (an external cron and GitHub's own schedule) may both fire; the second
    run finds the first file and returns ``skipped`` instead of writing a duplicate.
    ``force`` reissues anyway (the inputs are still as known at the issue time).
    ``observations(start, end)``: Météo-France hourly observations for LightGBM cards
    (default: download them).
    """
    now = pd.Timestamp.now(tz="UTC") if now is None else now
    target = target or default_target(now)
    t0 = issue_time(target)
    if now < t0:
        raise TooEarly(f"too early: the forecast for {target} is issued at {t0} (UTC)")
    prefix = f"forecasts/date={target:%Y-%m-%d}/{card.version}__"
    existing = [p for p in store.list(f"forecasts/date={target:%Y-%m-%d}/") if p.startswith(prefix)]
    if existing and not force:
        return {"target_date": str(target), "skipped": "already issued", "path": existing[-1]}
    if isinstance(card, GbmCard):
        if observations is None:
            from gridcast.ingest.weather import load_cached_observations

            def observations(start: date, end: date):
                return load_cached_observations(store, start, end, t0)

        fc, meta = _gbm_forecast(store, card, target, t0, observations)
    else:
        fc, meta = _mstl_forecast(store, card, target, t0)

    stamp = now.strftime("%Y%m%dT%H%M%SZ")
    out = fc.assign(model=card.model, model_version=card.version, issued_at_utc=now)[COLUMNS]
    out = out.sort_values(["region_code", "ts_utc"], ignore_index=True)
    path = f"forecasts/date={target:%Y-%m-%d}/{card.version}__{stamp}.parquet"
    files = {path: to_parquet_bytes(out)}
    feats = meta.pop("_features", None)
    if feats is not None:
        files[f"features/date={target:%Y-%m-%d}/{card.version}__{stamp}.parquet"] = (
            to_parquet_bytes(feats)
        )
    store.commit(
        files,
        f"issue {target} | {card.version} | as of {t0:%Y-%m-%dT%H:%MZ}",
    )
    return {
        "target_date": str(target),
        "path": path,
        "slots": len(out),
        "model_version": card.version,
        "issue_at_utc": str(t0),
        "data_as_of_utc": str(fc["data_as_of_utc"].iloc[0]),
        "q50_mean_mw": round(float(out.loc[out["region_code"] == "FR", "q50"].mean())),
        **meta,
    }


def latest_forecast(store: Store, target: date, version: str | None = None) -> pd.DataFrame | None:
    """The most recently issued forecast for ``target`` (of model ``version`` if given)."""
    paths = store.list(f"forecasts/date={target:%Y-%m-%d}/")
    if version:
        paths = [p for p in paths if p.rsplit("/", 1)[-1].startswith(f"{version}__")]
    if not paths:
        return None
    # File names end in the issue-run stamp, so the lexical max of the stamp is the latest.
    latest = max(paths, key=lambda p: p.rsplit("__", 1)[-1])
    return read_parquet(store, latest)
