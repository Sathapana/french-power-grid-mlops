"""Golden-event replays, national level (Level 1).

Each event replays one day exactly as it would have been issued: MSTL on the history
before D-1 12:00, banded by its own previous 28 days of errors, then the alert rule
against the actuals. Fixtures (history + band) are cut from the warehouse once by
``gridcast golden --build`` and committed, so the replays run in CI without Postgres.

Expectations were checked against the data before being frozen (see docs/adr/0007):
the plan's guesses are kept only where the data agrees.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from gridcast import alerts
from gridcast.forecast import HISTORY_DAYS, forecast_day
from gridcast.models import MSTLForecaster
from gridcast.models.intervals import RelativeBand, rolling_bands
from gridcast.timegrid import PARIS, issue_time, target_slots

FIXTURES = Path(__file__).resolve().parents[3] / "tests" / "fixtures" / "golden"


@dataclass(frozen=True)
class GoldenEvent:
    key: str
    target: date
    description: str
    expect_slots: int
    max_load_alerts: int | None  # None: no upper bound
    min_load_alerts: int = 0
    expect_dq: bool = False
    synthetic: str | None = None  # "flatline": freeze 2.5 h of actuals


EVENTS: tuple[GoldenEvent, ...] = (
    GoldenEvent("dst_spring_2026", date(2026, 3, 29), "Spring DST: 46 slots", 46, 0),
    GoldenEvent(
        "dst_autumn_2025",
        date(2025, 10, 26),
        "Autumn DST: 48 slots; evening lighting shift may page once (no daylight features)",
        48,
        1,
    ),
    GoldenEvent("assumption_2025", date(2025, 8, 15), "Assumption Day, a Friday", 48, 0),
    GoldenEvent(
        "covid_lockdown_2020",
        date(2020, 3, 17),
        "KNOWN L1 MISS: ~8% drop inside a +-7% winter band, never 1 band width beyond it",
        48,
        None,
        0,
    ),
    GoldenEvent(
        "cold_onset_2025",
        date(2025, 11, 18),
        "Sudden cold: daily mean 45 -> 54 -> 61 GW over 3 days",
        48,
        None,
        1,
    ),
    GoldenEvent(
        "cold_snap_2022",
        date(2022, 12, 12),
        "Persistent cold, already in the inputs by D-1 noon: must not page",
        48,
        0,
    ),
    GoldenEvent(
        "flatline_synthetic",
        date(2025, 10, 14),
        "Frozen feed 14:00-16:30 Paris on a calm day",
        48,
        0,
        expect_dq=True,
        synthetic="flatline",
    ),
)


@dataclass(frozen=True)
class ReplayResult:
    key: str
    slots: int
    load_alerts: int
    dq_alerts: int
    mae_mw: float
    passed: bool
    reasons: list[str]


def build_fixture(event: GoldenEvent, history: pd.Series, workers: int = 4) -> dict:
    """Cut the event's history slice and fit its band from 28 pseudo-issues."""
    from gridcast.eval.backtest import refit_points

    t0 = issue_time(event.target)
    lo = t0 - pd.Timedelta(days=HISTORY_DAYS + 31)
    hi = target_slots(event.target)["ts_utc"].max() + pd.Timedelta(minutes=30)  # end of D
    cut = history[(history.index >= lo) & (history.index < hi)]
    model = MSTLForecaster()
    cal_dates = [event.target - timedelta(days=k) for k in range(30, 1, -1)]
    pts = refit_points(cut, {model.name: {}}, [*cal_dates, event.target], workers)
    pts["y"] = cut.reindex(pts["ts_utc"]).to_numpy()
    band = rolling_bands(pts, 28)[pd.Timestamp(event.target)]
    keep = cut[cut.index >= t0 - pd.Timedelta(days=HISTORY_DAYS)]
    return {
        "history": keep.rename("y").rename_axis("ts_utc").reset_index(),
        "band": asdict(band),
    }


def save_fixture(event: GoldenEvent, fixture: dict, root: Path = FIXTURES) -> None:
    root.mkdir(parents=True, exist_ok=True)
    fixture["history"].to_parquet(root / f"{event.key}.parquet", index=False)
    meta = root / "bands.json"
    bands = json.loads(meta.read_text()) if meta.exists() else {}
    bands[event.key] = fixture["band"]
    meta.write_text(json.dumps(bands, indent=2, sort_keys=True))


def load_fixture(event: GoldenEvent, root: Path = FIXTURES) -> tuple[pd.Series, RelativeBand]:
    df = pd.read_parquet(root / f"{event.key}.parquet")
    band = json.loads((root / "bands.json").read_text())[event.key]
    return df.set_index("ts_utc")["y"], RelativeBand(**band)


def _synthetic_actuals(event: GoldenEvent, fc: pd.DataFrame, y: np.ndarray) -> np.ndarray:
    if event.synthetic != "flatline":
        return y
    local = pd.DatetimeIndex(fc["ts_paris"])
    frozen = (local.hour >= 14) & ((local.hour < 16) | ((local.hour == 16) & (local.minute <= 30)))
    y = y.copy()
    y[frozen] = y[np.flatnonzero(frozen)[0]]
    return y


def replay(event: GoldenEvent, history: pd.Series, band: RelativeBand) -> ReplayResult:
    fc = forecast_day(MSTLForecaster(), history, event.target, band=band)
    y = _synthetic_actuals(event, fc, history.reindex(fc["ts_utc"]).to_numpy(dtype=float))
    found = alerts.evaluate(fc.assign(y=y))
    n_load = sum(a.kind == "load" for a in found)
    n_dq = sum(a.kind.startswith("dq") for a in found)

    reasons = []
    if len(fc) != event.expect_slots:
        reasons.append(f"{len(fc)} slots, expected {event.expect_slots}")
    if event.max_load_alerts is not None and n_load > event.max_load_alerts:
        reasons.append(f"{n_load} load alerts, expected <= {event.max_load_alerts}")
    if n_load < event.min_load_alerts:
        reasons.append(f"{n_load} load alerts, expected >= {event.min_load_alerts}")
    if event.expect_dq != (n_dq > 0):
        reasons.append(f"{n_dq} DQ alerts, expected {'some' if event.expect_dq else 'none'}")
    return ReplayResult(
        key=event.key,
        slots=len(fc),
        load_alerts=n_load,
        dq_alerts=n_dq,
        mae_mw=float(np.nanmean(np.abs(y - fc["q50"].to_numpy()))),
        passed=not reasons,
        reasons=reasons,
    )


def alert_times(event: GoldenEvent, history: pd.Series, band: RelativeBand) -> list[str]:
    """Paris times of every alert, for reports."""
    fc = forecast_day(MSTLForecaster(), history, event.target, band=band)
    y = _synthetic_actuals(event, fc, history.reindex(fc["ts_utc"]).to_numpy(dtype=float))
    return [f"{a.kind}@{a.ts_utc.tz_convert(PARIS):%H:%M}" for a in alerts.evaluate(fc.assign(y=y))]


def replay_gbm_smoke(card) -> list[ReplayResult]:
    """Synthetic 13-region golden smoke replays for a candidate ``GbmCard``."""
    from gridcast import features as F
    from gridcast import live_features as L
    from gridcast.models.reconcile import reconcile_frame

    scenarios = [
        ("gbm_normal_weekday", date(2026, 11, 18), 8.0, False),
        ("gbm_autumn_dst_plus_2d", date(2026, 10, 27), 11.0, True),
        ("gbm_cold_onset", date(2026, 12, 10), -1.0, False),
    ]
    forecaster = card.forecaster()
    corr = card.corrections()
    bottom = card.regions[1:]
    results: list[ReplayResult] = []

    for key, target, base_temp, drop_autumn_dst in scenarios:
        lo_day = target - timedelta(days=L.LOAD_DAYS + 2)
        slots = L.slot_frame(lo_day, target)
        if drop_autumn_dst:
            omit = pd.to_datetime(["2026-10-25 00:00", "2026-10-25 00:30"], utc=True)
            slots = slots[~slots["ts_utc"].isin(omit)].reset_index(drop=True)
        shape = 1.0 + 0.15 * np.sin((slots["slot_of_day"] / 48.0 - 0.3) * 2 * np.pi)
        load_parts = [
            pd.DataFrame(
                {
                    "region_code": r,
                    "ts_utc": slots["ts_utc"],
                    "consumption_mw": (1500.0 * (k + 1) * shape).round(),
                }
            )
            for k, r in enumerate(bottom)
        ]
        reg_load = pd.concat(load_parts, ignore_index=True)
        nat_load = reg_load.groupby("ts_utc", as_index=False)["consumption_mw"].sum()
        load = pd.concat([nat_load.assign(region_code="FR"), reg_load], ignore_index=True)

        temp_parts = [
            pd.DataFrame(
                {
                    "region_code": r,
                    "ts_utc": slots["ts_utc"],
                    "value": base_temp
                    + 2.0 * np.sin((slots["slot_of_day"] / 48.0 - 0.3) * 2 * np.pi),
                }
            )
            for r in card.regions
        ]
        temp_df = pd.concat(temp_parts, ignore_index=True)
        rows = L.mart_rows(load, temp_df, temp_df, target, card.regions)
        feats = F.build_features(rows, "fc")
        tgt = (rows["paris_date"] == pd.Timestamp(target)).to_numpy()
        rows_t, feats_t = rows[tgt].reset_index(drop=True), feats[tgt].reset_index(drop=True)

        pred = forecaster.predict(feats_t[card.features])
        out = rows_t[["region_code", "ts_utc", "ts_paris"]].copy()
        for q in ("q05", "q50", "q95"):
            out[q] = pred[q].to_numpy() * rows_t["mean_d9_to_d2_mw"].to_numpy()
        out = reconcile_frame(out, card.projection, bottom)
        for reg, idx in out.groupby("region_code").groups.items():
            lo_b, hi_b = corr[reg].apply(*(out.loc[idx, q] for q in ("q05", "q50", "q95")))
            out.loc[idx, "q05"], out.loc[idx, "q95"] = lo_b, hi_b

        reasons: list[str] = []
        if out[["q05", "q50", "q95"]].isna().any().any():
            reasons.append("NaN quantiles produced")
        if not (
            (out["q05"] >= 0).all()
            and (out["q05"] <= out["q50"]).all()
            and (out["q50"] <= out["q95"]).all()
        ):
            reasons.append("quantile ordering or non-negativity violated")
        wide = out.pivot_table(index="ts_utc", columns="region_code", values="q50")
        if not np.allclose(wide["FR"], wide[bottom].sum(axis=1), rtol=1e-6):
            reasons.append("hierarchy coherence FR != sum(regions)")
        results.append(
            ReplayResult(
                key=key,
                slots=len(wide),
                load_alerts=0,
                dq_alerts=0,
                mae_mw=0.0,
                passed=not reasons,
                reasons=reasons,
            )
        )
    return results
