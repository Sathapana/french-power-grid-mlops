"""Nuclear supply detector (ADR-0014): golden replays and a synthetic grid."""

from datetime import date

import numpy as np
import pandas as pd
import pytest

from gridcast import monitor, supply
from gridcast.eval import supply_golden


@pytest.mark.parametrize("event", supply_golden.EVENTS, ids=lambda e: e.key)
def test_golden_event(event):
    out = supply_golden.replay(event)
    assert out["passed"], out


def grid(days=130, end="2026-11-26", drop_on=None, drop_mw=5000.0, seed=0):
    """Synthetic France: nuclear follows residual demand; optional drop 08:00-16:00 Paris."""
    rng = np.random.default_rng(seed)
    last = pd.Timestamp(end, tz="Europe/Paris") + pd.Timedelta(hours=23, minutes=30)
    ts = pd.date_range(end=last, periods=days * 48, freq="30min").tz_convert("UTC")
    local = ts.tz_convert("Europe/Paris")
    hour = local.hour + local.minute / 60
    cons = 55000 + 7000 * np.sin((hour - 7) / 24 * 2 * np.pi) - 6000 * (local.day_of_week >= 5)
    wind = 6000 + 2000 * np.sin(np.arange(len(ts)) / 200) + rng.normal(0, 300, len(ts))
    solar = np.clip(4000 * np.sin((hour - 6) / 12 * np.pi), 0, None)
    nuclear = 20000 + 0.5 * (cons - wind - solar) + rng.normal(0, 250, len(ts))
    df = pd.DataFrame({"ts_utc": ts, "consumption_mw": cons, "nuclear_mw": nuclear,
                       "wind_mw": wind, "solar_mw": solar})  # fmt: skip
    if drop_on is not None:
        day = pd.Series(local.date, index=df.index) == pd.Timestamp(drop_on).date()
        df.loc[day & (hour >= 8) & (hour < 16), "nuclear_mw"] -= drop_mw
    return df


def test_a_weekday_drop_alerts_and_a_quiet_week_does_not():
    quiet = grid()
    days = [date(2026, 11, d) for d in range(20, 27)]
    assert supply.detect(quiet, days=days) == []
    hit = supply.detect(grid(drop_on="2026-11-26"), days=days)
    assert len(hit) == 1 and hit[0].ts_utc.tz_convert("Europe/Paris").date() == date(2026, 11, 26)
    assert hit[0].severity >= 1 and "GW below expected" in hit[0].detail


def test_weekends_holidays_and_christmas_are_not_scored():
    hol = frozenset({date(2026, 11, 11)})
    assert not supply.eligible(pd.Timestamp("2026-11-22"), hol)  # Sunday
    assert not supply.eligible(pd.Timestamp("2026-11-11"), hol)
    assert not supply.eligible(pd.Timestamp("2026-12-28"), hol)
    assert supply.eligible(pd.Timestamp("2026-11-26"), hol)
    sunday = grid(end="2026-11-22", drop_on="2026-11-22")
    assert supply.detect(sunday, days=[date(2026, 11, 22)]) == []


def test_live_values_and_monitor_rows():
    g = grid(drop_on="2026-11-26")
    nat = g.rename(columns={v: k for k, v in supply.TR_NAMES.items()}).assign(
        region_code="FR", ingested_at_utc=g["ts_utc"] + pd.Timedelta(minutes=20)
    )
    stale = nat.iloc[-100:].assign(
        nucleaire=0.0, ingested_at_utc=nat["ingested_at_utc"].iloc[-100:] - pd.Timedelta(minutes=5)
    )  # an older revision of the same slots: never used
    now = pd.Timestamp("2026-11-27 12:00", tz="UTC")
    rows = monitor.supply_alerts(
        pd.concat([stale, nat]), now, [date(2026, 11, 26), date(2026, 11, 27)]
    )
    assert len(rows) == 1 and rows["kind"].iloc[0] == "supply_nuclear"
    assert rows["region_code"].iloc[0] == "FR" and np.isnan(rows["q05"].iloc[0])
    assert monitor.family("supply_nuclear") == "supply"


def test_a_lasting_outage_is_one_incident():
    t = pd.Timestamp("2026-11-24 05:30", tz="UTC")
    times = [t, t + pd.Timedelta(hours=18), t + pd.Timedelta(hours=42)]
    new = pd.DataFrame({"kind": ["supply_nuclear"] * 3, "ts_utc": times})
    out = monitor.assign_incidents(new, pd.DataFrame(columns=["kind", "ts_utc", "incident_id"]))
    assert len(set(out["incident_id"])) == 1 and out["new_incident"].sum() == 1


def test_replay_over_history_finds_the_outages_as_one_incident(tmp_path, monkeypatch):
    from pathlib import Path

    from gridcast import dashboard
    from gridcast.store import LocalStore, to_parquet_bytes

    grid = pd.read_parquet(supply_golden.FIXTURES / "outages_2022_03_14.parquet")
    alerts, scores = monitor.replay_supply(grid, date(2022, 3, 7))
    days = set(alerts["target_date"].dt.date)
    assert date(2022, 3, 14) in days  # the first flagged day of the 2022 outages
    assert len(set(alerts["incident_id"])) == 1  # consecutive flagged days: one incident
    assert scores["ts_utc"].min().tz_convert("Europe/Paris").date() == date(2022, 3, 7)
    assert scores["z"].dtype == "float32"

    alerts["note"] = ""
    inc = dashboard.supply_incident_list(alerts)
    assert len(inc) == 1 and inc.loc[0, "z"] < -supply.K
    assert inc.loc[0, "cause"].startswith("reactors shut")

    store = LocalStore(tmp_path)
    store.commit(
        {"backtests/supply/alerts.parquet": to_parquet_bytes(alerts),
         "backtests/supply/scores.parquet": to_parquet_bytes(scores),
         "backtests/supply/meta.json": b'{"version": "v", "k": 4.5, "first": "2022-03-07",'
                                       b' "last": "2022-03-14", "alerts": 1, "incidents": 1}'},
        "supply replay",
    )  # fmt: skip
    a, s, meta = dashboard.load_supply_replay(store)
    assert len(a) == len(alerts) and "ts_paris" in s and meta["k"] == 4.5

    testing = pytest.importorskip("streamlit.testing.v1")
    monkeypatch.setenv("GRIDCAST_STORE", f"local:{tmp_path}")
    page = Path(__file__).resolve().parents[1] / "app" / "views" / "backtest.py"
    at = testing.AppTest.from_file(str(page), default_timeout=60).run()
    # No load backtest in this archive: the page says so and stops before the supply part.
    assert not at.exception and at.info


def test_live_scores_on_consolidated_history_like_the_replay(tmp_path):
    from gridcast.store import LocalStore, to_parquet_bytes

    grid = pd.read_parquet(supply_golden.FIXTURES / "outages_2022_03_14.parquet")
    grid["ts_utc"] = pd.to_datetime(grid["ts_utc"], utc=True)
    now = pd.Timestamp("2022-03-14 23:00", tz="UTC")
    cut = pd.Timestamp("2022-02-20 23:00", tz="UTC")  # tr starts here, like Sept 2026
    seed, recent = grid[grid["ts_utc"] < cut], grid[grid["ts_utc"] >= cut]
    # The tr log: French column names, one revision per slot, ingested 20 min after.
    tr = recent.rename(columns={v: k for k, v in supply.TR_NAMES.items()}).assign(
        region_code="FR", ingested_at_utc=recent["ts_utc"] + pd.Timedelta(minutes=20)
    )
    # One consolidated month archived by `reconcile`, overlapping the seed: it wins.
    month = seed[seed["ts_utc"] >= "2022-01-31 23:00"]
    month = month.rename(columns={v: k for k, v in supply.TR_NAMES.items()}).assign(
        region_code="FR", nature="Données consolidées"
    )
    store = LocalStore(tmp_path)
    store.commit(
        {supply.HISTORY: to_parquet_bytes(seed.assign(nuclear_mw=seed["nuclear_mw"] + 1)),
         f"{supply.CONSOLIDATED}month=2022-02.parquet": to_parquet_bytes(month)},
        "history",
    )  # fmt: skip
    history = monitor.supply_history(store)
    assert len(history) == 2 and "nucleaire" in history[0]  # the reconciled month comes first

    merged = supply.with_history(supply.latest_values(tr, now), history, now)
    feb = merged[merged["ts_utc"] >= "2022-01-31 23:00"].iloc[0]
    assert feb["nuclear_mw"] == month["nucleaire"].iloc[0]  # month beats the (+1) seed
    jan = merged[merged["ts_utc"] < "2022-01-31 23:00"]
    assert (
        jan["nuclear_mw"].to_numpy()
        == seed.loc[seed["ts_utc"] < "2022-01-31 23:00", "nuclear_mw"].to_numpy() + 1
    ).all()  # noqa: E501

    live = monitor.supply_alerts(tr, now, [date(2022, 3, 14)], [month.assign(), seed])
    full = supply.detect(grid[grid["ts_utc"] <= now], days=[date(2022, 3, 14)])
    assert len(live) == len(full) == 1
    assert live.loc[0, "detail"] == full[0].detail  # same z, same shortfall
    alone = monitor.supply_alerts(tr, now, [date(2022, 3, 14)])
    assert alone.empty  # 3 weeks of tr alone cannot score at all


def test_zero_scale_does_not_emit_inf_or_false_alert():
    last = pd.Timestamp("2026-11-26", tz="Europe/Paris") + pd.Timedelta(hours=23, minutes=30)
    ts = pd.date_range(end=last, periods=130 * 48, freq="30min").tz_convert("UTC")
    local = ts.tz_convert("Europe/Paris")
    hour = local.hour + local.minute / 60
    # Identical weekday inputs -> identical residuals -> MAD scale == 0.0 exactly.
    df = pd.DataFrame(
        {
            "ts_utc": ts,
            "consumption_mw": np.full(len(ts), 55000.0),
            "nuclear_mw": np.full(len(ts), 40000.0),
            "wind_mw": np.full(len(ts), 6000.0),
            "solar_mw": np.zeros(len(ts)),
        }
    )
    # Negative blip on the last day: must produce NaN z (scale == 0), never -inf / false alert.
    day = pd.Series(local.date, index=df.index) == date(2026, 11, 26)
    df.loc[day & (hour >= 8) & (hour < 16), "nuclear_mw"] -= 100.0
    sc = supply.scores(supply.prepare(df))
    assert not np.isinf(sc["z"]).any()
    last_day = sc[sc["paris_date"] == pd.Timestamp("2026-11-26")]
    assert last_day["mean6h_mw"].lt(0).any()
    assert last_day["z"].isna().all()
    assert supply.detect(df, days=[date(2026, 11, 26)]) == []


def test_missing_slots_do_not_compress_rolling_windows():
    g = grid()
    local = g["ts_utc"].dt.tz_convert("Europe/Paris")
    # Drop a 2-hour block (08:00-10:00 Paris) on 2026-11-26.
    gap = (local.dt.date == date(2026, 11, 26)) & (local.dt.hour >= 8) & (local.dt.hour < 10)
    g_gap = g.loc[~gap].reset_index(drop=True)
    sc = supply.scores(supply.prepare(g_gap))
    sc_local = sc["ts_utc"].dt.tz_convert("Europe/Paris")
    # At 10:30 Paris, only 2 slots exist since the gap, so the 6 h window must be NaN.
    after_gap = sc[
        (sc_local.dt.date == date(2026, 11, 26))
        & (sc_local.dt.hour == 10)
        & (sc_local.dt.minute == 30)
    ]
    assert len(after_gap) == 1 and pd.isna(after_gap["mean6h_mw"].iloc[0])
    # At 16:00 Paris (12 consecutive slots from 10:30..16:00), the 6 h mean is finite again.
    recovered = sc[
        (sc_local.dt.date == date(2026, 11, 26))
        & (sc_local.dt.hour == 16)
        & (sc_local.dt.minute == 0)
    ]
    assert len(recovered) == 1 and pd.notna(recovered["mean6h_mw"].iloc[0])
