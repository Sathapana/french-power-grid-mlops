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
