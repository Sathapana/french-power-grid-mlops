"""tr vs consolidated reconciliation (ADR-0016) on a synthetic month."""

import numpy as np
import pandas as pd
import pytest

from gridcast import consolidation as C
from gridcast.store import LocalStore, read_parquet, to_parquet_bytes

MONTH = "2026-09"
START, END = C.month_bounds(MONTH)


def test_month_bounds_follow_paris():
    assert pd.Timestamp("2026-08-31 22:00", tz="UTC") == START
    assert pd.Timestamp("2026-09-30 22:00", tz="UTC") == END
    s, e = C.month_bounds("2026-10")  # DST ends on 25 Oct: 31 days + 1 h
    assert e - s == pd.Timedelta(days=31, hours=1)


@pytest.fixture
def store(tmp_path):
    s = LocalStore(tmp_path)
    ts = pd.date_range(START, END, freq="30min", inclusive="left")
    y = 1000.0 + 100 * np.sin(np.arange(len(ts)) / 48 * 2 * np.pi)
    first = pd.DataFrame({"region_code": "FR", "ts_utc": ts, "consommation": y + 20,
                          "ingested_at_utc": ts + pd.Timedelta("20min")})  # fmt: skip
    bad = (ts >= "2026-09-10 08:00") & (ts < "2026-09-10 11:00")
    first.loc[bad, "consommation"] = 400.0  # a glitch in the feed, fixed later
    later = first.assign(consommation=y + 5, ingested_at_utc=ts + pd.Timedelta(days=2))
    later = later[ts < "2026-09-20"]  # only the first 20 days were re-snapshotted
    s.commit({"revisions/national_tr/date=x/r.parquet":
              to_parquet_bytes(pd.concat([first, later]))}, "rev")  # fmt: skip
    day = pd.Timestamp("2026-09-10")
    slots = ts[
        (ts >= day.tz_localize("Europe/Paris"))
        & (ts < (day + pd.Timedelta(days=1)).tz_localize("Europe/Paris"))
    ]  # noqa: E501
    q50 = 1000.0 + 100 * np.sin(np.flatnonzero(np.isin(ts, slots)) / 48 * 2 * np.pi)
    band = {"q05": q50 - 50, "q50": q50, "q95": q50 + 50}
    fc = pd.DataFrame({"region_code": "FR", "ts_utc": slots, "target_date": day, **band,
                       "model_version": "prod"})  # fmt: skip
    s.commit({"forecasts/date=2026-09-10/prod__20260909T114000Z.parquet":
              to_parquet_bytes(fc)}, "fc")  # fmt: skip
    t = pd.Timestamp("2026-09-10 08:00", tz="UTC")
    alert = pd.DataFrame([{"alert_id": "a1", "incident_id": "load-20260910T0800Z",
                           "kind": "load", "region_code": "FR", "target_date": day,
                           "ts_utc": t, "model_version": "prod"}])  # fmt: skip
    s.commit({"alerts/date=2026-09-10/x.parquet": to_parquet_bytes(alert)}, "alert")
    cons = pd.DataFrame({"region_code": "FR", "ts_utc": ts, "consommation": y,
                         "nature": C.CONSOLIDATED})  # fmt: skip
    return s, cons


def test_revisions_scores_and_vanishing_alerts(store):
    s, cons = store
    r = C.reconcile_month(s, MONTH, [cons])
    assert r["versions"] == ["prod"] and r["matched_slots"] == r["consolidated_slots"] == 1440
    rev = r["revisions"][0]
    assert rev["latest_mae_mw"] < rev["first_mae_mw"]
    assert rev["first_bias_mw"] > 0 and rev["prompt_slots"] == 1440
    assert 0.6 < rev["revised_share"] < 0.7  # 19.x of 30 days were re-snapshotted
    sc = r["scores"][0]
    assert sc["slots"] == 48 and sc["mae_cons_mw"] == pytest.approx(0, abs=1e-6)
    gone = [{"alert_id": "a1", "incident_id": "load-20260910T0800Z"}]
    assert r["alerts"] == {"load_alerts": 1, "kept": 0, "vanished": gone}


def test_due_months_and_the_monthly_run(store, monkeypatch):
    s, cons = store
    until = pd.Timestamp("2026-10-31 22:45", tz="UTC")
    assert C.due_months(s, until) == ["2026-09", "2026-10"]
    assert C.due_months(s, pd.Timestamp("2026-09-30 21:00", tz="UTC")) == []
    monkeypatch.setattr(C, "consolidated_until", lambda http: until)
    monkeypatch.setattr(C, "fetch_month", lambda client, m: {"national_cons_def": cons})
    out = C.run(s, client=None, http=None, months=["2026-09"])
    assert out["months"][0]["matched_slots"] == 1440
    assert read_parquet(s, "consolidated/national_cons_def/month=2026-09.parquet") is not None
    assert C.due_months(s, until) == ["2026-10"]


def test_next_month_first_day_alerts_not_vanished(store):
    s, cons = store
    next_day = pd.Timestamp("2026-10-01")
    next_alert = pd.DataFrame(
        [
            {
                "alert_id": "a_oct1",
                "incident_id": "load-20261001T0800Z",
                "kind": "load",
                "region_code": "FR",
                "target_date": next_day,
                "ts_utc": pd.Timestamp("2026-10-01 08:00", tz="UTC"),
                "model_version": "prod",
            }
        ]
    )
    s.commit({"alerts/date=2026-10-01/x.parquet": to_parquet_bytes(next_alert)}, "oct1 alert")
    r = C.reconcile_month(s, MONTH, [cons])
    assert r["alerts"]["load_alerts"] == 1
    assert all(v["alert_id"] != "a_oct1" for v in r["alerts"]["vanished"])

    # Direct alert_report call with [start, end) also excludes out-of-month alerts.
    rep = C.alert_report(next_alert, pd.DataFrame(), cons, start=START, end=END)
    assert rep == {"load_alerts": 0, "kept": 0, "vanished": []}
