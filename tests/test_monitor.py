"""Hourly alert job on a synthetic archive: judged slots, incidents, append-only records."""

import numpy as np
import pandas as pd
import pytest

from gridcast import monitor
from gridcast.store import LocalStore, read_parquet_tree, to_parquet_bytes
from gridcast.timegrid import target_slots

TARGET = pd.Timestamp("2026-12-12").date()
REGIONS = ["FR", "11", "24"]


def forecast(version="prod-v1", level=1000.0):
    slots = target_slots(TARGET)
    frames = [
        slots.assign(
            region_code=r,
            target_date=pd.Timestamp(TARGET),
            q05=level * 0.95,
            q50=level,
            q95=level * 1.05,
            model="m",
            model_version=version,
            issue_at_utc=pd.Timestamp("2026-12-11 11:00", tz="UTC"),
            data_as_of_utc=pd.Timestamp("2026-12-11 10:30", tz="UTC"),
            issued_at_utc=pd.Timestamp("2026-12-11 11:40", tz="UTC"),
        )
        for r in REGIONS
    ]
    return pd.concat(frames, ignore_index=True)


def revisions(values: dict[str, np.ndarray], upto: pd.Timestamp):
    ts = target_slots(TARGET)["ts_utc"]
    rows = []
    for r, v in values.items():
        for t, y in zip(ts, v, strict=True):
            if t < upto:
                rows.append((r, t, t + pd.Timedelta(minutes=20), float(y)))
    df = pd.DataFrame(rows, columns=["region_code", "ts_utc", "ingested_at_utc", "consommation"])
    return df[df["region_code"] == "FR"], df[df["region_code"] != "FR"]


@pytest.fixture
def store(tmp_path):
    s = LocalStore(tmp_path)
    s.commit({f"forecasts/date={TARGET}/prod-v1__20261211T114000Z.parquet":
              to_parquet_bytes(forecast())}, "fc")  # fmt: skip
    return s


def seed(store, values, upto):
    nat, reg = revisions(values, upto)
    store.commit(
        {
            f"revisions/national_tr/date=x/{upto:%H%M}.parquet": to_parquet_bytes(nat),
            f"revisions/regional_tr/date=x/{upto:%H%M}.parquet": to_parquet_bytes(reg),
        },
        "rev",
    )


def flat_ok(n=48):
    rng = np.random.default_rng(0)
    return 1000 + rng.normal(0, 10, n)  # inside the band, never 4 equal values


def test_quiet_day_records_nothing(store):
    seed(store, {r: flat_ok() for r in REGIONS}, pd.Timestamp("2026-12-12 23:00", tz="UTC"))
    out = monitor.run(store, "prod-v1", now=pd.Timestamp("2026-12-12 23:20", tz="UTC"))
    assert out["new_alerts"] == 0 and out["forecasts"][str(TARGET)] == "prod-v1"
    assert store.list("alerts/") == []


def test_two_regions_one_incident_and_no_repeat(store):
    vals = {r: flat_ok() for r in REGIONS}
    for r in ("11", "24"):
        vals[r][20:24] = 1300.0 + np.arange(4)  # 3 band widths above, 4 slots
    now = pd.Timestamp("2026-12-12 23:20", tz="UTC")
    seed(store, vals, pd.Timestamp("2026-12-12 23:00", tz="UTC"))
    out = monitor.run(store, "prod-v1", now=now)
    rec = read_parquet_tree(store, "alerts/")
    assert set(rec["region_code"]) == {"11", "24"} and (rec["kind"] == "load").all()
    assert len(set(rec["incident_id"])) == 1 and out["new_incidents"] == 1
    assert len(out["pages"]) == 1
    # The next hourly run finds the same alerts and commits nothing.
    again = monitor.run(store, "prod-v1", now=now + pd.Timedelta(hours=1))
    assert again["new_alerts"] == 0 and len(store.list("alerts/")) == 1


def test_recent_slots_are_not_missing_yet(store):
    upto = pd.Timestamp("2026-12-12 12:00", tz="UTC")
    seed(store, {r: flat_ok() for r in REGIONS}, upto)
    soon = monitor.run(store, "prod-v1", now=upto + pd.Timedelta(minutes=80))
    assert soon["new_alerts"] == 0
    late = monitor.run(store, "prod-v1", now=upto + pd.Timedelta(hours=3))
    rec = read_parquet_tree(store, "alerts/")
    assert late["new_alerts"] == 3 and set(rec["kind"]) == {"dq_missing"}
    assert rec["incident_id"].str.startswith("dq-").all() and late["new_incidents"] == 1


def test_production_forecast_is_preferred(store):
    store.commit(
        {f"forecasts/date={TARGET}/zz-other__20261211T235900Z.parquet":
         to_parquet_bytes(forecast("zz-other", level=5000.0))}, "other",
    )  # fmt: skip
    seed(store, {r: flat_ok() for r in REGIONS}, pd.Timestamp("2026-12-12 23:00", tz="UTC"))
    now = pd.Timestamp("2026-12-12 23:20", tz="UTC")
    assert monitor.run(store, "prod-v1", now=now)["new_alerts"] == 0
    assert monitor.run(store, None, now=now)["new_alerts"] > 0  # the other model is way off


def test_incidents_continue_across_runs():
    t = pd.Timestamp("2026-12-12 10:00", tz="UTC")
    known = pd.DataFrame({"kind": ["load"], "ts_utc": [t], "incident_id": ["load-20261212T1000Z"]})
    new = pd.DataFrame(
        {"kind": ["load", "load"], "ts_utc": [t + pd.Timedelta(hours=1), t + pd.Timedelta(hours=4)]}
    )
    out = monitor.assign_incidents(new, known)
    assert out["incident_id"].tolist() == ["load-20261212T1000Z", "load-20261212T1400Z"]
    assert out["new_incident"].tolist() == [False, True]


def test_a_lasting_deviation_is_one_incident_not_one_every_cooldown():
    from gridcast.monitor import COOLDOWN, assign_incidents

    t0 = pd.Timestamp("2026-12-11 10:00", tz="UTC")
    new = pd.DataFrame(
        {"kind": "load", "region_code": "53", "ts_utc": [t0 + k * COOLDOWN for k in range(4)]}
    )
    out = assign_incidents(new, pd.DataFrame())
    assert len(set(out["incident_id"])) == 1 and out["new_incident"].sum() == 1
    later = new.assign(ts_utc=t0 + 3 * COOLDOWN + pd.Timedelta(minutes=30) + COOLDOWN)
    assert assign_incidents(later, out)["new_incident"].sum() == 1  # a gap > 2 h: new one
