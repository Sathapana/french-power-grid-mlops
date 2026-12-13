"""Dashboard data and page (ADR-0012), on a synthetic archive."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from gridcast import dashboard as D
from gridcast.store import LocalStore, to_parquet_bytes
from gridcast.timegrid import target_slots

DAY = pd.Timestamp("2026-12-11").date()
NOW = pd.Timestamp("2026-12-12 10:00", tz="UTC")


def forecast(version, issued, level, regions=("FR", "53")):
    slots = target_slots(DAY)
    return pd.concat(
        [
            slots.assign(
                region_code=r,
                target_date=pd.Timestamp(DAY),
                q05=level - 100.0,
                q50=level,
                q95=level + 100.0,
                model_version=version,
                issued_at_utc=pd.Timestamp(issued, tz="UTC"),
            )
            for r in regions
        ],
        ignore_index=True,
    )


@pytest.fixture
def store(tmp_path):
    s = LocalStore(tmp_path)
    ts = target_slots(DAY)["ts_utc"]
    fr = pd.DataFrame(
        {
            "region_code": "FR",
            "ts_utc": ts,
            "ingested_at_utc": ts + pd.Timedelta(minutes=20),
            "consommation": 1000.0,
            "prevision_j1": 1010.0,
        }
    )
    old = fr.assign(
        consommation=0.0, ingested_at_utc=fr["ingested_at_utc"] - pd.Timedelta(minutes=5)
    )
    reg = fr.drop(columns="prevision_j1").assign(region_code="53", consommation=500.0)
    s.commit(
        {
            "forecasts/date=2026-12-11/prod__a.parquet": to_parquet_bytes(
                forecast("prod", "2026-12-10 11:40", 1050.0)
            ),
            # A re-issue of the same version: only the newest counts.
            "forecasts/date=2026-12-11/prod__b.parquet": to_parquet_bytes(
                forecast("prod", "2026-12-10 12:10", 1000.0)
            ),
            "forecasts/date=2026-12-11/base__a.parquet": to_parquet_bytes(
                forecast("base", "2026-12-10 11:40", 1300.0, regions=("FR",))
            ),
            "revisions/national_tr/date=2026-12-11/a.parquet": to_parquet_bytes(
                pd.concat([old, fr])
            ),
            "revisions/regional_tr/date=2026-12-11/a.parquet": to_parquet_bytes(reg),
        },
        "seed",
    )
    return s


def test_window_keeps_latest_issue_and_latest_actual(store):
    w = D.load_window(store, days=3, now=NOW)
    assert set(w.forecasts.groupby("model_version").size()) == {48, 96}
    assert (w.forecasts.loc[w.forecasts["model_version"] == "prod", "q50"] == 1000.0).all()
    assert (w.actuals.loc[w.actuals["region_code"] == "FR", "y"] == 1000.0).all()
    assert len(w.rte) == 48 and (w.rte["rte_d1_mw"] == 1010.0).all()


def test_scores_per_model_region_and_rte(store):
    s = D.live_scores(D.load_window(store, days=3, now=NOW)).set_index(
        ["model_version", "region_code"]
    )
    assert s.loc[("prod", "FR"), "mae_mw"] == 0 and s.loc[("prod", "FR"), "coverage90"] == 1
    assert s.loc[("prod", "53"), "mae_mw"] == 500 and s.loc[("prod", "53"), "coverage90"] == 0
    assert s.loc[("base", "FR"), "mae_mw"] == 300
    assert s.loc[("RTE prevision_j1", "FR"), "mae_mw"] == 10
    assert np.isnan(s.loc[("RTE prevision_j1", "FR"), "coverage90"])


def test_day_frame_puts_production_first(store):
    w = D.load_window(store, days=3, now=NOW)
    assert D.production_version(w.forecasts, "missing") == "prod"  # newest issue wins
    day = D.day_frame(w, DAY, "FR", "prod")
    assert {"q05", "q50", "q95", "q50:base", "y", "rte_d1_mw"} <= set(day.columns)
    assert len(day) == 48
    assert D.day_frame(w, DAY, "11", "prod").empty


def test_page_renders(store, monkeypatch):
    testing = pytest.importorskip("streamlit.testing.v1")
    monkeypatch.setenv("GRIDCAST_STORE", f"local:{store.root}")
    monkeypatch.setenv("GRIDCAST_MODEL_CARD", "no-such-card.json")
    monkeypatch.setenv("GRIDCAST_DASHBOARD_NOW", str(NOW.tz_localize(None)))
    page = Path(__file__).resolve().parents[1] / "app" / "views" / "live.py"
    at = testing.AppTest.from_file(str(page), default_timeout=60).run()
    assert not at.exception, at.exception
    assert any("France" in h.value for h in at.subheader)
    assert any("production model." in c.value for c in at.caption)
    assert not any("Chart(" in c.value for c in at.caption)
    assert len(at.dataframe) >= 1  # live scores


def test_alerts_carry_their_issue_and_verdict(store):
    t = pd.Timestamp("2026-12-11 10:00", tz="UTC")
    al = pd.DataFrame(
        [{"alert_id": "a1", "incident_id": "load-20261211T1000Z", "region_code": "53",
          "kind": "load", "ts_utc": t, "ts_paris": t.tz_convert("Europe/Paris").tz_localize(None),
          "severity": 1.4, "detail": "above band", "model_version": "prod",
          "target_date": pd.Timestamp(DAY)}]
    )  # fmt: skip
    labels = pd.DataFrame(
        [{"incident_id": "load-20261211T1000Z", "family": "load", "issue_number": 7,
          "issue_url": "https://github.com/o/r/issues/7", "state": "closed",
          "verdict": "weather_regime"}]
    )  # fmt: skip
    store.commit(
        {"alerts/date=2026-12-11/x.parquet": to_parquet_bytes(al),
         "labels/incidents.parquet": to_parquet_bytes(labels)}, "labels",
    )  # fmt: skip
    w = D.load_window(store, days=3, now=NOW)
    row = D.alerts_with_labels(w).iloc[0]
    assert row["verdict"] == "weather_regime" and row["region"] == "Bretagne"
    testing = pytest.importorskip("streamlit.testing.v1")
    import os

    os.environ["GRIDCAST_STORE"] = f"local:{store.root}"
    os.environ["GRIDCAST_DASHBOARD_NOW"] = str(NOW.tz_localize(None))
    os.environ["GRIDCAST_MODEL_CARD"] = "no-such-card.json"
    try:
        page = Path(__file__).resolve().parents[1] / "app" / "views" / "live.py"
        at = testing.AppTest.from_file(str(page), default_timeout=60).run()
        assert not at.exception, at.exception
        assert any("precision" in h.value for h in at.subheader)
    finally:
        for k in ("GRIDCAST_STORE", "GRIDCAST_DASHBOARD_NOW", "GRIDCAST_MODEL_CARD"):
            os.environ.pop(k, None)


def test_static_page_embeds_days_and_tables(store, tmp_path):
    import json
    import re

    from gridcast import jobs

    t = pd.Timestamp("2026-12-11 10:00", tz="UTC")
    al = pd.DataFrame(
        [{"alert_id": "a1", "incident_id": "load-x", "region_code": "53", "kind": "load",
          "ts_utc": t, "ts_paris": t.tz_convert("Europe/Paris").tz_localize(None),
          "severity": 1.4, "detail": "above band </script><b>", "model_version": "prod",
          "target_date": pd.Timestamp(DAY)}]
    )  # fmt: skip
    store.commit({"alerts/date=2026-12-11/x.parquet": to_parquet_bytes(al)}, "alert")
    out = jobs.site(f"local:{store.root}", None, str(tmp_path / "index.html"), now=str(NOW))
    assert out["production"] == "prod" and "pushed" not in out
    page = (tmp_path / "index.html").read_text(encoding="utf-8")
    raw = re.search(r'<script id="data" type="application/json">(.*?)</script>', page, re.S)
    data = json.loads(raw.group(1))
    fr = data["days"]["FR"]["2026-12-11"]
    assert data["default"] == "2026-12-11" and data["production"] == "prod"
    assert len(fr["t"]) == 48 and fr["_band"] == "prod"
    assert fr["forecast (median)"][0] == 1000 and fr["actual"][0] == 1000
    assert fr["base"][0] == 1300 and fr["RTE day-ahead"][0] == 1010
    assert set(data["days"]) == {"FR", "53"}  # regions with no forecast are left out
    assert "above band &lt;/script&gt;&lt;b&gt;" in page  # alert text is escaped
    assert page.count("</script>") == 3  # plotly, data and the page script; nothing injected
    assert "RTE prevision_j1" in page


def test_static_page_falls_back_to_the_issuing_model(store):
    from gridcast import site

    w = D.load_window(store, days=3, now=NOW)
    days = site.days_payload(w, "a-version-that-never-issued")
    assert days["FR"]["2026-12-11"]["_band"] == "prod"


def test_backtest_publish_load_and_page(tmp_path, monkeypatch):
    from gridcast import jobs

    bt = tmp_path / "bt" / "20260101T000000Z"
    bt.mkdir(parents=True)
    ts = pd.date_range("2025-12-31 23:00", periods=48 * 62, freq="30min", tz="UTC")
    td = ts.tz_convert("Europe/Paris").normalize().tz_localize(None)
    # A little variation: a perfectly flat actual is a DQ flatline to the alert rule.
    wiggle = np.tile([0.0, 3.0, -2.0, 4.0], len(ts) // 4)
    base = pd.DataFrame({"ts_utc": ts, "target_date": td, "y": 1000.0 + wiggle})

    def model(name, q50, band=True, region=None):
        df = base.assign(model=name, q50=q50, q05=q50 - 50 if band else np.nan,
                         q95=q50 + 50 if band else np.nan)  # fmt: skip
        return df if region is None else df.assign(region_code=region)

    pd.concat([model("rte_d1", 1010.0, band=False), model("lgbm_wls_cqr", 1020.0)]).to_parquet(
        bt / "points.parquet"
    )
    brittany = model("lgbm_wls_cqr", 990.0, region="53")
    # 2 Jan, 10:00-14:00 UTC: Brittany 300 MW above a 100 MW band -> alerts at 10:30, 12:30
    # and 14:30 (2 h cooldown), one incident since each is exactly 2 h after the last.
    storm = (brittany["ts_utc"] >= "2026-01-02 10:00") & (brittany["ts_utc"] < "2026-01-02 15:00")
    brittany.loc[storm, "y"] += 290.0
    pd.concat([model("lgbm_wls_cqr", 1020.0, region="FR"), brittany]).to_parquet(
        bt / "points_regional.parquet"
    )
    (bt / "summary.json").write_text('{"backtest_id": "20260101T000000Z", "config": {}}')
    store = LocalStore(tmp_path / "archive")
    jobs.publish_backtest(f"local:{store.root}", bt)

    assert D.latest_backtest_id(store) == "20260101T000000Z"
    points, summary = D.load_backtest(store)
    assert summary["backtest_id"] == "20260101T000000Z"
    assert D.load_backtest(store, "20260101T000000Z")[0].equals(points)
    assert not points.duplicated(["model", "region_code", "ts_utc"]).any()  # FR kept once
    fr = points[points["region_code"] == "FR"]
    assert set(fr["model"]) == {"rte_d1", "lgbm_wls_cqr"} and len(fr) == 2 * len(ts)
    m = D.monthly_scores(points, "FR").set_index(["model", "month"])
    jan = pd.Timestamp("2026-01-01")
    assert m.loc[("lgbm_wls_cqr", jan), "mae_mw"] == pytest.approx(18.75)  # |20 - wiggle|
    assert m.loc[("lgbm_wls_cqr", jan), "coverage90"] == 1
    assert np.isnan(m.loc[("rte_d1", jan), "coverage90"])  # no band, no coverage

    al = D.load_backtest_incidents(store)
    assert list(al["ts_utc"].dt.strftime("%H:%M")) == ["10:30", "12:30", "14:30"]
    inc = D.incident_list(al)
    assert len(inc) == 1 and inc.loc[0, "alerts"] == 3 and inc.loc[0, "regions"] == "Bretagne"
    assert inc.loc[0, "side"] == "above"
    assert inc.loc[0, "worst_gap_mw"] == pytest.approx(300, abs=5)

    testing = pytest.importorskip("streamlit.testing.v1")
    monkeypatch.setenv("GRIDCAST_STORE", f"local:{store.root}")
    page = Path(__file__).resolve().parents[1] / "app" / "views" / "backtest.py"
    at = testing.AppTest.from_file(str(page), default_timeout=60).run()
    assert not at.exception, at.exception
    assert at.subheader[0].value.startswith("France")
    assert any(h.value.startswith("Anomalies") for h in at.subheader)
    at.sidebar.selectbox[0].set_value("53").run()
    assert not at.exception and at.subheader[0].value.startswith("Bretagne")


def test_app_forgets_gridcast_after_a_pull(tmp_path, monkeypatch):
    pytest.importorskip("streamlit")
    import importlib.util
    import sys
    import time

    import gridcast
    from gridcast import dashboard

    spec = importlib.util.spec_from_file_location(
        "router_under_test", Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"
    )
    router = importlib.util.module_from_spec(spec)
    page = type("Page", (), {"run": lambda self: None})()
    monkeypatch.setattr("streamlit.navigation", lambda pages: page)
    # Put back the modules this test drops, so later tests see the same objects.
    saved = {n: m for n, m in sys.modules.items() if n.split(".")[0] == "gridcast"}
    for name, module in saved.items():
        monkeypatch.setitem(sys.modules, name, module)
    spec.loader.exec_module(router)  # runs the check once: nothing changed, nothing dropped
    assert sys.modules["gridcast.dashboard"] is dashboard
    monkeypatch.setattr(gridcast, "IMPORTED_AT", time.time() - 10**9)  # files newer than that
    router.drop_stale_gridcast()
    assert "gridcast.dashboard" not in sys.modules and "gridcast" not in sys.modules
    import gridcast.dashboard as fresh  # noqa: E402

    assert fresh is not dashboard


def test_live_view_does_not_shadow_band_version():
    import ast

    src = (Path(__file__).resolve().parents[1] / "app" / "views" / "live.py").read_text(
        encoding="utf-8"
    )
    tree = ast.parse(src)
    band_assigns = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "band" for t in node.targets)
    ]
    assert len(band_assigns) == 1, "band should only be assigned once (from D.band_version)"


def test_backtest_view_filters_france_by_exact_region_token():
    src = (Path(__file__).resolve().parents[1] / "app" / "views" / "backtest.py").read_text(
        encoding="utf-8"
    )
    assert ".str.contains(D.REGION_NAMES[region])" not in src

    incidents = pd.DataFrame(
        {
            "regions": [
                "Île-de-France",
                "Hauts-de-France",
                "Bretagne, Île-de-France",
                "France",
                "France, Bretagne",
                None,
            ]
        }
    )
    target_name = D.REGION_NAMES["FR"]
    mask = (
        incidents["regions"]
        .fillna("")
        .map(lambda s: target_name in [p.strip() for p in s.split(",")])
    )
    assert incidents.loc[mask, "regions"].tolist() == ["France", "France, Bretagne"]


def test_router_navigation_structure():
    import ast

    src = (Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py").read_text(
        encoding="utf-8"
    )
    tree = ast.parse(src)
    nav_calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "navigation"
    ]
    assert len(nav_calls) == 1
    groups_node = nav_calls[0].args[0]
    assert isinstance(groups_node, ast.Dict)
    groups = {}
    defaults = []
    for k_node, v_node in zip(groups_node.keys, groups_node.values, strict=True):
        group_name = ast.literal_eval(k_node)
        assert isinstance(v_node, ast.List)
        pages = []
        for page_call in v_node.elts:
            assert isinstance(page_call, ast.Call)
            path = ast.literal_eval(page_call.args[0])
            pages.append(path)
            for kw in page_call.keywords:
                if kw.arg == "default" and ast.literal_eval(kw.value) is True:
                    defaults.append(path)
        groups[group_name] = pages
    assert groups == {
        "Overview": ["views/abstract.py"],
        "Dashboard": ["views/live.py", "views/backtest.py"],
        "Technical Deep Dive": ["views/methodology.py", "views/state_of_art.py"],
    }
    assert defaults == ["views/abstract.py"]
