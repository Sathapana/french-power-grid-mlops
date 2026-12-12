import gzip
import io
from datetime import UTC, date, datetime

import httpx
import pandas as pd
import pytest

from gridcast.ingest import weather
from gridcast.store import LocalStore, read_parquet

HEADER = "NUM_POSTE;NOM_USUEL;LAT;LON;ALTI;AAAAMMJJHH;RR1;QRR1;FF;QFF;T;QT;U;QU"


def _mf_gz(rows: list[str]) -> io.BytesIO:
    buf = io.BytesIO()
    with gzip.open(buf, "wt", encoding="latin-1") as fh:
        fh.write("\n".join([HEADER, *rows]) + "\n")
    buf.seek(0)
    return buf


def test_parse_mf_keeps_wanted_station_and_reads_time_as_utc():
    f = _mf_gz(
        [
            "75114001;PARIS-MONTSOURIS;48.8;2.3;75;2025010100;0.0;1;2.1;1;5.6;1;91;1",
            "75114001;PARIS-MONTSOURIS;48.8;2.3;75;2025010101;0.0;1;;;;;;",
            "75106001;LUXEMBOURG;48.8;2.3;50;2025010100;0.0;1;1.0;1;5.5;1;90;1",
        ]
    )
    df = weather.parse_mf(f, ["75114001"])
    assert list(df.columns) == weather.OBS_COLUMNS
    assert len(df) == 2
    assert df["ts_utc"].iloc[0] == pd.Timestamp("2025-01-01 00:00", tz="UTC")
    assert df["temp_c"].iloc[0] == 5.6
    assert df["wind_ms"].iloc[0] == 2.1
    assert pd.isna(df["temp_c"].iloc[1])


def test_mf_files_picks_overlapping_periods_and_flags_missing_departments():
    res = [
        {"title": "HOR_departement_75_periode_2010-2019", "url": "u1"},
        {"title": "HOR_departement_75_periode_2020-2024", "url": "u2"},
        {"title": "HOR_departement_75_periode_2025-2026", "url": "u3"},
        {"title": "HOR_departement_69_periode_2025-2026", "url": "u4"},
        {"title": "descriptif", "url": "x"},
    ]
    assert weather.mf_files(res, ["75"], date(2020, 1, 1), date(2026, 12, 1)) == [
        ("75", "u2"),
        ("75", "u3"),
    ]
    with pytest.raises(ValueError, match="13"):
        weather.mf_files(res, ["75", "13"], date(2025, 1, 1), date(2025, 2, 1))


def _hourly(prefix_vars: list[str], n: int = 3, base: float = 1.0) -> dict:
    h = {"time": [f"2024-02-01T0{i}:00" for i in range(n)]}
    for k, v in enumerate(prefix_vars):
        h[v] = [base + k + i for i in range(n)]
    return h


def test_parse_previous_runs_long_format_one_row_per_lead():
    names = [f"{v}_previous_day{lead}" for v in weather.OM_VARIABLES for lead in weather.LEADS]
    payload = [{"hourly": _hourly(names)}, {"hourly": _hourly(names, base=10)}]
    df = weather.parse_previous_runs(payload, ["a", "b"])
    assert len(df) == 2 * 2 * 3
    row = df[(df.station_id == "b") & (df.lead_days == 2)].iloc[0]
    assert row["ts_utc"] == pd.Timestamp("2024-02-01 00:00", tz="UTC")
    assert row["temp_c"] == 10 + names.index("temperature_2m_previous_day2")


def test_parse_previous_runs_drops_hours_before_the_archive_starts():
    names = [f"{v}_previous_day{lead}" for v in weather.OM_VARIABLES for lead in weather.LEADS]
    h = _hourly(names)
    for n in names:
        h[n][0] = None
    df = weather.parse_previous_runs({"hourly": h}, ["a"])
    assert df["ts_utc"].min() == pd.Timestamp("2024-02-01 01:00", tz="UTC")


def test_open_meteo_error_payload_raises():
    with pytest.raises(ValueError, match="bad"):
        weather.parse_forecast({"error": True, "reason": "bad"}, ["a"], datetime.now(UTC))


def test_snapshot_writes_stamped_file(tmp_path):
    st = weather.stations().head(2)

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.params["latitude"].count(",") == 1
        return httpx.Response(200, json=[{"hourly": _hourly(list(weather.OM_VARIABLES))}] * 2)

    http = httpx.Client(transport=httpx.MockTransport(handler))
    now = datetime(2026, 12, 11, 10, 17, 5, tzinfo=UTC)
    df = weather.fetch_forecast(now, http, st)
    store = LocalStore(tmp_path)
    path = "weather/openmeteo_live/date=2026-12-11/20261211T101705Z.parquet"
    store.commit({path: df.to_parquet(index=False)}, "t")
    back = read_parquet(store, path)
    assert set(back["station_id"]) == set(st["station_id"])
    assert (back["fetched_at_utc"] == pd.Timestamp(now)).all()


def test_station_seed_covers_the_12_regions_once():
    st = weather.stations()
    assert len(st) == 12
    assert st["region_code"].is_unique
    assert st["station_id"].str.fullmatch(r"\d{8}").all()
    assert st["station_id"].str[:2].tolist() == st["department"].str.zfill(2).tolist()


def test_get_json_and_fetch_observations_retry_on_transient_errors(monkeypatch):
    monkeypatch.setattr("gridcast.ingest.weather.time.sleep", lambda _: None)
    st = weather.stations().head(1)
    dept = st["department"].iloc[0]
    sid = st["station_id"].iloc[0]
    gz_bytes = _mf_gz([f"{sid};STATION;48.8;2.3;75;2025010100;0.0;1;2.0;1;5.0;1;80;1"]).getvalue()

    calls = {"meta": 0, "file": 0}

    def handler(req: httpx.Request) -> httpx.Response:
        if "data.gouv.fr" in str(req.url):
            calls["meta"] += 1
            if calls["meta"] == 1:
                return httpx.Response(503)
            return httpx.Response(
                200,
                json={
                    "resources": [
                        {
                            "title": f"HOR_departement_{dept}_periode_2025-2026",
                            "url": "https://mf.test/file.csv.gz",
                        }
                    ]
                },
            )
        calls["file"] += 1
        if calls["file"] == 1:
            raise httpx.ConnectError("transient", request=req)
        return httpx.Response(200, content=gz_bytes)

    http = httpx.Client(transport=httpx.MockTransport(handler))
    df = weather.fetch_observations(date(2025, 1, 1), date(2025, 1, 1), http=http, st=st)
    assert calls["meta"] == 2 and calls["file"] == 2
    assert len(df) == 1 and df["temp_c"].iloc[0] == 5.0


def test_weather_empty_frames_preserve_schema():
    empty_prev = weather.fetch_previous_runs(date(2023, 1, 1), date(2023, 12, 31))
    assert empty_prev.empty and "ts_utc" in empty_prev.columns

    st = weather.stations().head(1)
    dept = st["department"].iloc[0]
    gz_empty = _mf_gz(["99999999;OTHER;48.8;2.3;75;2025010100;0.0;1;2.0;1;5.0;1;80;1"]).getvalue()

    def handler(req: httpx.Request) -> httpx.Response:
        if "data.gouv.fr" in str(req.url):
            return httpx.Response(
                200,
                json={
                    "resources": [
                        {
                            "title": f"HOR_departement_{dept}_periode_2025-2026",
                            "url": "https://mf.test/empty.csv.gz",
                        }
                    ]
                },
            )
        return httpx.Response(200, content=gz_empty)

    http = httpx.Client(transport=httpx.MockTransport(handler))
    empty_obs = weather.fetch_observations(date(2025, 1, 1), date(2025, 1, 1), http=http, st=st)
    assert empty_obs.empty and list(empty_obs.columns) == weather.OBS_COLUMNS
