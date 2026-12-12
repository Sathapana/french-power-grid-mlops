"""Cut a small real-data fixture for CI's `dbt build` from the local backfill + archive.

Window 2025-12-01 .. now, contiguous across the cons-def -> tr handover (2026-08-31), so
every warehouse test runs on real data, quirks included:
  - spring DST 2026-03-29 (cons-def) and autumn DST 2026-10-25 (tr)
  - the 2026-01-01 empty slot and the Ile-de-France 0 MW sentinel (known_data_gaps)
  - multi-version tr revisions from several collector runs (as_of leakage test)
Regions: FR + 11 (Ile-de-France, has the sentinel) + 24, to stay under 1 MB per file.

Weather (ADR-0008): all 12 stations (France needs at least 10), 2026-10-01 .. 2026-12-09, so
autumn DST and one complete month for the coverage test.

    uv run python scripts/make_ci_fixture.py [--archive data/archive] [--raw data/raw]
    uv run python scripts/make_ci_fixture.py --only weather
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

START = pd.Timestamp("2025-12-01", tz="Europe/Paris").tz_convert("UTC")
REGIONS = {"11", "24"}
OUT = Path("tests/fixtures/ci")
KEEP_RAW = [
    "perimetre", "nature", "date", "heure", "date_heure", "code_insee_region", "libelle_region",
    "consommation", "prevision_j1", "prevision_j", "fioul", "charbon", "gaz", "thermique",
    "nucleaire", "eolien", "solaire", "hydraulique", "pompage", "bioenergies", "ech_physiques",
    "taux_co2",
]  # fmt: skip


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path, default=Path("data/raw"))
    ap.add_argument("--archive", type=Path, default=Path("data/archive"))
    ap.add_argument("--only", choices=["grid", "weather"])
    a = ap.parse_args()
    if a.only != "grid":
        weather(a.raw / "weather")
    if a.only == "weather":
        return

    for key in ("national_cons_def", "regional_cons_def"):
        df = pd.read_parquet(a.raw / f"{key}.parquet")
        df = df[df["date_heure"] >= START]
        if "code_insee_region" in df:
            df = df[df["code_insee_region"].astype(str).isin(REGIONS)]
        df = df[[c for c in KEEP_RAW if c in df.columns]]
        dest = OUT / f"{key}.parquet"
        dest.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(dest, index=False, compression="zstd")
        print(f"{dest}: {len(df):,} rows, {dest.stat().st_size / 1e3:.0f} kB")

    for key in ("national_tr", "regional_tr"):
        files = sorted((a.archive / "revisions" / key).rglob("*.parquet"))
        df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
        df = df[df["region_code"].isin({"FR", *REGIONS})]
        keep = ["region_code", "ts_utc", "nature", "ingested_at_utc"]
        keep += [c for c in KEEP_RAW if c in df.columns and c not in keep]
        dest = OUT / "archive" / "revisions" / key / "date=fixture" / "revisions.parquet"
        dest.parent.mkdir(parents=True, exist_ok=True)
        df[keep].to_parquet(dest, index=False, compression="zstd")
        runs = df["ingested_at_utc"].nunique()
        kb = dest.stat().st_size / 1e3
        print(f"{dest}: {len(df):,} rows from {runs} collector runs, {kb:.0f} kB")


def weather(raw: Path) -> None:
    lo, hi = pd.Timestamp("2026-10-01", tz="UTC"), pd.Timestamp("2026-12-10", tz="UTC")
    for name in ("meteofrance_obs", "openmeteo_previous_runs"):
        df = pd.read_parquet(raw / f"{name}.parquet")
        df = df[(df["ts_utc"] >= lo) & (df["ts_utc"] < hi)]
        dest = OUT / "weather" / f"{name}.parquet"
        dest.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(dest, index=False, compression="zstd")
        print(f"{dest}: {len(df):,} rows, {dest.stat().st_size / 1e3:.0f} kB")

    # Seed one openmeteo_live snapshot for raw.openmeteo_forecast_snapshots in CI.
    st = pd.read_csv("dbt/seeds/weather_stations.csv", dtype={"station_id": str})
    ts = pd.date_range("2026-10-25 00:00", periods=48, freq="h", tz="UTC")
    snap = pd.DataFrame(
        [
            (
                sid,
                t,
                12.0 + (k % 5),
                3.5 + (k % 3),
                40.0,
                pd.Timestamp("2026-10-25 09:00", tz="UTC"),
            )
            for k, sid in enumerate(st["station_id"])
            for t in ts
        ],
        columns=["station_id", "ts_utc", "temp_c", "wind_ms", "cloud_cover_pct", "fetched_at_utc"],
    )
    snap_dest = (
        OUT
        / "archive"
        / "weather"
        / "openmeteo_live"
        / "date=2026-10-25"
        / "20261025T090000Z.parquet"
    )
    snap_dest.parent.mkdir(parents=True, exist_ok=True)
    snap.to_parquet(snap_dest, index=False, compression="zstd")
    print(f"{snap_dest}: {len(snap):,} rows, {snap_dest.stat().st_size / 1e3:.0f} kB")


if __name__ == "__main__":
    main()
