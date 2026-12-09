"""Normalise raw eCO2mix exports into a stable long-lived shape.

Output columns: ``region_code``, ``ts_utc``, ``nature``, then every measure as float64
(sorted by name). Canonical key: ``(region_code, ts_utc)``, with ``region_code='FR'`` for
national rows and the INSEE region code otherwise.

Why so defensive: the ODRE schemas drift between tr and cons-def and over time (numeric
fields typed as text, stray ``column_NN`` fields), so measures are coerced, not trusted.
"""

from __future__ import annotations

import pandas as pd

KEY = ["region_code", "ts_utc"]
NATIONAL_CODE = "FR"

# Descriptive columns that are not measures. date/heure are local-time strings, redundant
# with the UTC timestamp, and are the classic DST trap, so they are dropped on purpose.
_DROP = {"perimetre", "date", "heure", "libelle_region", "date_heure", "code_insee_region"}


def normalize(raw: pd.DataFrame, scope: str) -> pd.DataFrame:
    if "date_heure" not in raw.columns:
        raise ValueError("export has no date_heure column")
    ts = raw["date_heure"]
    if not isinstance(ts.dtype, pd.DatetimeTZDtype):
        ts = pd.to_datetime(ts, errors="coerce", utc=False)
        if not isinstance(ts.dtype, pd.DatetimeTZDtype):
            # A naive timestamp here would be Paris civil time and would collide on DST days.
            raise ValueError("date_heure is not timezone-aware; refusing to guess")
    ts_utc = ts.dt.tz_convert("UTC").astype("datetime64[us, UTC]")

    if scope == "national":
        region = pd.Series(NATIONAL_CODE, index=raw.index, dtype="string")
    elif scope == "regional":
        region = raw["code_insee_region"].astype("string").str.strip().str.zfill(2)
    else:
        raise ValueError(f"unknown scope {scope!r}")

    measures = sorted(
        c for c in raw.columns if c not in _DROP and c != "nature" and not c.startswith("column_")
    )
    out = pd.DataFrame({"region_code": region, "ts_utc": ts_utc})
    out["nature"] = raw["nature"].astype("string") if "nature" in raw.columns else pd.NA
    for c in measures:
        out[c] = pd.to_numeric(raw[c], errors="coerce").astype("float64")

    # Spring-DST phantom rows: on every spring DST day (2012-2026, national and regional)
    # cons-def has two rows per UTC instant from 01:00 to 01:45, one labelled with the real
    # local time (03:xx) and one with the non-existent local hour (02:xx), and their values
    # differ. Keep the row whose local `heure` label matches date_heure in Paris time. Each
    # label family is internally coherent (regions sum to national), so any other choice,
    # e.g. file order, mixes families and breaks the hierarchy.
    if "heure" in raw.columns:
        local_hhmm = ts.dt.tz_convert("Europe/Paris").dt.strftime("%H:%M")
        out["_label_ok"] = (raw["heure"].astype("string").str.slice(0, 5) == local_hhmm).fillna(
            False
        )
    else:
        out["_label_ok"] = True

    out = out.dropna(subset=["ts_utc", "region_code"])
    out = out.sort_values([*KEY, "_label_ok"], kind="stable").drop_duplicates(KEY, keep="last")
    return out.drop(columns="_label_ok").reset_index(drop=True)


def measure_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in (*KEY, "nature", "ingested_at_utc", "row_hash")]
