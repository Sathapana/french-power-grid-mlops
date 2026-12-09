#!/usr/bin/env python3
"""ODRE quota and sizing assertions for gridcast (revised 2026-12-09 against the live API).

Verified facts (response headers of /exports/parquet and /records, 2026-12-09):
- Quota is 50,000 calls per *dataset* per month (X-RateLimit-dataset-Limit), plus a
  10,000,000/day global limit. One /exports call costs exactly 1, whatever its size.
- /records returns at most 100 rows per call (and offset caps at 10,000), so every pull
  uses /exports/parquet with an ODSQL `where` filter instead.
- cons-def consumption is effectively 30-min (national: 15-min rows, every other one empty).
"""

DATASET_QUOTA = 50_000  # per dataset, per month
DAYS = 31  # worst-case month
SAFETY_CEILING_PCT = 20.0

# --- Steady-state consumers, counted per dataset --------------------------------------
# 1) GitHub Actions collector: hourly, 1 export call per tr dataset (7-day lookback window).
gha_hourly = 24 * DAYS
# 2) Local Prefect demo stack (optional, only while running): national tr every 15 min,
#    regional tr hourly (that dataset only refreshes hourly). Worst case: running all month.
local_national = 96 * DAYS
local_regional = 24 * DAYS
# 3) Live contract tests and manual runs: generous allowance.
adhoc = 200

per_dataset = {
    "eco2mix-national-tr": gha_hourly + local_national + adhoc,
    "eco2mix-regional-tr": gha_hourly + local_regional + adhoc,
    # backfill is 1 full export per run; monthly reconciliation (L3) re-pulls once a month
    "eco2mix-national-cons-def": 1 + 1 + adhoc,
    "eco2mix-regional-cons-def": 1 + 1 + adhoc,
}

assert gha_hourly == 744
for ds, calls in per_dataset.items():
    pct = 100 * calls / DATASET_QUOTA
    assert pct < SAFETY_CEILING_PCT, f"{ds}: {calls} calls/mo = {pct:.1f}% of quota"

# --- The traps this design avoids ---------------------------------------------------
# a) A 1-second polling loop exhausts one dataset's monthly quota in under 14 hours.
hours_to_exhaust_at_1s = DATASET_QUOTA / 3600
assert hours_to_exhaust_at_1s < 14
# b) Paging history through /records: 100 rows/call, and offset stops at 10,000 rows anyway.
national_rows_15min = round(14.67 * 365.25 * 96)  # 2012-01-01 .. 2026-08-31, 15-min rows
regional_rows = 239_568 * 12  # observed 30-min rows per region, 2013 .. 2026-08-31
OFFSET_CAP = 10_000
# /records silently stops at offset 10,000: paging would truncate both histories...
assert national_rows_15min > OFFSET_CAP and regional_rows > OFFSET_CAP
# ...and even uncapped, paging regional alone would burn over half that dataset's monthly
# quota, against 1 call for a bulk export.
records_calls_if_paged = regional_rows // 100
assert records_calls_if_paged > 0.5 * DATASET_QUOTA

# --- Collector payload sizing (7-day lookback window per hourly call) ---------------
national_window_rows = 7 * 96 + 2 * 96  # past week + forecast slots out to end of D+1
regional_window_rows = 7 * 96 * 12
assert national_window_rows < 1_000 and regional_window_rows < 10_000

worst = max(per_dataset, key=per_dataset.get)
print(
    "QUOTA_OK: "
    + ", ".join(f"{k}={v}/mo ({100 * v / DATASET_QUOTA:.1f}%)" for k, v in per_dataset.items())
    + f" | worst={worst} | 1s-loop exhausts a dataset in {hours_to_exhaust_at_1s:.2f}h"
    + f" | paging regional history via /records would need {records_calls_if_paged:,} calls"
)
