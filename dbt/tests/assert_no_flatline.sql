{#-
  Stale-telemetry guard: 4 consecutive half-hours (2 h) with an identical consumption
  value is treated as a frozen feed. Zero occurrences in 13 years of history (verified
  2026-12-09), so any hit is a real upstream fault, and /predict must not serve on it.
-#}
with s as (
    select
        region_code,
        ts_utc,
        consumption_mw as y,
        lag(consumption_mw, 1) over w as y1,
        lag(consumption_mw, 2) over w as y2,
        lag(consumption_mw, 3) over w as y3,
        lag(ts_utc, 3) over w as t3
    from {{ ref('int_grid_latest') }}
    where consumption_mw is not null
    window w as (partition by region_code order by ts_utc)
)

select region_code, ts_utc, y
from s
where y = y1 and y = y2 and y = y3 and ts_utc - t3 = interval '90 minutes'
