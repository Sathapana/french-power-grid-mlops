{#-
  No whole Paris day may be missing between a region's first and last day of data.
  The per-day slot test cannot see a day with zero rows; this one can. (This caught the
  Sep-Nov 2026 hole between cons-def and the first 7-day collector window.)
-#}
with days as (
    select distinct region_code, paris_date
    from {{ ref('int_grid_latest') }}
    where consumption_mw is not null
),

gaps as (
    select
        region_code,
        paris_date,
        lead(paris_date) over (partition by region_code order by paris_date) as next_day
    from days
)

select region_code, paris_date as last_day_before_gap, next_day, next_day - paris_date - 1 as missing_days
from gaps
where next_day - paris_date > 1
