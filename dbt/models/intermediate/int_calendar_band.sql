{#-
  Baseline 3 (calendar_quantile_band): empirical q05 / q50 / q95 of consumption per
  (region, month, day_type, slot_of_day), computed only from the
  var('calendar_band_years') complete calendar years *before* the target year. So a band
  for any date in year Y uses no data from Y: leakage-free by construction, and stable
  enough to precompute. n_obs is kept so thin cells (e.g. August public holidays) can be
  flagged.
-#}
{% set n_years = var('calendar_band_years') %}

with obs as (
    select
        g.region_code,
        cal.year,
        cal.month,
        cal.day_type,
        (extract(hour from g.ts_paris) * 2 + floor(extract(minute from g.ts_paris) / 30))::int
                                                                    as slot_of_day,
        g.consumption_mw
    from {{ ref('int_grid_latest') }} as g
    inner join {{ ref('stg_reference__calendar') }} as cal
        on cal.paris_date = g.paris_date
    where g.consumption_mw is not null
),

targets as (
    select r.region_code, y.target_year
    from (select distinct region_code from obs) as r
    cross join generate_series(2013, 2031) as y(target_year)
)

select
    t.region_code,
    t.target_year,
    o.month,
    o.day_type,
    o.slot_of_day,
    percentile_cont(0.05) within group (order by o.consumption_mw) as q05_mw,
    percentile_cont(0.50) within group (order by o.consumption_mw) as q50_mw,
    percentile_cont(0.95) within group (order by o.consumption_mw) as q95_mw,
    count(*)                                                       as n_obs
from targets as t
inner join obs as o
    on o.region_code = t.region_code
    and o.year between t.target_year - {{ n_years }} and t.target_year - 1
group by 1, 2, 3, 4, 5
