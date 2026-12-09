{{ config(severity='warn') }}
{#-
  Same check on provisional tr data, warn only: real-time regional telemetry runs
  0.7-2.8% off the national figure in some slots (observed Sep-Dec 2026). That is why
  Level 2 reconciles to the sum of regions, not to the published national value
  (ADR-0002/plan: national = sum of regions).
-#}
with r as (
    select ts_utc, sum(consumption_mw) as regions_mw, count(*) as n
    from {{ ref('int_grid_latest') }}
    where region_code <> 'FR' and consumption_mw is not null and source_vintage = 'tr'
    group by 1
)

select n.ts_utc, n.consumption_mw as national_mw, r.regions_mw,
       abs(r.regions_mw - n.consumption_mw) / n.consumption_mw as rel_gap
from r
inner join {{ ref('int_grid_latest') }} as n
    on n.region_code = 'FR' and n.ts_utc = r.ts_utc and n.consumption_mw is not null
where r.n = 12
  and abs(r.regions_mw - n.consumption_mw) / n.consumption_mw > 0.005
