{{ config(severity='warn') }}
{#-
  Same check on provisional tr data, warn only: real-time regional telemetry runs off the
  national figure, so it is expected to warn. That is why Level 2 reconciles to the sum of
  regions, not to the published national value (ADR-0002/plan: national = sum of regions).
  What it flags (Sep-Dec 2026, 475 of 4,930 slots over 0.5%, 72 over 1%), all of it in
  ODRE's own eco2mix-regional-tr / -national-tr, not introduced by the pipeline:
  - single slots or hours 1-6% apart (5-6, 13 and 19-20 Sep, 19 Nov);
  - since November, 48 h blocks starting at 07:30 Paris (9-11 Nov, 26-28 Nov, 3-5 Dec,
    7-9 Dec) where the regions sum 0.5-0.9% (~330 MW) below the national value.
  The live France score compares the sum-of-regions forecast with the national tr value,
  so it carries that gap on those days.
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
