{#-
  Hierarchy coherence for consolidated/definitive data (needed for MinT in Level 2):
  where all 12 regions are present, their sum must match the national value within 0.5%.
  This holds to rounding everywhere in 2013-2026. Spring-DST phantom rows broke it only
  when the loader mixed label families; normalize() now picks the consistent label
  (see test_spring_dst_phantom_rows_prefer_consistent_local_label). tr coherence is
  looser and has its own warn-level test.
-#}
with r as (
    select ts_utc, sum(consumption_mw) as regions_mw, count(*) as n
    from {{ ref('int_grid_latest') }}
    where region_code <> 'FR' and consumption_mw is not null and source_vintage <> 'tr'
    group by 1
)

select n.ts_utc, n.consumption_mw as national_mw, r.regions_mw,
       abs(r.regions_mw - n.consumption_mw) / n.consumption_mw as rel_gap
from r
inner join {{ ref('int_grid_latest') }} as n
    on n.region_code = 'FR' and n.ts_utc = r.ts_utc
    and n.consumption_mw is not null and n.source_vintage <> 'tr'
where r.n = 12
  and abs(r.regions_mw - n.consumption_mw) / n.consumption_mw > 0.005
