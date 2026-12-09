{#-
  Every day with an impossible consumption value (<= 0, nulled in staging) must have a
  reviewed entry in the known_data_gaps seed. New glitches fail the build instead of
  being cleaned without anyone noticing.
-#}
select distinct v.region_code, ({{ to_paris('v.ts_utc') }})::date as paris_date, v.source_vintage
from {{ ref('int_grid_vintages') }} as v
left join {{ ref('known_data_gaps') }} as g
    on g.paris_date = ({{ to_paris('v.ts_utc') }})::date and g.region_code in (v.region_code, '*')
where v.consumption_sentinel and g.paris_date is null
