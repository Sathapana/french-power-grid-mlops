{#-
  On the real vintage table: at t0 = the median collector ingestion time, as_of must
  (a) return nothing known after t0 and (b) return, per key, the latest version known by t0.
-#}
{% set t0 %}
(select percentile_disc(0.5) within group (order by known_from_utc)
 from {{ ref('int_grid_vintages') }} where source_vintage = 'tr')
{% endset %}

with snap as (
    {{ as_of(ref('int_grid_vintages'), t0) }}
),

truth as (
    select region_code, ts_utc, max(known_from_utc) as latest_known
    from {{ ref('int_grid_vintages') }}
    where known_from_utc <= {{ t0 }}
    group by 1, 2
)

select 'leak' as failure, s.region_code, s.ts_utc, s.known_from_utc
from snap as s where s.known_from_utc > {{ t0 }}
union all
select 'stale', t.region_code, t.ts_utc, s.known_from_utc
from truth as t
left join snap as s on s.region_code = t.region_code and s.ts_utc = t.ts_utc
where s.known_from_utc is distinct from t.latest_known
