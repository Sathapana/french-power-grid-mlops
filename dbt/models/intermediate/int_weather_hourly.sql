{#-
  Hourly weather per region and for France (region_code 'FR'), observations next to the 1- and
  2-day-lead forecasts. One station per region, so a region's value is its station's value.

  France is the population-weighted mean of the 12 stations. Weights are renormalised over the
  stations that reported, but only when at least 10 of 12 did: with fewer, a missing southern
  station would make France look colder than it is, so the value is NULL instead.
-#}
{%- set cols = ['temp_obs_c', 'humidity_obs_pct', 'wind_obs_ms', 'temp_fc_d1_c', 'temp_fc_d2_c', 'wind_fc_d1_ms', 'wind_fc_d2_ms', 'cloud_fc_d1_pct', 'cloud_fc_d2_pct'] %}
with stations as (
    select region_code, station_id, population_k from {{ ref('weather_stations') }}
),

forecasts as (
    select
        station_id,
        ts_utc,
        max(temp_c) filter (where lead_days = 1)                    as temp_fc_d1_c,
        max(temp_c) filter (where lead_days = 2)                    as temp_fc_d2_c,
        max(wind_ms) filter (where lead_days = 1)                   as wind_fc_d1_ms,
        max(wind_ms) filter (where lead_days = 2)                   as wind_fc_d2_ms,
        max(cloud_cover_pct) filter (where lead_days = 1)           as cloud_fc_d1_pct,
        max(cloud_cover_pct) filter (where lead_days = 2)           as cloud_fc_d2_pct
    from {{ ref('stg_openmeteo__previous_runs') }}
    group by station_id, ts_utc
),

keys as (
    select station_id, ts_utc from {{ ref('stg_meteofrance__hourly_obs') }}
    union
    select station_id, ts_utc from forecasts
),

per_station as (
    select
        s.region_code,
        s.population_k,
        k.ts_utc,
        o.temp_c                                                    as temp_obs_c,
        o.rel_humidity_pct                                          as humidity_obs_pct,
        o.wind_ms                                                   as wind_obs_ms,
        f.temp_fc_d1_c,
        f.temp_fc_d2_c,
        f.wind_fc_d1_ms,
        f.wind_fc_d2_ms,
        f.cloud_fc_d1_pct,
        f.cloud_fc_d2_pct
    from keys as k
    inner join stations as s on s.station_id = k.station_id
    left join {{ ref('stg_meteofrance__hourly_obs') }} as o
        on o.station_id = k.station_id and o.ts_utc = k.ts_utc
    left join forecasts as f
        on f.station_id = k.station_id and f.ts_utc = k.ts_utc
)

select
    region_code,
    ts_utc,
    {%- for c in cols %}
    {{ c }}{{ "," if not loop.last }}
    {%- endfor %}
from per_station

union all

select
    'FR'                                                            as region_code,
    ts_utc,
    {%- for c in cols %}
    case when count({{ c }}) >= 10
         then sum(population_k * {{ c }}) / sum(population_k) filter (where {{ c }} is not null)
    end                                                             as {{ c }}{{ "," if not loop.last }}
    {%- endfor %}
from per_station
group by ts_utc
