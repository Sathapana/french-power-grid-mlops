{#-
  Météo-France hourly observations (UTC). Physically impossible values are nulled, not dropped.
-#}
select
    station_id,
    ts_utc,
    case when temp_c between -40 and 50 then temp_c end             as temp_c,
    case when rel_humidity_pct between 0 and 100 then rel_humidity_pct end
                                                                    as rel_humidity_pct,
    case when wind_ms between 0 and 75 then wind_ms end             as wind_ms
from {{ source('weather', 'meteofrance_hourly_obs') }}
