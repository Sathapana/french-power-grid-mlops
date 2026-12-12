{#-
  Open-Meteo live forecast snapshots (UTC). Physically impossible values are nulled, not dropped.
-#}
select
    station_id,
    ts_utc,
    fetched_at_utc,
    case when temp_c between -40 and 50 then temp_c end             as temp_c,
    case when wind_ms between 0 and 75 then wind_ms end             as wind_ms,
    case when cloud_cover_pct between 0 and 100 then cloud_cover_pct end
                                                                    as cloud_cover_pct
from {{ source('weather', 'openmeteo_forecast_snapshots') }}
