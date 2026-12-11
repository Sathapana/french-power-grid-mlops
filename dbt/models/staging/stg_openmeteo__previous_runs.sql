{#-
  Open-Meteo forecasts as issued `lead_days` (1 or 2) days before each valid hour (UTC).
-#}
select
    station_id,
    ts_utc,
    lead_days,
    case when temp_c between -40 and 50 then temp_c end             as temp_c,
    case when wind_ms between 0 and 75 then wind_ms end             as wind_ms,
    case when cloud_cover_pct between 0 and 100 then cloud_cover_pct end
                                                                    as cloud_cover_pct
from {{ source('weather', 'openmeteo_previous_runs') }}
