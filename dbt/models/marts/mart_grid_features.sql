{{
    config(
        post_hook=[
            "create unique index if not exists {{ this.name }}_key_idx on {{ this }} (region_code, ts_utc)",
            "analyze {{ this }}",
        ]
    )
}}
{#-
  Day-ahead feature mart, one row per (region_code, 30-min ts_utc), historical track.

  Availability rule (ADR-0004): the forecast for Paris date D is issued at D-1 12:00
  Paris (issue_at_utc), so every feature must exist by then. Lags are >= 48 h, so the latest
  target slot (D 23:30) still looks back to D-2 23:30, 12.5 h before issue. No 24 h lag.

  Lags are point-in-time self-joins on ts_utc - interval, NOT LAG(n) over rows: the
  missing autumn DST hour in cons-def would silently shift a row-offset lag by 2 slots.
  The rolling mean is a RANGE window on time, for the same reason.

  Values come from int_grid_latest (consolidated where available), so this is the
  "consolidated inputs (optimistic)" track. The honest track rebuilds the same features
  from as_of(issue_at_utc) at issue time (weekend 3).
-#}
with latest as (
    select * from {{ ref('int_grid_latest') }}
),

rolling as (
    select
        region_code,
        ts_utc,
        -- bigint, not float: avg(float8) has no inverse transition function, so Postgres
        -- would recompute every ~336-row frame from scratch (O(n x w), ~3 min here).
        -- eCO2mix MW values are integers, so nothing is lost.
        avg(round(consumption_mw)::bigint) over (
            partition by region_code
            order by ts_utc
            range between interval '9 days' preceding and interval '2 days' preceding
        )::double precision                                         as mean_d9_to_d2_mw
    from latest
)

select
    cur.region_code,
    cur.ts_utc,
    cur.ts_paris,
    cur.paris_date,
    (extract(hour from cur.ts_paris) * 2 + floor(extract(minute from cur.ts_paris) / 30))::int
                                                                    as slot_of_day,
    cal.year,
    cal.month,
    cal.iso_dow,
    cal.day_type,
    cal.holiday_name,
    cal.dst_transition,
    {{ issue_at_utc('cur.paris_date') }}                            as issue_at_utc,
    'historical'::text                                              as track,
    cur.consumption_mw,
    cur.source_vintage                                              as consumption_vintage,
    l48.consumption_mw                                              as lag_48h_mw,
    l168.consumption_mw                                             as lag_168h_mw,
    l336.consumption_mw                                             as lag_336h_mw,
    rolling.mean_d9_to_d2_mw,
    -- Weather (ADR-0008). temp_obs_c is realised weather: training and "oracle weather"
    -- replays only. temp_fc_c is the forecast an issue at issue_at_utc could have used
    -- (NULL before Open-Meteo's archive starts, mid-January 2024).
    wx.temp_obs_c,
    wx.temp_fc_c,
    wx.fc_lead_days,
    wx.wind_fc_ms,
    wx.cloud_fc_pct,
    -- RTE's own day-ahead forecast: a baseline to beat, never a model input.
    cur.rte_forecast_d1_mw
from latest as cur
inner join {{ ref('stg_reference__calendar') }} as cal
    on cal.paris_date = cur.paris_date
left join latest as l48
    on l48.region_code = cur.region_code and l48.ts_utc = cur.ts_utc - interval '48 hours'
left join latest as l168
    on l168.region_code = cur.region_code and l168.ts_utc = cur.ts_utc - interval '168 hours'
left join latest as l336
    on l336.region_code = cur.region_code and l336.ts_utc = cur.ts_utc - interval '336 hours'
left join rolling
    on rolling.region_code = cur.region_code and rolling.ts_utc = cur.ts_utc
left join {{ ref('int_weather_features') }} as wx
    on wx.region_code = cur.region_code and wx.ts_utc = cur.ts_utc
