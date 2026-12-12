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

  Lags use a deterministic 3-step Paris wall-clock lookup (NOT LAG(n) over rows):
  1. Exact Paris wall-clock: by_paris at ts_paris - N days (deduped keeping latest ts_utc,
     so autumn DST maps to the CET pass).
  2. Isolated 1-slot gap fallback: mean of +-30 min Paris-local neighbors in by_paris
     (D-2 23:30 + 30 min = D-1 00:00, still 12 h before D-1 12:00 issue).
  3. Consecutive-slot DST fallback (Spring DST 02:00/02:30): latest at ts_utc - H hours.
  The rolling mean is a RANGE window on time, for the same reason.

  Values come from int_grid_latest (consolidated where available), so this is the
  "consolidated inputs (optimistic)" track. The honest track rebuilds the same features
  from as_of(issue_at_utc) at issue time (weekend 3).
-#}
with latest as (
    select * from {{ ref('int_grid_latest') }}
),

by_paris as (
    select distinct on (region_code, ts_paris)
        region_code,
        ts_paris,
        consumption_mw
    from latest
    order by region_code, ts_paris, ts_utc desc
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
),

d1_morning as (
    select
        region_code,
        paris_date,
        avg(consumption_mw)                                         as load_d1_morning_mw
    from latest
    where (extract(hour from ts_paris) * 2 + floor(extract(minute from ts_paris) / 30))::int < 24
    group by region_code, paris_date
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
    coalesce(
        p48.consumption_mw,
        (p48_lo.consumption_mw + p48_hi.consumption_mw) / 2.0,
        u48.consumption_mw
    )                                                               as lag_48h_mw,
    coalesce(
        p168.consumption_mw,
        (p168_lo.consumption_mw + p168_hi.consumption_mw) / 2.0,
        u168.consumption_mw
    )                                                               as lag_168h_mw,
    coalesce(
        p336.consumption_mw,
        (p336_lo.consumption_mw + p336_hi.consumption_mw) / 2.0,
        u336.consumption_mw
    )                                                               as lag_336h_mw,
    rolling.mean_d9_to_d2_mw,
    d1m.load_d1_morning_mw,
    -- Weather (ADR-0008). temp_obs_c is realised weather: training and "oracle weather"
    -- replays only. temp_fc_c is the forecast an issue at issue_at_utc could have used
    -- (NULL before Open-Meteo's archive starts, mid-January 2024).
    wx.temp_obs_c,
    wx.temp_fc_c,
    wx.fc_lead_days,
    wx.wind_obs_ms,
    wx.wind_fc_ms,
    wx.cloud_fc_pct,
    -- RTE's own day-ahead forecast: a baseline to beat, never a model input.
    cur.rte_forecast_d1_mw
from latest as cur
inner join {{ ref('stg_reference__calendar') }} as cal
    on cal.paris_date = cur.paris_date
left join by_paris as p48
    on p48.region_code = cur.region_code
    and p48.ts_paris = cur.ts_paris - interval '2 days'
left join by_paris as p48_lo
    on p48_lo.region_code = cur.region_code
    and p48_lo.ts_paris = cur.ts_paris - interval '2 days' - interval '30 minutes'
left join by_paris as p48_hi
    on p48_hi.region_code = cur.region_code
    and p48_hi.ts_paris = cur.ts_paris - interval '2 days' + interval '30 minutes'
left join latest as u48
    on u48.region_code = cur.region_code and u48.ts_utc = cur.ts_utc - interval '48 hours'
left join by_paris as p168
    on p168.region_code = cur.region_code
    and p168.ts_paris = cur.ts_paris - interval '7 days'
left join by_paris as p168_lo
    on p168_lo.region_code = cur.region_code
    and p168_lo.ts_paris = cur.ts_paris - interval '7 days' - interval '30 minutes'
left join by_paris as p168_hi
    on p168_hi.region_code = cur.region_code
    and p168_hi.ts_paris = cur.ts_paris - interval '7 days' + interval '30 minutes'
left join latest as u168
    on u168.region_code = cur.region_code and u168.ts_utc = cur.ts_utc - interval '168 hours'
left join by_paris as p336
    on p336.region_code = cur.region_code
    and p336.ts_paris = cur.ts_paris - interval '14 days'
left join by_paris as p336_lo
    on p336_lo.region_code = cur.region_code
    and p336_lo.ts_paris = cur.ts_paris - interval '14 days' - interval '30 minutes'
left join by_paris as p336_hi
    on p336_hi.region_code = cur.region_code
    and p336_hi.ts_paris = cur.ts_paris - interval '14 days' + interval '30 minutes'
left join latest as u336
    on u336.region_code = cur.region_code and u336.ts_utc = cur.ts_utc - interval '336 hours'
left join rolling
    on rolling.region_code = cur.region_code and rolling.ts_utc = cur.ts_utc
left join d1_morning as d1m
    on d1m.region_code = cur.region_code and d1m.paris_date = cur.paris_date - 1
left join {{ ref('int_weather_features') }} as wx
    on wx.region_code = cur.region_code and wx.ts_utc = cur.ts_utc
