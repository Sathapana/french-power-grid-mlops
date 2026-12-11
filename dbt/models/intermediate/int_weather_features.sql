{{
    config(
        post_hook=[
            "create unique index if not exists {{ this.name }}_key_idx on {{ this }} (region_code, ts_utc)",
            "analyze {{ this }}",
        ]
    )
}}
{#-
  Weather on the 30-min grid, with the forecast a day-ahead issue could really have used.

  Grid: :00 slots take the hourly value; :30 slots the mean of the two surrounding hours.

  Honest forecast (ADR-0008). The forecast for Paris date D is issued at D-1 12:00 Paris
  (10:00 or 11:00 UTC). The newest weather run surely published by then is the 00 UTC run of
  D-1, so slot t needs a lead of t - (D-1 00:00 UTC): 22 to 47.5 h. Open-Meteo archives
  fixed leads of 24 h (d1) and 48 h (d2); each slot takes the nearer one. d1 serves leads of
  22-36 h, at most 14 h optimistic; d2 serves 36-47.5 h, up to 12 h pessimistic.
-#}
{%- set cols = ['temp_obs_c', 'humidity_obs_pct', 'wind_obs_ms', 'temp_fc_d1_c', 'temp_fc_d2_c', 'wind_fc_d1_ms', 'wind_fc_d2_ms', 'cloud_fc_d1_pct', 'cloud_fc_d2_pct'] %}
with hourly as (
    select * from {{ ref('int_weather_hourly') }}
),

slots as (
    select * from hourly

    union all

    select
        a.region_code,
        a.ts_utc + interval '30 minutes'                            as ts_utc,
        {%- for c in cols %}
        (a.{{ c }} + b.{{ c }}) / 2                                 as {{ c }}{{ "," if not loop.last }}
        {%- endfor %}
    from hourly as a
    inner join hourly as b
        on b.region_code = a.region_code and b.ts_utc = a.ts_utc + interval '1 hour'
),

leads as (
    select
        slots.*,
        extract(epoch from slots.ts_utc - (
            date_trunc('day', {{ issue_at_utc(to_paris('slots.ts_utc') ~ '::date') }} at time zone 'UTC')
            at time zone 'UTC'
        )) / 3600.0                                                 as needed_lead_h
    from slots
)

select
    region_code,
    ts_utc,
    temp_obs_c,
    humidity_obs_pct,
    wind_obs_ms,
    needed_lead_h,
    case when needed_lead_h < 36 then 1 else 2 end                  as fc_lead_days,
    case when needed_lead_h < 36 then temp_fc_d1_c else temp_fc_d2_c end
                                                                    as temp_fc_c,
    case when needed_lead_h < 36 then wind_fc_d1_ms else wind_fc_d2_ms end
                                                                    as wind_fc_ms,
    case when needed_lead_h < 36 then cloud_fc_d1_pct else cloud_fc_d2_pct end
                                                                    as cloud_fc_pct,
    temp_fc_d1_c,
    temp_fc_d2_c
from leads
