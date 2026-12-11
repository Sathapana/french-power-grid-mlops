{#-
  No holes in the weather inputs: every station must have temperature for at least 97% of the
  hours of every complete month inside each source's span (observations; forecasts at each
  lead). The first and last month of a span may be partial and are skipped. A station that
  dies or moves, or a forecast-archive gap, shows up here.
-#}
with series as (
    select station_id, 'obs' as source, ts_utc, temp_c
    from {{ ref('stg_meteofrance__hourly_obs') }}
    union all
    select station_id, 'fc_d' || lead_days, ts_utc, temp_c
    from {{ ref('stg_openmeteo__previous_runs') }}
),

spans as (
    select
        source,
        date_trunc('month', min(ts_utc) at time zone 'UTC') + interval '1 month' as first_month,
        date_trunc('month', max(ts_utc) at time zone 'UTC') - interval '1 month' as last_month
    from series
    group by source
),

expected as (
    select st.station_id, sp.source, m as month_start,
           extract(epoch from (m + interval '1 month') - m) / 3600 as hours
    from spans as sp
    cross join generate_series(sp.first_month, sp.last_month, interval '1 month') as m
    cross join {{ ref('weather_stations') }} as st
),

observed as (
    select station_id, source, date_trunc('month', ts_utc at time zone 'UTC') as month_start,
           count(temp_c) as n
    from series
    group by 1, 2, 3
)

select e.station_id, e.source, e.month_start, coalesce(o.n, 0) as n, e.hours
from expected as e
left join observed as o using (station_id, source, month_start)
where coalesce(o.n, 0) < 0.97 * e.hours
