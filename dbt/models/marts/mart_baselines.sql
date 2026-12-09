{{
    config(
        post_hook=[
            "create unique index if not exists {{ this.name }}_key_idx on {{ this }} (region_code, ts_utc)",
            "analyze {{ this }}",
        ]
    )
}}
{#-
  The three mandatory zero-ML baselines, side by side with the actual value, per 30-min
  slot (historical track). Every model must beat these; RTE's is the one that matters.

    1. persistence_168h   y_hat(t) = y(t - 7 days)
    2. rte_d1             RTE's published day-ahead forecast (national only)
    3. calendar band      q05/q50/q95 from the 3 prior years (int_calendar_band)
-#}
select
    f.region_code,
    f.ts_utc,
    f.paris_date,
    f.slot_of_day,
    f.day_type,
    f.dst_transition,
    f.issue_at_utc,
    f.track,
    f.consumption_mw,
    f.lag_168h_mw                                                   as persistence_168h_mw,
    f.rte_forecast_d1_mw                                            as rte_d1_mw,
    b.q05_mw                                                        as cal_band_q05_mw,
    b.q50_mw                                                        as cal_band_q50_mw,
    b.q95_mw                                                        as cal_band_q95_mw,
    b.n_obs                                                         as cal_band_n_obs,
    f.consumption_mw - f.lag_168h_mw                                as resid_persistence_168h_mw,
    f.consumption_mw - f.rte_forecast_d1_mw                         as resid_rte_d1_mw,
    f.consumption_mw - b.q50_mw                                     as resid_cal_band_q50_mw,
    case
        when f.consumption_mw is null or b.q05_mw is null then null
        else f.consumption_mw between b.q05_mw and b.q95_mw
    end                                                             as in_cal_band
from {{ ref('mart_grid_features') }} as f
left join {{ ref('int_calendar_band') }} as b
    on b.region_code = f.region_code
    and b.target_year = f.year
    and b.month = f.month
    and b.day_type = f.day_type
    and b.slot_of_day = f.slot_of_day
where f.consumption_mw is not null
