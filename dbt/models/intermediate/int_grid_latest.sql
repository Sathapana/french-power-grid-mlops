{{
    config(
        post_hook=[
            "create unique index if not exists {{ this.name }}_key_idx on {{ this }} (region_code, ts_utc)",
            "analyze {{ this }}",
        ]
    )
}}
{#-
  Best value known *today* per (region_code, ts_utc): the most mature vintage, then the
  latest version of it. This is the training label / ground truth and the "historical"
  (consolidated inputs, optimistic) track of ADR-0004. Never use it to reconstruct what
  was known at a past forecast time: that is as_of().
-#}
select
    region_code,
    ts_utc,
    {{ to_paris('ts_utc') }}                                         as ts_paris,
    {{ to_paris('ts_utc') }}::date                                   as paris_date,
    source_vintage,
    known_from_utc,
    consumption_mw,
    rte_forecast_d1_mw,
    rte_forecast_d0_mw,
    nuclear_mw,
    wind_mw,
    solar_mw,
    hydro_mw,
    thermal_mw,
    bioenergy_mw,
    pumping_mw,
    net_physical_exchange_mw,
    co2_g_per_kwh
from (
    select
        v.*,
        row_number() over (
            partition by region_code, ts_utc
            order by vintage_rank desc, known_from_utc desc
        ) as maturity_rank
    from {{ ref('int_grid_vintages') }} as v
) as ranked
where maturity_rank = 1
