{#-
  Provisional real-time vintages at 30-min grain, national + 12 regions.
  One row per published version: known_from_utc = when our collector first saw it.
  National future rows carry only RTE's as-published day-ahead forecast (no consumption
  yet); they are kept on purpose: that is the honest RTE baseline.
-#}
with unioned as (
    select
        region_code,
        ts_utc,
        ingested_at_utc,
        loaded_at_utc,
        {{ canonical_measures('national') }}
    from {{ source('odre', 'odre_national_tr_revisions') }}
    where {{ is_half_hour('ts_utc') }}

    union all

    select
        region_code,
        ts_utc,
        ingested_at_utc,
        loaded_at_utc,
        {{ canonical_measures('regional') }}
    from {{ source('odre', 'odre_regional_tr_revisions') }}
    where {{ is_half_hour('ts_utc') }}
)

select
    region_code,
    ts_utc,
    'tr'::text                                                      as source_vintage,
    ingested_at_utc                                                 as known_from_utc,
    loaded_at_utc,
    consumption_mw,
    consumption_sentinel,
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
from unioned
