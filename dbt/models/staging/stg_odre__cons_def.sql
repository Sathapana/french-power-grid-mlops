{#-
  Consolidated / definitive history at 30-min grain, national + 12 regions.

  known_from_utc is an *assumption*, not a fact: RTE does not timestamp cons-def releases.
  A month's values are treated as known from month start + var('cons_def_known_after_months')
  (Paris time). Observed lag is about 3 months (2026-12); 4 is deliberately conservative. It only
  matters for as_of() reconstructions in the honest track (ADR-0004).
-#}
{% set lag_months = var('cons_def_known_after_months') %}

with unioned as (
    select
        region_code,
        ts_utc,
        nature,
        loaded_at_utc,
        {{ canonical_measures('national') }}
    from {{ source('odre', 'odre_national_cons_def') }}
    where {{ is_half_hour('ts_utc') }}

    union all

    select
        region_code,
        ts_utc,
        nature,
        loaded_at_utc,
        {{ canonical_measures('regional') }}
    from {{ source('odre', 'odre_regional_cons_def') }}
    where {{ is_half_hour('ts_utc') }}
)

select
    region_code,
    ts_utc,
    case
        when nature ilike '%définitive%' or nature ilike '%definitive%' then 'definitive'
        else 'consolidated'
    end                                                             as source_vintage,
    (date_trunc('month', {{ to_paris('ts_utc') }}) + interval '{{ lag_months }} months')
        at time zone 'Europe/Paris'                                 as known_from_utc,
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
