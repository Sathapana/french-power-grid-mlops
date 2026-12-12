{{
    config(
        materialized='incremental',
        incremental_strategy='delete+insert',
        unique_key=['region_code', 'ts_utc'],
        post_hook=[
            "create unique index if not exists {{ this.name }}_key_idx on {{ this }} (region_code, ts_utc)",
            "create index if not exists {{ this.name }}_paris_idx on {{ this }} (region_code, ts_paris)",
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
with base as (
    select v.*
    from {{ ref('int_grid_vintages') }} as v
    {% if is_incremental() %}
    where exists (
        select 1
        from {{ ref('int_grid_vintages') }} as touched
        where touched.region_code = v.region_code
          and touched.ts_utc = v.ts_utc
          and (
              -- tr arrives in small, frequent loads: re-rank what was loaded in the last hour.
              (
                  touched.source_vintage = 'tr'
                  and touched.loaded_at_utc >= (
                      select coalesce(max(loaded_at_utc), '1900-01-01'::timestamptz) - interval '1 hour'
                      from {{ this }}
                  )
              )
              -- cons-def is reloaded as one whole batch: only a batch newer than the last one
              -- built. A margin here would re-rank all ~3 M rows on every run after a reload.
              or (
                  touched.source_vintage != 'tr'
                  and touched.loaded_at_utc > (
                      select coalesce(max(loaded_at_utc), '1900-01-01'::timestamptz)
                      from {{ this }}
                      where source_vintage != 'tr'
                  )
              )
              or (
                  touched.source_vintage = 'tr'
                  and touched.known_from_utc >= (
                      select coalesce(max(known_from_utc), '1900-01-01'::timestamptz) - interval '7 days'
                      from {{ this }}
                      where source_vintage = 'tr'
                  )
              )
          )
    )
    {% endif %}
)

select
    region_code,
    ts_utc,
    {{ to_paris('ts_utc') }}                                         as ts_paris,
    {{ to_paris('ts_utc') }}::date                                   as paris_date,
    source_vintage,
    known_from_utc,
    loaded_at_utc,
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
        b.*,
        row_number() over (
            partition by region_code, ts_utc
            order by vintage_rank desc, known_from_utc desc
        ) as maturity_rank
    from base as b
) as ranked
where maturity_rank = 1
