{#-
  Map raw French eCO2mix columns to the canonical English measure set shared by every
  vintage. National and regional exports carry different columns: the ones a scope
  lacks come out as typed NULLs, so the two scopes can be UNIONed.
-#}
{% macro canonical_measures(scope) -%}
    -- Consumption <= 0 is physically impossible for any region (e.g. Ile-de-France reads 0
    -- on 2026-08-23 18:00 between ~5,700 MW neighbours). Nulled here, flagged, and the
    -- flagged days must be reviewed in the known_data_gaps seed (assert_sentinels_reviewed).
    case when consommation > 0 then consommation end::double precision as consumption_mw,
    coalesce(consommation <= 0, false)                              as consumption_sentinel,
    {%- if scope == 'national' %}
    prevision_j1::double precision                                  as rte_forecast_d1_mw,
    prevision_j::double precision                                   as rte_forecast_d0_mw,
    case when fioul is null and charbon is null and gaz is null then null
         else coalesce(fioul, 0) + coalesce(charbon, 0) + coalesce(gaz, 0)
    end::double precision                                           as thermal_mw,
    taux_co2::double precision                                      as co2_g_per_kwh,
    {%- else %}
    null::double precision                                          as rte_forecast_d1_mw,
    null::double precision                                          as rte_forecast_d0_mw,
    thermique::double precision                                     as thermal_mw,
    null::double precision                                          as co2_g_per_kwh,
    {%- endif %}
    nucleaire::double precision                                     as nuclear_mw,
    eolien::double precision                                        as wind_mw,
    solaire::double precision                                       as solar_mw,
    hydraulique::double precision                                   as hydro_mw,
    bioenergies::double precision                                   as bioenergy_mw,
    pompage::double precision                                       as pumping_mw,
    ech_physiques::double precision                                 as net_physical_exchange_mw
{%- endmacro %}


{#- Keep the 30-min grain (:00 and :30). 15-min rows stay in raw for DQ use. -#}
{% macro is_half_hour(ts) -%}
extract(minute from {{ ts }}) in (0, 30)
{%- endmacro %}
