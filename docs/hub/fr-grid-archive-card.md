---
license: other
license_name: etalab-2.0-and-cc-by-4.0
license_link: https://www.etalab.gouv.fr/licence-ouverte-open-licence/
pretty_name: French power grid archive (gridcast)
tags:
  - energy
  - electricity
  - time-series
  - france
configs:
  - config_name: national_tr_revisions
    data_files: "revisions/national_tr/**/*.parquet"
    default: true
  - config_name: regional_tr_revisions
    data_files: "revisions/regional_tr/**/*.parquet"
  - config_name: forecasts
    data_files: "forecasts/**/*.parquet"
  - config_name: weather_forecast_snapshots
    data_files: "weather/openmeteo_live/**/*.parquet"
---

# French power grid archive (gridcast)

The append-only archive behind [gridcast](https://github.com/Sathapana/french-power-grid-mlops),
a day-ahead forecast of French electricity consumption. A GitHub Actions job writes to it
every hour; nothing in it is ever rewritten.

| Config | What a row is | Written by |
|---|---|---|
| `national_tr_revisions` | one *version* of a 15-min national éCO2mix value, stamped `ingested_at_utc` | hourly collector |
| `regional_tr_revisions` | the same for the 12 metropolitan regions (`region_code` = INSEE code) | hourly collector |
| `forecasts` | one half-hour of one region's day-ahead forecast (`q05`, `q50`, `q95`), issued at D-1 12:00 Paris; `model_version` tells the models apart (LightGBM: France + 12 regions; MSTL baseline: France) | daily issue job |
| `weather_forecast_snapshots` | the Open-Meteo forecast for one station-hour, as served at `fetched_at_utc` | hourly collector |

**Why revisions.** RTE publishes real-time (`tr`) éCO2mix values and then overwrites them in
place. Keeping every version is the only way to know later what was known at forecast time.
To rebuild that view, keep for each key the latest row with `ingested_at_utc <= t0`.

`state/` (the collector's bookkeeping) and `runs/` (JSON heartbeats) are not data configs.

## Sources and licences
- Electricity: RTE éCO2mix via [ODRÉ](https://odre.opendatasoft.com/), Licence Ouverte /
  Etalab 2.0.
- Weather forecasts: [Open-Meteo](https://open-meteo.com/), CC BY 4.0. The free API is for
  non-commercial use only.
- Weather observations (model inputs, not stored here): Météo-France via
  [data.gouv.fr](https://www.data.gouv.fr/), Licence Ouverte / Etalab 2.0.
- Forecasts: produced by gridcast from the data above.
