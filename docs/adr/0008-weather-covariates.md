# ADR-0008: Weather covariates and the honest forecast lead

**Status:** accepted (2026-12-11). Refines the weather part of [ADR-0004](0004-leakage-policy.md).

## Stations
One Météo-France station per region: the main airport or synoptic station of the region's
largest city (`dbt/seeds/weather_stations.csv`), e.g. Paris-Montsouris, Lyon-Bron,
Lille-Lesquin, Marignane. All 12 reported temperature for at least 97% of the hours of every
month since 2020. France is the **population-weighted** mean of the 12 (INSEE 2021
populations). It is left NULL when fewer than 10 stations reported, because a missing
southern station would otherwise make France look colder.

One station is a coarse picture of a region: Provence-Alpes-Côte d'Azur (Marignane vs Nice)
and Auvergne-Rhône-Alpes (Lyon vs the Alps) are the weakest. Adding a second station is a
seed change if Level 2 errors point there.

## Sources and their use

| Source | Period | Used for | Never used for |
|---|---|---|---|
| Météo-France hourly observations (data.gouv.fr, Etalab 2.0) | 2020-01 → yesterday | training; "oracle weather" replays | anything at issue time |
| Open-Meteo Previous Runs, 1-day and 2-day lead (CC BY 4.0, non-commercial) | 2024-01-19 → | the honest backtest | |
| Open-Meteo forecast snapshots, taken by every collector run | 2026-12-11 → | the live track | |

- **Observations.** One `.csv.gz` per department and period (`H_<dept>_previous-2020-2024`,
  `H_<dept>_latest-2025-2026`). The URLs are resolved from the data.gouv.fr dataset API, so
  the yearly renaming of the period files needs no code change. Times are UTC. The loader
  upserts, because Météo-France corrects recent values.
- **Previous Runs.** `_previous_dayN` is the value forecast N × 24 h before the valid hour
  (best-match model). The archive starts 2024-01-19 for these coordinates, a little later
  than the "January 2024" in the docs.
- **Snapshots.** `gridcast weather-snapshot` runs in `collect.yml` right after the `tr`
  step and writes `weather/openmeteo_live/date=D/<stamp>.parquet` to the archive. The live
  track then picks the newest snapshot fetched before the issue time, the same as-of
  pattern as `tr` (ADR-0001). The step runs after `tr` so a weather outage cannot cost a
  `tr` snapshot.

## The honest lead
The forecast for day D is issued at D-1 12:00 Paris, which is 10:00 or 11:00 UTC. The newest
weather run that is certainly published by then is the **00 UTC run of D-1** (out by about
07 UTC). Counted from that run, D's slots need a lead of **22 to 47.5 h**. The archive only
has leads of exactly 24 h and 48 h, so each slot takes the **nearer** one:
- 1-day lead for needed leads under 36 h: at most 14 h optimistic;
- 2-day lead from 36 h: up to 12 h pessimistic.

`assert_weather_lead_is_available` fails the build if the issue time or the grid ever moves a
needed lead outside [22 h, 48 h).

National temperature error against observations, Feb 2024 – Dec 2026:

| Forecast | MAE | Bias |
|---|---|---|
| 1-day lead only | 0.47 °C | |
| 2-day lead only | 0.58 °C | |
| **Honest (nearest lead)** | **0.51 °C** | −0.13 °C |

Regional errors are about 1.0–1.2 °C: single stations are noisier than a weighted mean.

## Is weather worth it? Sizing before any model
`scripts/weather_signal.py` sets MSTL's national error against the temperature change MSTL
cannot see: the slot's temperature minus the mean of days D-9..D-2. A linear fit (change,
plus change in heating degrees below 15 °C) is made on 2024 and scored on 2025-01-01 ..
2026-12-08:

| | MAE | vs RTE (1,273 MW) |
|---|---|---|
| MSTL (Level 1) | 1,512 MW | 1.19 |
| MSTL + linear correction, honest forecast | 1,361 MW | 1.07 |
| MSTL + linear correction, observed ("oracle") | 1,358 MW | 1.07 |

- For every degree colder than the recent past, MSTL under-forecasts by about 0.4 GW.
- Using the honest forecast instead of the real temperature costs almost nothing at
  national level (3 MW). Weather forecast error is not the bottleneck; the model is.
- A crude correction already passes the Level 2 bar (≤ 1.15 × RTE). The weekend 5–6 models
  should do clearly better. This is a sizing check, not a model; nothing is promoted from it.

## Consequences
- `mart_grid_features` gains `temp_obs_c`, `temp_fc_c`, `fc_lead_days`, `wind_fc_ms` and
  `cloud_fc_pct`. Models may train on `temp_obs_c`, but must be scored, and served, on
  `temp_fc_c` or a live snapshot.
- Backtests that need weather start at **2024-02-01**, the first complete month of the
  forecast archive. Earlier golden events (COVID 2020, December 2022) replay with observed
  weather and are labelled "oracle weather".
- Open-Meteo is CC BY 4.0 and **non-commercial** on the free tier. Any page that shows its
  data (the dashboard, weekend 8) must link to open-meteo.com.
