# Data Resource Audit: French Power Grid Analytics Warehouse & Live Forecast/Anomaly Service

## Access & License Compliance

All sources below are verified **100% Free-Access / Open Data** (zero paid tiers, zero credit cards required).

| Role | Source / Dataset ID | Endpoint Type & URL | Update Cadence | Access & License | Auth Friction | Quota / Rate Limit |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Primary Live National | ODRÉ / RTE `eco2mix-national-tr` | REST JSON [`/records`](https://opendata.reseaux-energies.fr/api/explore/v2.1/catalog/datasets/eco2mix-national-tr/records) | 15-minute real-time provisional | `OPEN_DATA (Etalab Open Licence 2.0)` | Keyless | 50,000 calls/month fair-use (shared across ODRÉ) |
| Primary Historical National | ODRÉ / RTE `eco2mix-national-cons-def` | Bulk Export [`/exports/parquet`](https://opendata.reseaux-energies.fr/api/explore/v2.1/catalog/datasets/eco2mix-national-cons-def/exports/parquet) | Monthly consolidated / annual definitive (since 2012) | `OPEN_DATA (Etalab Open Licence 2.0)` | Keyless | Uncapped bulk export (1 request per backfill) |
| Primary Live Regional | ODRÉ / RTE `eco2mix-regional-tr` | REST JSON [`/records`](https://opendata.reseaux-energies.fr/api/explore/v2.1/catalog/datasets/eco2mix-regional-tr/records) | Hourly / 15-min across 12 metropolitan regions | `OPEN_DATA (Etalab Open Licence 2.0)` | Keyless | Shared 50,000 calls/month (batch 12 regions via `limit=100`) |
| Primary Historical Regional | ODRÉ / RTE `eco2mix-regional-cons-def` | Bulk Export [`/exports/parquet`](https://opendata.reseaux-energies.fr/api/explore/v2.1/catalog/datasets/eco2mix-regional-cons-def/exports/parquet) | Monthly consolidated / annual definitive (since 2013) | `OPEN_DATA (Etalab Open Licence 2.0)` | Keyless | Uncapped bulk export (1 request per backfill) |
| Primary Weather Covariate | Météo-France `donnees-climatologiques-de-base-horaires` | Bulk `.csv.gz` per department on [`data.gouv.fr`](https://www.data.gouv.fr/datasets/donnees-climatologiques-de-base-horaires/) | Daily update for rolling 2-year window; monthly/annual archives | `OPEN_DATA (Etalab Open Licence 2.0)` | Keyless | Static file downloads (12 dept files/day = 372/month) |
| Optional Live Weather API | Météo-France `DonneesPubliquesObservation` | REST JSON via [Météo-France API Portal](https://portail-api.meteofrance.fr/) | 6-minute / hourly (last 24h) across 2,000+ stations | `FREE_API_NO_CC (Etalab Open Licence 2.0)` | Free portal account + API token | 100 req/min |
| Calendar Covariate | Etalab French Public Holidays | REST JSON [`metropole.json`](https://calendrier.api.gouv.fr/jours-feries/metropole.json) | Annual statutory calendar | `OPEN_DATA (Etalab Open Licence 2.0)` | Keyless | Effectively unlimited (1 call/year) |
| Optional Secondary Price/Flow | ENTSO-E Transparency Platform | REST XML via [ENTSO-E Transparency](https://transparency.entsoe.eu/) | Hourly day-ahead prices & cross-border flows | `FREE_API_NO_CC (EU Regulation 543/2013 Open Reuse)` | Free account + manual email to `transparency@entsoe.eu` (`RESTful API access`) | 400 req/min |
| Optional Secondary Weather (Non-Commercial) | Open-Meteo Historical & Forecast API | REST JSON via [Open-Meteo](https://open-meteo.com/) | Hourly forecast & ERA5 archive | `FREE_API_NO_CC (CC BY 4.0 non-commercial free tier)` | Keyless | 10,000 weighted calls/day |

## Key Schema & Timezone Highlights

- **Canonical ODRÉ Fields:** `date_heure` (ISO-8601 timestamp), `consommation` (MW), `prevision_j1` (day-ahead RTE forecast, MW), `prevision_j` (intraday RTE forecast, MW), generation mix (`nucleaire`, `eolien`, `solaire`, `hydraulique`, `gaz`, `fioul`, `charbon`, `bioenergies`), `taux_co2` (gCO2eq/kWh), cross-border commercial exchanges (`ech_comm_angleterre`, `ech_comm_espagne`, `ech_comm_italie`, `ech_comm_suisse`, `ech_comm_allemagne_belgique`), and regional keys (`code_insee_region`, `libelle_region`).
- **Timezone & DST Contract:** ODRÉ timestamps reflect `Europe/Paris` civil time (CET/CEST), which produces 23-hour spring-forward days and 25-hour fall-back days with a repeated `02:00–02:45` local hour. All ingestion layers must store canonical `ts_utc` primary keys while deriving `Europe/Paris` local hour, weekday, and holiday flags for modeling.

## Ingestion & Pagination Pitfalls

- **Paginated `/records` vs. Bulk `/exports/parquet`:** Opendatasoft Explore API v2.1 `/records` enforces a hard `offset` pagination cap at `10,000` rows. Multi-year backfills (490,560+ national rows and 2,943,360+ regional rows over 2013–2026) cannot be paginated via `/records` and **must** use `/exports/parquet` (1 bulk HTTP request per dataset).
- **Provisional vs. Consolidated Consolidation Delay:** `eco2mix-national-tr` and `eco2mix-regional-tr` emit provisional near-real-time telemetry that RTE reconciles and revises roughly **1 month later** (consolidated) and again annually (definitive) in `eco2mix-national-cons-def` / `eco2mix-regional-cons-def`. Backtests and drift monitors must preserve `as_of_timestamp` vintage snapshots rather than overwriting live rows silently.
- **Registration & Weighting Friction:** ENTSO-E requires manual email approval (`transparency@entsoe.eu` with subject `RESTful API access`); Météo-France's live 24h portal requires a free token whereas `data.gouv.fr` bulk `.csv.gz` files are keyless and commercially safe (`Etalab 2.0`); Open-Meteo's free tier is non-commercial and weights historical queries by `date_range x locations x variables`.

## Code-Verified Quota Budget

Verified via runnable [`quota_check.py`](./quota_check.py) (exit code `0`):
- **Steady-State Monthly Polling:** `96` national calls/day (`2,976`/month) + `24` batched regional calls/day (`744`/month) = **`3,720` calls/month** against the `50,000` ODRÉ fair-use cap (**`7.44%` utilization**, well under the `20%` safety ceiling).
- **Naive Tight-Loop Exhaustion:** Polling at 1-second cadence generates `2,678,400` calls/month and exhausts the `50,000` cap in **`13.89` hours**.
- **Historical Backfill Volume (14 Years, 2013–2026):** `490,560` national 15-min rows + `2,943,360` regional rows (~`114.6 MB` compressed Parquet via `2` `/exports/parquet` requests).
- **Covariate Footprint:** `12` Météo-France `.csv.gz` department downloads/day (`372`/month, keyless) + `1` Etalab public-holiday JSON fetch/year; optional Open-Meteo backfill = `840` weighted calls vs. `10,000`/day cap (`8.4%`), and ENTSO-E steady polling = `1` req/min vs. `400` req/min cap.

## Verified Against Live API & Loaded Backfill (2026-12-09)

These findings supersede the estimates above where they differ:
- **Quota is per dataset:** `X-RateLimit-dataset-Limit: 50000`, reset monthly, plus a 10M/day global limit. One `/exports/parquet` call costs 1 whatever its size. `/records` returns at most 100 rows per call.
- **`tr` is overwritten in place:** a rolling window of about 3 months with no version history. Provisional values only survive if snapshotted (ADR-0001). The national `tr` window also carries `prevision_j1` for future slots through the end of D+1.
- **Consolidation lag is about 3 months:** cons-def currently ends 2026-08-31.
- **Backfill actuals:**
  - national cons-def: 18.8 MB Parquet, 514,212 rows (2012-01-01 → 2026-08-31, 15-min rows). Only 257,105 have `consommation`, so it is effectively 30-min.
  - regional cons-def: 75.5 MB, 2,874,480 rows (2013-01-01 → 2026-08-31, 30-min, 12 regions, no Corsica).
- **Regions sum to national** in cons-def (to rounding). In `tr`, the regional sum is about 0.04% below the national figure.
- **Autumn DST gap:** every éCO2mix dataset (cons-def 2012–2025 *and* `tr` 2026-10-25) leaves out the first occurrence of the repeated 02:00–02:45 Paris hour (UTC 00:00–00:45) on every autumn DST day, giving 48 half-hours instead of 50. Spring days have 46, but cons-def adds phantom rows labelled with the non-existent 02:xx local hour (same UTC instants as 03:xx, different values at :30). `normalize()` keeps the label-consistent row; with that, regions sum to national everywhere (ADR-0002).
- **Data defects found by the dbt tests:** Île-de-France consumption = 0 MW at 2026-08-23 18:00 Paris (consolidated), and an empty 00:00 slot on 2026-01-01 in every region. Both are nulled or allowed through the `known_data_gaps` seed. No flat lines (4 or more identical half-hours) in 13 years.
- **Regional vs national in `tr`:** 0.7–2.8% gaps in some slots (Sep–Dec 2026), well above cons-def coherence. Level 2 reconciles to the sum of regions.
- **Revisions observed:** 28 national `tr` rows were revised within about 1 hour on 2026-12-09, so the revision log is already capturing real changes.
- **Schema drift:** numeric fields typed as text, stray `column_NN` fields, and different columns between `tr` and cons-def. `gridcast` coerces measures and adds Postgres columns when new ones appear.
