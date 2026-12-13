"""Methodology & Architecture page: plain-English overview and technical deep dive.

Grounded in docs/adr/0001..0016, docs/research/methodology.md, and docs/research/data-audit.md.
Renders completely offline without network calls or extra dependencies.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

REPO = "https://github.com/Sathapana/french-power-grid-mlops"

st.title("Methodology & Architecture")
st.caption(
    "How gridcast turns messy, retrospectively revised grid telemetry into leakage-free, "
    "calibrated day-ahead forecasts for France and its 12 metropolitan regions — on a $0/month "
    f"open-source stack. [Repository & ADRs]({REPO})"
)

# ---------------------------------------------------------------------------
# Headline summary metrics (grounded in ADR-0006, ADR-0010, ADR-0013)
# ---------------------------------------------------------------------------
m1, m2, m3, m4 = st.columns(4)
m1.metric(
    "France MAE (Backtest)",
    "1,115 MW",
    "-13.1% vs RTE (1,284 MW)",
    help=(
        "Walk-forward backtest (Feb 2024 – Nov 2026, 48,849 half-hour slots) using honest "
        "forecast weather (ADR-0010). Success bar is <= 1.15 x RTE MAE."
    ),
)
m2.metric(
    "90% Interval Coverage",
    "88.2% (89.9% tracked)",
    "Target: 87%–93%",
    help=(
        "Empirical share of actual half-hour loads falling inside the nominal 90% band "
        "(q05–q95). 88.2% with rolling CQR (ADR-0010); 89.9% with online tracking "
        "(eta = 0.02, ADR-0013)."
    ),
)
m3.metric(
    "Coherent Hierarchy",
    "13 Series",
    "France = sum(12 regions)",
    help=(
        "One global LightGBM quantile model reconciled by Weighted Least Squares (WLS) so "
        "regional forecasts always add up to the national total (ADR-0009, ADR-0010)."
    ),
)
m4.metric(
    "Cloud Cost",
    "$0 / month",
    "Zero credit cards",
    help=(
        "GitHub Actions (always-on jobs) + Hugging Face Hub (Parquet archive & model card) "
        "+ Static HF Space + Streamlit Community Cloud (ADR-0006, ADR-0012)."
    ),
)

# ---------------------------------------------------------------------------
# 1. Executive-friendly TL;DR: How the system works in 4 steps
# ---------------------------------------------------------------------------
st.subheader("How the system works in 4 steps")
st.markdown(
    "Every day at **12:00 Paris time (D-1)**, `gridcast` publishes a 48-slot (30-minute) "
    "probabilistic electricity demand forecast for the next day (**D**) across France and all "
    "12 metropolitan regions — using only data that actually existed at noon."
)

c1, c2, c3, c4 = st.columns(4)
with c1, st.container(border=True):
    st.markdown("#### 1. Ingest")
    st.markdown(
        "**Hourly snapshots, never overwritten.**\n\n"
        "- Polls RTE éCO2mix real-time telemetry (`tr`) every hour via ODRÉ.\n"
        "- Appends only *changed* rows to an immutable revision log on Hugging Face Hub.\n"
        "- Snapshots live Open-Meteo weather forecasts at the same time."
    )
    st.caption("ADR-0001 · ADR-0008")

with c2, st.container(border=True):
    st.markdown("#### 2. Feature & Forecast")
    st.markdown(
        "**Strict D-1 12:00 Paris cutoff.**\n\n"
        "- Rebuilds calendar, holiday/bridge-day, load-lag (48h / 168h / 336h), and weather "
        "features strictly `as_of` noon.\n"
        "- One global **LightGBM** model predicts `q05`, `q50`, and `q95` on a scale-free target "
        "for all 13 series."
    )
    st.caption("ADR-0002 · ADR-0004 · ADR-0009")

with c3, st.container(border=True):
    st.markdown("#### 3. Calibrate & Reconcile")
    st.markdown(
        "**Coherent totals & honest uncertainty.**\n\n"
        "- **WLS reconciliation** projects medians so the 12 regions sum exactly to France.\n"
        "- **Conformal calibration (CQR)** + **online quantile tracking (`η = 0.02`)** keep "
        "the 90% prediction band inside the 87–93% target."
    )
    st.caption("ADR-0010 · ADR-0013")

with c4, st.container(border=True):
    st.markdown("#### 4. Monitor & Gate")
    st.markdown(
        "**Closed-loop MLOps governance.**\n\n"
        "- Hourly load & nuclear-supply alerting opens deduplicated GitHub Issues.\n"
        "- Weekly regime-aware drift checks separate cold snaps from model decay.\n"
        "- Challengers must beat production over **28 live shadow days** to promote."
    )
    st.caption("ADR-0011 · ADR-0014 · ADR-0015 · ADR-0016")

with st.expander("End-to-end architecture diagram (data & control flow)", expanded=False):
    st.code(
        """
  OPEN DATA SOURCES (100% Free, Zero Credit Cards)
  ┌─────────────────────────┐  ┌──────────────────────────┐  ┌─────────────────────────┐
  │ ODRÉ / RTE éCO2mix      │  │ Weather Covariates       │  │ Etalab Holidays         │
  │ - national/regional tr  │  │ - Météo-France (obs)     │  │ - calendrier.api.gouv   │
  │ - cons-def (3m lag)     │  │ - Open-Meteo (forecasts) │  │   (metropole.json)      │
  └────────────┬────────────┘  └────────────┬─────────────┘  └────────────┬────────────┘
               └────────────────────────────┼─────────────────────────────┘
                                            ▼
  SHARED CLI (gridcast.jobs) ──► Local: Docker Compose (Postgres 16 + dbt + Prefect + MLflow)
                             ──► Cloud: GitHub Actions (hourly collect, daily issue, weekly QA)
                                            │
                                            ▼
  IMMUTABLE ARCHIVE ON HUGGING FACE HUB (Parquet, atomic commits)
  ┌──────────────────────────────────────────────────────────────────────────────────────┐
  │ revisions/ (as-of tr log)  ·  weather/ (live snapshots)  ·  forecasts/ & features/   │
  │ alerts/  ·  labels/ (GitHub Issue verdicts)  ·  reports/ (drift & tr reconciliation) │
  └─────────────────────────────────────────┬────────────────────────────────────────────┘
                                            │
           ┌────────────────────────────────┼────────────────────────────────┐
           ▼                                ▼                                ▼
  DAILY ISSUANCE (D-1 12:00 Paris)  HOURLY MONITORING               WEEKLY GOVERNANCE
  - Global LightGBM (q05/q50/q95)   - Load alerts (sev >= 1, 2h)    - Regime drift (cold/mild)
  - WLS reconciliation (13 series)  - DQ flatline/missing blocker   - Shadow promotion gate
  - CQR + Online tracking (η=0.02)  - Nuclear supply detector       - Monthly tr vs cons-def
           │                                │                                │
           └────────────────────────────────┼────────────────────────────────┘
                                            ▼
  PUBLIC SERVING: Static HF Space (hourly HTML) + Streamlit Community Cloud (Live & Backtest)
        """.strip("\n"),
        language="text",
    )

st.divider()

# ---------------------------------------------------------------------------
# Deep-dive tabs
# ---------------------------------------------------------------------------
tab_trap, tab_data, tab_models, tab_mlops, tab_adrs = st.tabs(
    [
        "1. The Leakage Trap",
        "2. Data & Stack",
        "3. Models & Calibration",
        "4. Evaluation & MLOps",
        "5. ADR Digest (0001–0016)",
    ]
)

# ===========================================================================
# TAB 1: The Central Methodological Trap
# ===========================================================================
with tab_trap:
    st.header("The Central Methodological Trap: Vintage Leakage & Thermosensitivity")
    st.info(
        "**Plain-English summary:** Most energy ML tutorials download clean historical data and "
        "actual temperatures, train a model, and report impressive accuracy. In production, "
        "neither of those inputs exists yet at forecast time — live grid telemetry is provisional "
        "(and gets quietly revised months later), and tomorrow's weather is only a forecast. "
        "`gridcast` is engineered around this exact gap."
    )

    col_a, col_b = st.columns(2)
    with col_a, st.container(border=True):
        st.subheader("Trap A: Provisional vs. Consolidated Data")
        st.markdown(
            "- **Real-time feeds (`*-tr`) are overwritten in place:** ODRÉ keeps a ~3-month "
            "rolling window with no version history. `gridcast` observed 28, then 23 national "
            "`tr` rows revised within hours on a single day (ADR-0001, ADR-0004).\n"
            "- **3-month consolidation lag:** RTE replaces provisional values with consolidated "
            "figures (`*-cons-def`) roughly **3 months later** (not the 1 month in docs), "
            "and only keeps the *final* `prevision_j1`.\n"
            "- **Why naive tutorials fail:** Training or backtesting on `cons-def` without "
            "`as_of` snapshots silently leaks future revisions and overstates live accuracy."
        )

    with col_b, st.container(border=True):
        st.subheader("Trap B: Weather, Holidays & DST Quirks")
        st.markdown(
            "- **Steep electric-heating sensitivity:** France's residential electric heating adds "
            "**~2.4 GW per °C below 15°C**. Static residual thresholds trigger weeks of false "
            "alerts during cold snaps or mistake August holidays for outages.\n"
            "- **Weather-analysis leakage:** Open-Meteo's *Historical Forecast* API stitches the "
            "first hours of each run (effectively an analysis). Honest backtests require the "
            "*Previous Runs* API (1-day / 2-day lead, ADR-0004, ADR-0008).\n"
            "- **Upstream DST defects:** On every autumn DST day, éCO2mix drops UTC `00:00–00:45` "
            "(48 slots instead of 50). On spring DST days, `cons-def` emits duplicate rows with "
            "phantom `02:xx` local labels (ADR-0002)."
        )

    st.subheader("How `gridcast` enforces leakage-free semantics")
    sol_rows = [
        {
            "Failure Mode": "In-place `tr` overwrites",
            "gridcast Safeguard": "Append-only revision log (`revisions/<dataset>/...`)",
            "Verification": (
                "Hourly collector hashes non-null values + `nature`; only changed rows are "
                "appended with `ingested_at_utc` (ADR-0001)."
            ),
        },
        {
            "Failure Mode": "Reading future data at forecast time",
            "gridcast Safeguard": "dbt `as_of(relation, t0)` macro & D-1 12:00 Paris cutoff",
            "Verification": (
                "Loads lags >= 36–48 h; `assert_as_of_semantics`, `assert_as_of_no_leakage`, "
                "`assert_features_available_at_issue`, and a `1e6` future-perturbation test "
                "(ADR-0004, ADR-0007)."
            ),
        },
        {
            "Failure Mode": "Using realized weather when scoring",
            "gridcast Safeguard": "Honest weather lead (D-1 00 UTC run -> 22–47.5 h lead)",
            "Verification": (
                "Backtest uses Open-Meteo Previous Runs (nearest of 1d / 2d lead); live serving "
                "uses hourly Open-Meteo snapshots stamped `<= t0`; `tests/test_gbm.py` guards "
                "against observed weather leaking into scoring (ADR-0008, ADR-0009)."
            ),
        },
        {
            "Failure Mode": "Hiding the backtest-vs-live gap",
            "gridcast Safeguard": "Two-Track Evaluation + Monthly Reconciliation",
            "Verification": (
                "Historical backtests are explicitly labelled *consolidated inputs (optimistic)* "
                "for load; live shadow track uses `tr` as of `t0` and is reconciled against "
                "`cons-def` when it arrives ~3 months later (ADR-0004, ADR-0016)."
            ),
        },
        {
            "Failure Mode": "DST collisions & phantom rows",
            "gridcast Safeguard": (
                "Canonical `ts_utc` PK + `Europe/Paris` projection + `normalize()`"
            ),
            "Verification": (
                "`normalize()` keeps label-consistent rows on spring DST; feature lags use "
                "point-in-time `ts_utc - interval` self-joins instead of row-offset `LAG(n)` "
                "(ADR-0002, ADR-0003)."
            ),
        },
        {
            "Failure Mode": "Leaking RTE's forecast as a feature",
            "gridcast Safeguard": "`prevision_j1` is benchmark-only, never a model input",
            "Verification": (
                "Its exact publication time relative to D-1 12:00 Paris is undocumented, so it "
                "is excluded from `gridcast/features.py` (ADR-0004)."
            ),
        },
    ]
    st.dataframe(pd.DataFrame(sol_rows), hide_index=True, width="stretch")

# ===========================================================================
# TAB 2: Data Sources & Zero-Cost Open-Data Pipeline
# ===========================================================================
with tab_data:
    st.header("Data Sources & Zero-Cost Open-Data Pipeline")
    st.markdown(
        "Every dataset, API, and hosting layer in `gridcast` is **100% open data / free tier "
        "with zero credit cards** (ADR-0006). Bulk historical downloads use `/exports/parquet` "
        "to bypass Opendatasoft Explore API v2.1's `10,000`-row `/records` offset cap."
    )

    sources_df = pd.DataFrame(
        [
            {
                "Role": "Live National & Regional Load",
                "Source / Dataset ID": "ODRÉ / RTE `eco2mix-national-tr`, `eco2mix-regional-tr`",
                "License": "Etalab Open Licence 2.0 (keyless)",
                "Grain": "15-min raw (30-min forecast grid)",
                "Cadence & Quota": (
                    "Hourly `/exports/parquet` (7-day window): ~744 / 50,000 calls/mo per dataset "
                    "(1.5% of cap; 7.8% worst case with local 15-min demo)."
                ),
            },
            {
                "Role": "Historical Consolidated Load",
                "Source / Dataset ID": (
                    "ODRÉ / RTE `eco2mix-national-cons-def`, `eco2mix-regional-cons-def`"
                ),
                "License": "Etalab Open Licence 2.0 (keyless)",
                "Grain": "30-min effective (2012/2013 – present, ~3-month lag)",
                "Cadence & Quota": (
                    "1 bulk `/exports/parquet` call per backfill (18.8 MB national, 75.5 MB "
                    "regional) + weekly check for newly consolidated months (ADR-0016)."
                ),
            },
            {
                "Role": "Weather Observations (Training & Lags)",
                "Source / Dataset ID": (
                    "Météo-France `donnees-climatologiques-de-base-horaires` (data.gouv.fr)"
                ),
                "License": "Etalab Open Licence 2.0 (keyless)",
                "Grain": "Hourly, 12 synoptic/airport stations (1 per region)",
                "Cadence & Quota": (
                    "Daily `.csv.gz` download (~110 MB/day for 12 depts); population-weighted "
                    "mean for France (INSEE 2021; NULL if < 10 stations report, ADR-0008)."
                ),
            },
            {
                "Role": "Weather Forecasts (Backtest & Live)",
                "Source / Dataset ID": (
                    "Open-Meteo Previous Runs (1d/2d lead) & Forecast Snapshots"
                ),
                "License": "CC BY 4.0 non-commercial (keyless)",
                "Grain": "Hourly (2024-01-19+ archive; live snapshots from 2026-12-11)",
                "Cadence & Quota": (
                    "Hourly snapshot right after `tr` collect (ADR-0008); national temp MAE "
                    "0.51 °C vs observations."
                ),
            },
            {
                "Role": "French Public Holidays",
                "Source / Dataset ID": (
                    "Etalab `calendrier.api.gouv.fr/jours-feries/metropole.json`"
                ),
                "License": "Etalab Open Licence 2.0 (keyless)",
                "Grain": "Daily statutory calendar (Metropolitan France)",
                "Cadence & Quota": (
                    "Annual fetch (1 call/year); enriched with bridge days ('ponts')."
                ),
            },
        ]
    )
    st.dataframe(sources_df, hide_index=True, width="stretch")

    st.subheader("Dual-Lane Architecture (One Shared CLI)")
    lane1, lane2 = st.columns(2)
    with lane1, st.container(border=True):
        st.markdown("#### Always-On Cloud Lane ($0 / mo)")
        st.markdown(
            "- **GitHub Actions:** runs `collect.yml` (hourly `tr` + weather snapshot + hourly "
            "alerts + GitHub Issues + static site rebuild), `issue.yml` (daily D-1 12:00 Paris "
            "forecasts), `drift.yml` (weekly Mondays), `reconcile.yml` (weekly Wednesdays), "
            "`labels-sync.yml` (on issue label + nightly), and `promote.yml` (on model commit).\n"
            "- **Hugging Face Hub:** stores the append-only Parquet archive (`fr-grid-archive`) "
            "and versioned model cards (`fr-grid-model`, `production` / `challenger` / "
            "`mstl-baseline` tags).\n"
            "- **Public Front Ends:** Hourly static HTML on a free Hugging Face Space + "
            "interactive multi-page Streamlit app on Streamlit Community Cloud (ADR-0012)."
        )
    with lane2, st.container(border=True):
        st.markdown("#### Local Full-Stack Lane (Docker Compose)")
        st.markdown(
            "- **PostgreSQL 16 + `dbt-postgres`:** Medallion warehouse (`raw` -> `staging` -> "
            "`intermediate` -> `marts`) in portable ANSI SQL, with schema, freshness, "
            "coherence, and `as_of` leakage tests.\n"
            "- **Prefect 3:** Orchestrates local 15-min freshness demo, daily warehouse build, "
            "and on-demand backfills.\n"
            "- **MLflow + FastAPI:** Local experiment tracking & model registry + Dockerized "
            "`/health`, `/predict`, `/metrics` API.\n"
            "- **Parity guarantee:** `tests/test_live_features.py` verifies that the pandas "
            "cloud issuer matches the Postgres/dbt feature mart feature-for-feature (ADR-0010)."
        )

    with st.expander("Verified data quality findings from the warehouse audit", expanded=False):
        st.markdown(
            "- **Backfill footprint:** `514,212` national 15-min rows (`257,105` with load, "
            "effectively 30-min) and `2,874,480` regional 30-min rows across 12 metropolitan "
            "regions (Corsica is not in regional éCO2mix).\n"
            "- **Hierarchy coherence:** In `cons-def`, regions sum to national (0 MW median gap). "
            "In `tr`, regional sums diverge by 0.04% on average and up to 0.7–2.8% in some slots "
            "— reinforcing the need for WLS reconciliation.\n"
            "- **Real upstream defects caught by dbt:** Île-de-France reported `0 MW` at "
            "`2026-08-23 18:00` Paris in consolidated data, and `2026-01-01 00:00` was empty in "
            "every region. Both are explicitly documented in `known_data_gaps` (ADR-0002).\n"
            "- **Schema drift resilience:** Upstream numeric columns occasionally arrive as text "
            "or with stray `column_NN` fields; `gridcast` coerces measures and evolves Postgres "
            "columns additively without dropping history."
        )

# ===========================================================================
# TAB 3: Modeling Progression & Calibration
# ===========================================================================
with tab_models:
    st.header("Modeling Progression: Baselines -> LightGBM -> WLS -> CQR -> Supply")
    st.markdown(
        "Rather than jumping straight to a black-box deep network, `gridcast` climbs a strict "
        "evidence ladder. Every stage is benchmarked on the same walk-forward backtest "
        "(**Feb 2024 – Nov 2026**, quarterly refits, **honest forecast weather**, 48,849 common "
        "France slots, ADR-0009 & ADR-0010)."
    )

    bt_df = pd.DataFrame(
        [
            {
                "Stage": "Zero-ML Baseline",
                "Model": "Persistence (t - 168h)",
                "France MAE (MW)": "3,092",
                "MAE / RTE": "2.41x",
                "Pinball (MW)": "844",
                "90% Coverage": "82.1%",
                "Key Takeaway": "Same Paris slot last week; misses weather & holidays.",
            },
            {
                "Stage": "Zero-ML Baseline",
                "Model": "Calendar Quantile Band",
                "France MAE (MW)": "2,884",
                "MAE / RTE": "2.25x",
                "Pinball (MW)": "760",
                "90% Coverage": "82.7%",
                "Key Takeaway": "SQL empirical q05/q50/q95 by (month, day_type, slot).",
            },
            {
                "Stage": "Level 1 Statistical",
                "Model": "MSTL (daily 48 + weekly 336) + holidays",
                "France MAE (MW)": "1,455",
                "MAE / RTE": "1.133x",
                "Pinball (MW)": "397.9",
                "90% Coverage": "87.2%",
                "Key Takeaway": "Refit on 8 weeks + 28d relative conformal band (ADR-0007).",
            },
            {
                "Stage": "Operational Benchmark",
                "Model": "RTE day-ahead (prevision_j1)",
                "France MAE (MW)": "1,284",
                "MAE / RTE": "1.000x",
                "Pinball (MW)": "—",
                "90% Coverage": "—",
                "Key Takeaway": "Grid operator's own point forecast (publishes no intervals).",
            },
            {
                "Stage": "Level 2 Quantile ML",
                "Model": "lgbm_global (raw quantiles)",
                "France MAE (MW)": "1,135",
                "MAE / RTE": "0.884x",
                "Pinball (MW)": "310.5",
                "90% Coverage": "75.1%",
                "Key Takeaway": "One global model beats France-only, but raw bands under-cover.",
            },
            {
                "Stage": "Level 2 + Calibration",
                "Model": "lgbm_global_cqr (unreconciled)",
                "France MAE (MW)": "1,135",
                "MAE / RTE": "0.884x",
                "Pinball (MW)": "298.5",
                "90% Coverage": "88.3%",
                "Key Takeaway": "Per-region CQR restores coverage, but regions don't sum to FR.",
            },
            {
                "Stage": "Production Champion",
                "Model": "lgbm_wls_cqr (served live)",
                "France MAE (MW)": "1,115",
                "MAE / RTE": "0.869x",
                "Pinball (MW)": "300.5",
                "90% Coverage": "88.2%",
                "Key Takeaway": (
                    "Coherent (FR = sum of regions), lowest MAE, 87.9–89.1% per region."
                ),
            },
        ]
    )
    st.dataframe(bt_df, hide_index=True, width="stretch")

    p1, p2 = st.columns(2)
    with p1, st.container(border=True):
        st.subheader("Global LightGBM + Scale-Free Target (ADR-0009)")
        st.markdown(
            "- **3 quantile boosters (`q05`, `q50`, `q95`):** 400 rounds, 63 leaves, learning rate "
            "`0.05`, predictions sorted so quantiles never cross.\n"
            "- **Scale-free target:** Regions span 1–12 GW while France reaches 90 GW. Learning "
            "`y / scale` (where `scale` is the mean load over days `D-9..D-2`) lets one global "
            "model share data across all 13 series and beat France-only (1,135 vs 1,156 MW).\n"
            "- **Features (all known at D-1 12:00 Paris):** half-hour, weekday, day-of-year, DST, "
            "public holidays, bridge days (*ponts*), Christmas week, load ratios at 48 h / 168 h / "
            "336 h, plus slot & daily-mean temperature (observed in training, honest forecast when "
            "scoring) and 168 h temperature delta."
        )

    with p2, st.container(border=True):
        st.subheader("WLS Reconciliation + CQR + Online Tracking")
        st.markdown(
            "- **WLS Reconciliation (`models/reconcile.py`):** Projects the 13 medians via "
            "`S P` where `P = (S' W^-1 S)^-1 S' W^-1` using a 56-day rolling window of "
            "out-of-sample error variances (`D-57..D-2`). Chosen over `MinT-shrink` because "
            "WLS achieves 1,115 MW MAE immediately while MinT-shrink needs ~90 days to stabilize "
            "its 13x13 covariance (ADR-0010).\n"
            "- **Asymmetric Relative CQR (`models/conformal.py`):** Widens/narrows each region's "
            "band by the finite-sample 95% quantile of recent relative misses "
            "`s_lo = (q05 - y) / q50` and `s_hi = (y - q95) / q50`, lifting raw coverage from "
            "**75.1% -> 88.2%**.\n"
            "- **Online Quantile Tracking (`η = 0.02`, ADR-0013):** Stateless scale-space ACI "
            "(Angelopoulos et al. 2023): `offset_side(D) = 0.02 * sum(miss_side(k) - 0.05)` for "
            "`k <= D-2`. Lifts coverage to **89.9%** and cuts region-months below 80% coverage "
            "from **14.2% -> 2.4%**."
        )

    st.subheader("Alerting & Nuclear Supply-Stress Detection")
    a1, a2 = st.columns(2)
    with a1, st.container(border=True):
        st.markdown("#### Regional Load & DQ Alerting (ADR-0005, ADR-0011)")
        st.markdown(
            "- **Rule:** Fires when actual `tr` load falls outside the issued 90% band for "
            "**>= 2 consecutive 30-min slots** AND **severity >= 1** (exceedance >= 1 full band "
            "width), with a **2 h cooldown**.\n"
            "- **Why the severity floor matters:** Without it, 2 slots outside a 90% band fired "
            "43.8 times / 30 days on ordinary days. Adding `severity >= 1` cut ordinary-day alerts "
            "to **0.9 / 30 days** (0/5 DST days, 0/29 holidays) while still catching cold onsets.\n"
            "- **Incident grouping & DQ blocking:** Cross-region alerts within `<= 2 h` merge into "
            "one incident (**3.2 incidents / 30 days** on backtest). Flatline or missing-slot DQ "
            "alerts automatically **block** load alerts for the affected window."
        )
    with a2, st.container(border=True):
        st.markdown("#### Weekday Nuclear Supply Detector (ADR-0014)")
        st.markdown(
            "- **Why per-fuel z-scores failed:** Reactor modulation and dispatch move nuclear, "
            "thermal, and hydro as much as strikes (~20 false alarms/year at strike thresholds).\n"
            "- **Shortfall model (`gridcast.supply`):** Models expected nuclear output from "
            "7-day peak availability (online reactors) + residual demand `(consumption - wind - "
            "solar)` + calendar indicators, refit daily on the trailing 28 days.\n"
            "- **Scoring:** 6-hour mean residual divided by `1.4826 x MAD` over 56 days; flags "
            "weekdays with **`z <= -4.5`** (36 h incident window -> **18 days / 12 incidents** "
            "over 2022–2026, ~2.7/year, catching the 2022 stress-corrosion shutdowns and Jan 2023 "
            "national strike)."
        )

    with st.expander("Intellectual honesty: where RTE still beats gridcast (ADR-0009, ADR-0010)"):
        st.markdown(
            "Overall MAE is 13% below RTE largely because `gridcast` excels in **summer** "
            "(735 vs 1,137 MW) and on **public holidays** (1,493 vs 2,023 MW). RTE remains ahead "
            "in **winter** (1,427 vs 1,645 MW), on **bridge days** (1,165 vs 1,658 MW), and during "
            "**Christmas week** (1,836 vs 2,361 MW) — likely due to denser weather stations, "
            "smoothed thermal inertia, and intraday operational information. Those regimes are "
            "the explicit next modeling targets."
        )

# ===========================================================================
# TAB 4: Evaluation, Golden Replays & MLOps Governance
# ===========================================================================
with tab_mlops:
    st.header("Evaluation, Golden Replays & MLOps Governance")

    st.subheader("Metrics: Plain English + Technical Definition")
    metrics_df = pd.DataFrame(
        [
            {
                "Metric": "MAE (MW) & MAPE (%)",
                "Plain English": "Average size of the forecast error (in megawatts or %).",
                "Technical Definition & Target": (
                    "Mean |y - q50| across 30-min slots. Target: beat persistence/calendar "
                    "clearly and stay <= 1.15 x RTE MAE on France (achieved: 0.869x)."
                ),
            },
            {
                "Metric": "Mean Pinball Loss (MW)",
                "Plain English": "Single score balancing accuracy of the median and the 90% band.",
                "Technical Definition & Target": (
                    "Average quantile loss over tau in {0.05, 0.50, 0.95}. Primary selection "
                    "criterion for backtest champions and the live promotion gate (ADR-0010/0015)."
                ),
            },
            {
                "Metric": "90% Empirical Coverage",
                "Plain English": "How often actual demand lands inside the shaded 90% band.",
                "Technical Definition & Target": (
                    "Share of slots with q05 <= y <= q95. Target: 87%–93% (achieved: 88.2% "
                    "backtest CQR, 89.9% with online tracking)."
                ),
            },
            {
                "Metric": "Winkler Interval Score (MW)",
                "Plain English": "Penalizes bands that are either too wide or miss the actual.",
                "Technical Definition & Target": (
                    "(q95 - q05) + (2/alpha) * exceedance for alpha = 0.10. Prevents gaming "
                    "coverage by outputting absurdly wide intervals."
                ),
            },
            {
                "Metric": "Incident Precision & False-Alarm Rate",
                "Plain English": "Share of paged incidents that were real events, not noise.",
                "Technical Definition & Target": (
                    "Human-labelled GitHub Issues (`true_outage`, `weather_regime`, "
                    "`upstream_data_glitch` = true detections; `false_alarm` = noise). "
                    "Target: <= 2 false alarms / 30 days (ADR-0005, ADR-0013)."
                ),
            },
        ]
    )
    st.dataframe(metrics_df, hide_index=True, width="stretch")

    st.subheader("Golden Historical Replays (Tested in CI without Postgres)")
    st.caption(
        "Every CI run replays committed fixtures for the served LightGBM + WLS + CQR pipeline "
        "(ADR-0011) and the nuclear supply detector (ADR-0014) to guard against regressions on "
        "real-world French grid edge cases."
    )
    golden_df = pd.DataFrame(
        [
            {
                "Event": "Storm Ciarán (2023-11-02)",
                "Pipeline & Weather": "Load (oracle weather)",
                "Observed Behavior": "Brittany pages 6 times from 03:30; national band absorbs it.",
                "What It Proves": (
                    "Regional forecasts catch localized outages (~1.2M homes) hidden nationally."
                ),
            },
            {
                "Event": "Cold Onset (2025-11-18)",
                "Pipeline & Weather": "Load (honest forecast)",
                "Observed Behavior": "France (3), Pays de la Loire (5), Brittany (1) alert.",
                "What It Proves": "Alert rule catches sudden thermal demand surges (45 -> 61 GW).",
            },
            {
                "Event": "Cold Snap (2022-12-12)",
                "Pipeline & Weather": "Load (oracle weather)",
                "Observed Behavior": "Zero load alerts (persistent cold already in inputs).",
                "What It Proves": "No false alert storms during sustained winter cold.",
            },
            {
                "Event": "Spring & Autumn DST (2026-03-29, 2025-10-26)",
                "Pipeline & Weather": "Load (honest forecast)",
                "Observed Behavior": "46 / 48 slots, zero crashes, zero load alerts.",
                "What It Proves": "UTC PK + Paris wall-clock alignment eliminates DST spikes.",
            },
            {
                "Event": "Assumption Day (2025-08-15)",
                "Pipeline & Weather": "Load (honest forecast)",
                "Observed Behavior": "Zero load alerts despite annual summer trough.",
                "What It Proves": "Public holiday calendar features prevent false outage pages.",
            },
            {
                "Event": "Synthetic Brittany Flatline (14:00–16:30)",
                "Pipeline & Weather": "Load + DQ replay",
                "Observed Behavior": "DQ alert fires in Brittany only; load alert blocked.",
                "What It Proves": "Frozen upstream telemetry never triggers false load pages.",
            },
            {
                "Event": "Pension-Reform Strike (2023-01-19)",
                "Pipeline & Weather": "Nuclear supply detector",
                "Observed Behavior": "Flags supply shortfall at z = -6.6 (threshold <= -4.5).",
                "What It Proves": "Availability + residual demand isolates strike drops.",
            },
            {
                "Event": "2022 Reactor Shutdowns (2022-03-14)",
                "Pipeline & Weather": "Nuclear supply detector",
                "Observed Behavior": "Flags stress-corrosion shutdowns at z = -7.0.",
                "What It Proves": (
                    "Detects rapid multi-reactor unavailability without weekday noise."
                ),
            },
        ]
    )
    st.dataframe(golden_df, hide_index=True, width="stretch")

    st.subheader("Closed-Loop Governance: Drift, Promotion Gate & Reconciliation")
    g1, g2, g3 = st.columns(3)
    with g1, st.container(border=True):
        st.markdown("#### Drift by Weather Regime")
        st.markdown(
            "- **Weekly (`drift.yml`):** compares exact logged live features (`features/date=D/`) "
            "against seasonal `reference.parquet` (±21 days of day-of-year).\n"
            "- **Regime split (`cold < 10°C` vs `mild`):** Degradation triggers only if "
            "within-regime `live MAPE / ref MAPE > 1.5` (opens `gridcast-drift` issue).\n"
            "- **Covariate drift:** Novelty > 10% outside seasonal 1–99% range is reported "
            "*without* falsely triggering a retrain.\n"
            "- **Why no PSI / Evidently:** PSI rang every week (median 0.44–0.50); Evidently "
            "0.7.23 broke on pandas 3.1.2 and added 79 dependencies (ADR-0015)."
        )
    with g2, st.container(border=True):
        st.markdown("#### Shadow Track & Promotion Gate")
        st.markdown(
            "- **Shadow deployment:** A challenger card committed to `models/challenger/` is "
            "tagged `challenger` and issued daily alongside `production`.\n"
            "- **Automated gate (`gridcast gate`):** Before `promote.yml` can move the "
            "`production` tag, the challenger must achieve:\n"
            "  1. **>= 28 common live days** with complete actuals;\n"
            "  2. **Lower mean pinball loss** (`q05/q50/q95`) than production;\n"
            "  3. **90% coverage inside `[0.87, 0.93]`**.\n"
            "- Backtests alone never auto-promote a model (ADR-0015)."
        )
    with g3, st.container(border=True):
        st.markdown("#### Monthly `tr` vs. `cons-def` Audit")
        st.markdown(
            "- **Weekly check (`reconcile.yml`):** Detects when ODRÉ publishes a newly "
            "consolidated month (~3 months after live collection).\n"
            "- **Three checks per month:**\n"
            "  1. Revision MAE, bias, and % of slots revised (`first tr` & `latest tr` vs "
            "`cons-def`);\n"
            "  2. Forecast MAE & coverage gap on `tr` vs `cons-def`;\n"
            "  3. **Vanished alerts:** load alerts that disappear once actuals consolidate "
            "(candidates for `upstream_data_glitch`, ADR-0016)."
        )

# ===========================================================================
# TAB 5: Architecture Decision Records (ADRs) Digest (0001-0016)
# ===========================================================================
with tab_adrs:
    st.header("Architecture Decision Records (ADRs 0001–0016)")
    st.markdown(
        "Every major architectural trade-off in `gridcast` is documented in an ADR in "
        f"[`docs/adr/`]({REPO}/tree/main/docs/adr). Where live API checks or data contradicted "
        "earlier plans, the ADRs record the evidence and the pivot."
    )

    adr_df = pd.DataFrame(
        [
            {
                "ADR": "0001",
                "Area": "Data & Leakage",
                "Decision Summary": (
                    "Snapshot provisional `tr` data hourly into an append-only revision log "
                    "(hashed changed rows) because ODRÉ overwrites `tr` in place."
                ),
            },
            {
                "ADR": "0002",
                "Area": "Data & Leakage",
                "Decision Summary": (
                    "Day-ahead product at D-1 12:00 Paris, 48 x 30-min slots (q05/q50/q95); "
                    "normalize upstream spring phantom 02:xx rows and autumn missing hour."
                ),
            },
            {
                "ADR": "0003",
                "Area": "Infra & Stack",
                "Decision Summary": (
                    "Postgres 16 + `dbt-postgres` warehouse; Prefect locally; GitHub Actions "
                    "always-on; one shared `gridcast` CLI (`gridcast.jobs`) to prevent drift."
                ),
            },
            {
                "ADR": "0004",
                "Area": "Data & Leakage",
                "Decision Summary": (
                    "Strict D-1 12:00 availability rule (`as_of` macro); two evaluation tracks "
                    "(historical optimistic vs live shadow); `prevision_j1` benchmark-only."
                ),
            },
            {
                "ADR": "0005",
                "Area": "Alerting & QA",
                "Decision Summary": (
                    "Success bar <= 1.15x RTE MAE & 87–93% coverage; load alert requires >= 2 "
                    "slots outside 90% band + `severity >= 1` + 2 h cooldown + DQ blocking."
                ),
            },
            {
                "ADR": "0006",
                "Area": "Infra & Stack",
                "Decision Summary": (
                    "Zero-credit-card hosting: GitHub Actions + Hugging Face Hub archive/model "
                    "repo; AWS Fargate and card-gated VMs dropped."
                ),
            },
            {
                "ADR": "0007",
                "Area": "Modeling",
                "Decision Summary": (
                    "Level 1 MSTL (48/336) + holiday reshaping + 28-day relative conformal bands "
                    "(1,535 MW MAE, 87.6% coverage), model-card promotion, national golden replays."
                ),
            },
            {
                "ADR": "0008",
                "Area": "Data & Leakage",
                "Decision Summary": (
                    "1 Météo-France station/region (pop-weighted FR) for training; Open-Meteo "
                    "Previous Runs (nearest 1d/2d lead to D-1 00 UTC) & live snapshots for serving."
                ),
            },
            {
                "ADR": "0009",
                "Area": "Modeling",
                "Decision Summary": (
                    "Global LightGBM quantile model (`q05/q50/q95`) on scale-free target "
                    "`y / scale` for all 13 series: 0.88x RTE MAE, but raw coverage only 75.1%."
                ),
            },
            {
                "ADR": "0010",
                "Area": "Modeling",
                "Decision Summary": (
                    "Custom NumPy WLS reconciliation (FR = sum of regions, beats short-window "
                    "MinT) + per-region 56d CQR -> 1,115 MW MAE (0.869x RTE), 88.2% coverage."
                ),
            },
            {
                "ADR": "0011",
                "Area": "Alerting & QA",
                "Decision Summary": (
                    "Hourly `gridcast alert` across 13 series grouped into cross-region incidents "
                    "(<= 2 h -> 3.2/30d); LightGBM golden replays incl. Storm Ciarán."
                ),
            },
            {
                "ADR": "0012",
                "Area": "Hosting & UX",
                "Decision Summary": (
                    "Public dashboard split after HF Docker Space went paid: hourly static HTML "
                    "on free HF Space + interactive Live/Backtest app on Streamlit Community Cloud."
                ),
            },
            {
                "ADR": "0013",
                "Area": "Alerting & QA",
                "Decision Summary": (
                    "One idempotent GitHub Issue per incident with human verdict labels synced "
                    "to Hub; stateless online quantile tracking (`eta = 0.02`) -> 89.9% coverage."
                ),
            },
            {
                "ADR": "0014",
                "Area": "Alerting & QA",
                "Decision Summary": (
                    "Weekday nuclear shortfall model (availability + residual demand, `z <= -4.5`) "
                    "replaces noisy per-fuel z-scores; flags 2022 outages & 2023 strike (~2.7/yr)."
                ),
            },
            {
                "ADR": "0015",
                "Area": "MLOps & Gov",
                "Decision Summary": (
                    "Weekly drift split by weather regime (cold/mild) & season (Evidently & PSI "
                    "dropped); challenger shadow track + 28-day live promotion gate."
                ),
            },
            {
                "ADR": "0016",
                "Area": "MLOps & Gov",
                "Decision Summary": (
                    "Monthly reconciliation of provisional `tr` vs consolidated `cons-def`: "
                    "measures revision MAE/bias, score gaps, and alerts that vanish."
                ),
            },
        ]
    )
    st.dataframe(adr_df, hide_index=True, width="stretch")

    with st.expander("Pragmatic engineering pivots worth highlighting in reviews"):
        st.markdown(
            "- **Evidence over initial plan:** Four original library choices (`Apache Airflow`, "
            "`MAPIE`, `hierarchicalforecast` MinT-shrink, `Evidently`) and one alert threshold "
            "were replaced or amended after live API audits, pandas 3.1.2 compatibility checks, "
            "or backtest measurements proved simpler, tested alternatives performed better.\n"
            "- **30-line NumPy over heavy wrappers:** Implementing rolling WLS reconciliation and "
            "asymmetric CQR directly avoided in-sample refit requirements and date-window gaps "
            "while keeping the inference dependency footprint minimal.\n"
            "- **Resilience to free-tier changes:** When Hugging Face moved Docker Spaces to paid "
            "tiers (`402 Payment Required`), ADR-0012 adapted the same `gridcast.dashboard` data "
            "layer to publish both an hourly static HTML Space and a Streamlit Community Cloud app."
        )

st.divider()
st.caption(
    "Data: RTE éCO2mix via ODRÉ (Licence Ouverte / Etalab 2.0); weather observations: "
    "Météo-France (Etalab 2.0); weather forecasts: [Open-Meteo](https://open-meteo.com/) "
    "(CC BY 4.0, non-commercial). Not affiliated with RTE."
)
