"""State of the Art & References page: research positioning, trade-offs, and bibliography."""

from __future__ import annotations

import pandas as pd
import streamlit as st

st.title("State of the Art & References")
st.caption(
    "How gridcast fits into modern energy forecasting and MLOps research — written for both "
    "hiring managers evaluating engineering judgment and ML practitioners auditing the stack."
)

# ---------------------------------------------------------------------------
# 1. Plain-English Context
# ---------------------------------------------------------------------------
st.header("1. Why we chose this stack & what the research says")

st.info(
    "**The short version:** On structured, tabular electricity-load data — where weather, "
    "holidays, and weekly routines drive demand — **gradient-boosted quantile trees (LightGBM)** "
    "paired with **distribution-free conformal calibration**, **WLS regional reconciliation**, and "
    "**point-in-time data versioning** outperform hype-driven black-box deep learning on speed, "
    "reliability, and operational ROI. Every component runs on CPU at **$0/month** with 100% "
    "open data and OSI-licensed open-source software."
)

c1, c2, c3, c4 = st.columns(4)
c1.metric(
    "France MAE vs. RTE",
    "0.87x",
    help=(
        "1,115 MW vs. RTE day-ahead 1,284 MW over 48,849 common slots "
        "(Feb 2024 – Nov 2026, honest forecast weather; ADR-0010)."
    ),
)
c2.metric(
    "Online 90% Coverage",
    "89.9%",
    help=(
        "Target is 87–93% for the nominal 90% band (q05–q95). Online quantile tracking "
        "(step eta = 0.02) brings overall coverage to 89.9% (ADR-0013)."
    ),
)
c3.metric(
    "Region-Months < 80%",
    "2.4%",
    delta="-11.8 pp vs. frozen CQR",
    delta_color="inverse",
    help=(
        "Frozen conformal corrections leave 14.2% of region-months below 80% coverage; "
        "online band tracking cuts that to 2.4% (ADR-0013)."
    ),
)
c4.metric(
    "Cloud & API Spend",
    "$0 / mo",
    help=(
        "100% open data (ODRE, Meteo-France, Open-Meteo) + GitHub Actions + Hugging Face "
        "Hub/Static Space + Streamlit Community Cloud (ADR-0006, ADR-0012)."
    ),
)

st.markdown(
    """
A common failure mode in applied ML is reaching for a heavy deep-learning model before
solving the real operational problems: **data revisions**, **weather forecast leakage**,
**uncalibrated intervals**, and **silent drift**. In French grid operations, winter electric
heating creates a steep **~2.4 GW per °C** temperature gradient, while real-time telemetry
(`eco2mix-*-tr`) is overwritten in place and only consolidated ~3 months later.

Across forecasting competitions and production MLOps literature, the winning recipe is
disciplined progression: establish leakage-free baselines first, use fast tabular models with
honest exogenous covariates, calibrate uncertainty explicitly, and enforce strict training-serving
parity. Deep neural architectures (`N-HiTS`, `TFT`) are treated as optional benchmarks that must
earn their compute cost by beating `LightGBM + WLS + CQR` on out-of-time pinball loss.
"""
)

st.subheader("Complexity vs. Operational ROI")
roi_df = pd.DataFrame(
    [
        {
            "Approach": "Zero-ML Baselines (t-168h lag, calendar band, RTE prevision_j1)",
            "Compute & Data": "Minimal (CPU, SQL-only)",
            "Interpretability": "High",
            "gridcast Role": "Mandatory L1 Benchmark (persistence: 3,092 MW / 2.41x RTE)",
            "Key Limitation": (
                "Cannot adapt to sudden temperature swings or calibrate multi-quantile bands."
            ),
        },
        {
            "Approach": "Classical Statistical (MSTL / AutoETS via statsforecast)",
            "Compute & Data": "Low (CPU, seconds)",
            "Interpretability": "High",
            "gridcast Role": "L1 Baseline & Live Reference (1,455 MW / 1.13x RTE)",
            "Key Limitation": (
                "Univariate formulations miss nonlinear French electric-heating thermosensitivity."
            ),
        },
        {
            "Approach": "Tabular Quantile + Reconciliation + Conformal (LightGBM + WLS + CQR/ACI)",
            "Compute & Data": "Low-Moderate (CPU, ~3 min fit)",
            "Interpretability": "High (feature importance + pinball)",
            "gridcast Role": "Production Core (1,115 MW / 0.87x RTE, 88.2–89.9% coverage)",
            "Key Limitation": (
                "Requires clean lag/calendar/weather engineering and vintage-safe dbt joins."
            ),
        },
        {
            "Approach": "Deep Learning SOTA (N-HiTS / Temporal Fusion Transformers)",
            "Compute & Data": "High (GPU preferred)",
            "Interpretability": "Low-Moderate",
            "gridcast Role": "Optional L2/L3 Challenger Benchmark",
            "Key Limitation": (
                "Higher retraining cost and operational complexity; justified only if it beats "
                "LightGBM + WLS on out-of-time pinball loss."
            ),
        },
    ]
)
st.dataframe(roi_df, hide_index=True, width="stretch")

# ---------------------------------------------------------------------------
# 2. Four-Pillar SOTA Landscape
# ---------------------------------------------------------------------------
st.header("2. Four-Pillar SOTA Landscape")
st.caption(
    "Explore the four research and engineering pillars that shaped gridcast's architecture."
)

tab1, tab2, tab3, tab4 = st.tabs(
    [
        "1. Load Forecasting & Evaluation",
        "2. Tabular ML & Conformal Uncertainty",
        "3. Operational MLOps & Revisions",
        "4. Open-Source Stack & Trade-offs",
    ]
)

with tab1:
    st.subheader("Foundational Load Forecasting & Probabilistic Evaluation")
    st.markdown(
        """
**Why it matters (plain English):** Electricity demand does not follow a single smooth curve —
it stacks daily routines, weekday/weekend habits, annual seasons, public holidays, Daylight
Saving Time (23h spring / 25h autumn), and sharp winter heating spikes. Grid operators cannot
plan reserves around a single "best guess" number; they need trustworthy **probability ranges**
and regional forecasts that actually add up to the national total.

#### Key Research Principles
- **Multi-Seasonal Decomposition (`MSTL`, `AutoETS`):** As codified in Hyndman & Athanasopoulos
  (*Forecasting: Principles and Practice, 3rd ed.*, FPP3), separating intraday, weekly, and
  annual cycles establishes a transparent, fast statistical floor before adding ML complexity.
- **Probabilistic Scoring Rules (FPP3 Ch. 5 & energy forecasting competition lessons):**
  Point metrics like MAE and MAPE hide tail risk. Operational forecasting is evaluated with
  proper probabilistic metrics:
  - **Pinball Loss** across quantiles (`q05`, `q50`, `q95`) — rewards both sharp and
    well-centered distributions.
  - **Empirical Coverage** — checks whether actual demand falls inside the nominal `90%`
    (`q05–q95`) band `87%–93%` of the time.
  - **Winkler Interval Score** — combines interval width with a penalty for every miss outside
    the band, preventing trivially wide intervals from gaming coverage.
- **Hierarchical Reconciliation (`Bottom-Up`, `WLS`, `MinT`):** Olivares et al. (2022) and FPP3
  Ch. 11 formalize coherent forecasting so that the 12 metropolitan regions sum exactly to the
  national France total via projection `S P` (where `P = (S' W^-1 S)^-1 S' W^-1`).

#### How `gridcast` Applies It (ADR-0007, ADR-0010)
- **Mandatory Baselines First:** Every model is benchmarked against `t - 168h` persistence
  (`3,092 MW` MAE), a calendar quantile band (`2,884 MW`), Level 1 `MSTL + holidays`
  (`1,455 MW`), and RTE's own day-ahead `prevision_j1` (`1,284 MW`).
- **Empirical `WLS` vs. `MinT-shrink` Test:** On 1,018 scored backtest days, diagonal
  error-variance **WLS** (`1,115 MW` MAE) beat **MinT-shrink** on 28-day windows (`1,130 MW`)
  and matched 91-day MinT-shrink (`1,118 MW`) without covariance-estimation instability.
  Actuals are coherent (median regional-to-national gap of `0 MW`), and WLS preserves exact
  additivity every day.
"""
    )

with tab2:
    st.subheader("Modern Tabular Forecasting & Conformal Uncertainty")
    st.markdown(
        """
**Why it matters (plain English):** Tree-based gradient boosting (`LightGBM`) excels at tabular
grid forecasting because it learns nonlinear interactions — like a cold Tuesday morning in
Île-de-France versus a mild August holiday — in minutes on a standard CPU. However, raw ML
quantile predictions are notoriously **overconfident**: they promise 90% coverage while only
capturing ~75% of real outcomes. Conformal calibration fixes that mathematically without
assuming bell-curve errors.

#### Key Research Principles
- **Global Pooled Tabular Quantile Regression (`LightGBM`):** Training one model across all 13
  series on a scale-free target (`y / scale`, where `scale` is the rolling D-9..D-2 mean load)
  lets small regions (1–12 GW) and France (up to 90 GW) share weather and calendar signal.
  In `gridcast`, the pooled model beats a France-only model (`1,135 MW` vs. `1,156 MW`) and
  beats RTE overall (`0.87x RTE` after WLS reconciliation; ADR-0009, ADR-0010).
- **Conformalized Quantile Regression (CQR):** Raw LightGBM `q05/q95` intervals cover only
  **75.1%** of France's slots out of sample. Per-region rolling split CQR adjusts each side
  using finite-sample quantiles of recent out-of-sample misses (`D-1-56 .. D-2`, strictly
  excluding `D-1` whose actuals are incomplete at noon), lifting France coverage to **88.2%**
  and every region into **87.9%–89.1%**.
- **Online Adaptive Conformal Inference (ACI) Under Distribution Shift:** Gibbs & Candès (2021)
  show how to maintain distribution-free coverage when data are non-exchangeable (cold snaps,
  energy-sobriety shifts, holiday weeks). `gridcast` implements the scale-space quantile
  tracking form (`offset_side(D) = eta * sum(miss_side(k) - 0.05)` with `eta = 0.02`, lag
  `D-2`), cutting under-covered region-months (`< 80%`) from **14.2%** (frozen CQR) to
  **2.4%** while keeping Winkler score (`6,773 MW`) below daily-rolled CQR (`6,797 MW`)
  (ADR-0013).
- **Where Deep Learning SOTA Fits (`N-HiTS`, `TFT`):** Challu et al. (2022) and Lim et al.
  (2021) represent strong multi-horizon neural architectures with known future covariates.
  Under zero-cost CPU constraints, they remain Level 2/3 challenger benchmarks rather than the
  default engine.
"""
    )

with tab3:
    st.subheader("Operational MLOps & Data-Revision Engineering")
    st.markdown(
        """
**Why it matters (plain English):** Most forecasting demos fail in production not because of
the algorithm, but because of **silent data leakage**. In France, RTE's real-time feed
(`eco2mix-*-tr`) overwrites rows in place and is replaced ~3 months later by consolidated data
(`cons-def`). If you backtest on consolidated history or realized weather, your offline metrics
look artificially strong and collapse live.

#### Key Engineering Principles
- **Point-in-Time (`as_of`) Vintages & Delayed Reconciliation:** `gridcast collect` runs hourly
  on GitHub Actions (1 filtered `/exports/parquet` call per dataset = ~744 of the 50,000
  monthly ODRÉ calls), hashing rows and appending only changes stamped with `ingested_at_utc`.
  The dbt macro `as_of(relation, t0)` reconstructs the exact state known at forecast time `t0`,
  and a weekly reconciliation job compares live `tr` scores and alerts against newly published
  `cons-def` truth ~3 months later (ADR-0001, ADR-0016).
- **Medallion Warehouse & Training-Serving Parity:** Following dbt Labs' `staging` →
  `intermediate` → `marts` standard and Google's *Rules of Machine Learning*, all features are
  defined once in ANSI SQL (`PostgreSQL`) with canonical UTC keys (`ts_utc`) projected to
  `Europe/Paris` so 23h/25h DST days never collide. Automated warehouse tests
  (`tests/test_live_features.py`) verify feature-for-feature parity between live Hub feature
  rebuilds and the dbt feature mart across winter weekdays, autumn DST, and July 14.
- **Drift-by-Regime Monitoring (ADR-0015):** Inspired by Evidently AI's separation of covariate
  shift from target degradation, `gridcast drift` evaluates live inputs and errors against
  same-season backtest reference windows (`±21 days`) split by weather regime (cold `< 10 °C`
  daily mean vs. mild). A cold snap triggers a **covariate novelty** notice rather than a false
  retraining alarm; retraining is recommended only when within-regime `live MAPE / reference
  MAPE > 1.5`.
- **Shadow Track, Promotion Gates & Human-in-the-Loop Verdicts:** Challenger model cards run in
  shadow alongside production; `gridcast gate` blocks promotion unless the challenger has
  **>= 28 common live days**, lower mean pinball loss (`q05/q50/q95`), and `87%–93%` coverage
  (ADR-0015). Every alert incident opens one idempotent GitHub Issue labelled by a human
  (`true_outage`, `weather_regime`, `upstream_data_glitch`, `false_alarm`) to measure real
  precision against the `<= 2` false alarms / 30 days bar (ADR-0013).
"""
    )

with tab4:
    st.subheader("Open-Source Ecosystem & Tooling Trade-offs")
    st.markdown(
        """
**Why it matters (plain English):** Good MLOps engineering is as much about **what you choose
not to adopt** as what you install. Every tool in `gridcast` is OSI-licensed and zero-cost,
and several planned libraries were intentionally replaced when real tests revealed friction or
bloat.
"""
    )
    stack_df = pd.DataFrame(
        [
            {
                "Layer": "Warehouse & Transforms",
                "Selected in gridcast": "PostgreSQL 16 + dbt-core (ANSI SQL)",
                "License": "PostgreSQL / Apache-2.0",
                "Trade-off & Rejected Alternatives": (
                    "Concurrent ingestion + serving writes, 1:1 portable to Snowflake. "
                    "DuckDB (MIT) kept for ad-hoc local analysis only due to single-writer lock "
                    "(ADR-0003)."
                ),
            },
            {
                "Layer": "Orchestration",
                "Selected in gridcast": "Prefect (local) + GitHub Actions (always-on)",
                "License": "Apache-2.0",
                "Trade-off & Rejected Alternatives": (
                    "Both wrap one shared `gridcast` CLI so orchestrators cannot drift. "
                    "Apache Airflow avoided for always-on hosting because a 6–8 GB VM requires a "
                    "credit card (ADR-0003, ADR-0006)."
                ),
            },
            {
                "Layer": "Statistical Baselines",
                "Selected in gridcast": "Nixtla/statsforecast (MSTL, AutoETS)",
                "License": "Apache-2.0",
                "Trade-off & Rejected Alternatives": (
                    "Fast CPU multi-seasonal benchmarks. Explicitly rejects LEGACY_UNMAINTAINED "
                    "`linkedin/luminol` and `facebookresearch/Kats`."
                ),
            },
            {
                "Layer": "Core Forecasting Model",
                "Selected in gridcast": "microsoft/LightGBM (q05, q50, q95)",
                "License": "MIT",
                "Trade-off & Rejected Alternatives": (
                    "~3-min CPU global fit across 13 series with strong weather/calendar "
                    "interactions; beats GPU-heavy deep models on operational ROI."
                ),
            },
            {
                "Layer": "Reconciliation & Conformal",
                "Selected in gridcast": "Custom NumPy WLS + Rolling CQR + Online ACI",
                "License": "BSD-3-Clause (NumPy)",
                "Trade-off & Rejected Alternatives": (
                    "~30 lines each, fully unit-tested. Replaced planned `MAPIE` (no "
                    "rolling-by-date calibration) and `hierarchicalforecast` (required in-sample "
                    "fits unavailable in quarterly-refit backtests; ADR-0010)."
                ),
            },
            {
                "Layer": "Drift Monitoring",
                "Selected in gridcast": "Custom regime-split drift monitor (~150 lines)",
                "License": "MIT (repo code)",
                "Trade-off & Rejected Alternatives": (
                    "Splits cold vs. mild regimes against same-season reference. Replaced planned "
                    "`evidently 0.7.23`, which failed to import on pandas 3.1.2 and added 79 "
                    "packages without regime splits (ADR-0015)."
                ),
            },
            {
                "Layer": "Tracking, Serving & UI",
                "Selected in gridcast": "MLflow + FastAPI + Streamlit / Altair / Plotly",
                "License": "Apache-2.0 / MIT / BSD-3-Clause",
                "Trade-off & Rejected Alternatives": (
                    "Zero-cost hosting via Hugging Face Dataset/Model Hub, hourly Static Space, "
                    "and Streamlit Community Cloud; avoids AWS and paid Docker Spaces "
                    "(ADR-0006, ADR-0012)."
                ),
            },
        ]
    )
    st.dataframe(stack_df, hide_index=True, width="stretch")

    st.warning(
        "**Legacy Watchlist Deliberately Avoided:** Both `linkedin/luminol` (Apache-2.0) and "
        "`facebookresearch/Kats` (MIT) are flagged in `docs/research/sota-review.md` as "
        "`LEGACY_UNMAINTAINED` and were excluded from the stack in favor of actively maintained "
        "libraries (`statsforecast`, `LightGBM`) and lean, tested NumPy calibration."
    )

# ---------------------------------------------------------------------------
# 3. Comparison Table
# ---------------------------------------------------------------------------
st.header("3. How gridcast compares: Portfolio vs. gridcast vs. Utility-Grade")
st.caption(
    "A candid positioning of what elevates gridcast beyond a notebook demo — and where a "
    "national transmission system operator (TSO) like RTE still operates at a different scale."
)

compare_df = pd.DataFrame(
    [
        {
            "Dimension": "Data Ingestion & Revisions",
            "Typical Portfolio Project": "Static CSV download; silent revision leakage.",
            "gridcast (This Project)": (
                "Hourly append-only revision log (`as_of` dbt macro) + weekly `tr` vs. "
                "`cons-def` delayed reconciliation."
            ),
            "Utility-Grade TSO System (e.g., RTE)": (
                "Real-time SCADA / historian telemetry with sub-minute metering and contractual "
                "SLAs."
            ),
        },
        {
            "Dimension": "Weather Covariates",
            "Typical Portfolio Project": (
                "Realized historical weather used at test time (look-ahead leakage)."
            ),
            "gridcast (This Project)": (
                "Honest 1-day-lead Open-Meteo Previous Runs + live weather snapshots stamped "
                "at or before D-1 12:00 Paris."
            ),
            "Utility-Grade TSO System (e.g., RTE)": (
                "Multi-station proprietary NWP ensembles (e.g., ECMWF / AROME) updated "
                "intraday."
            ),
        },
        {
            "Dimension": "Forecasting & Uncertainty",
            "Typical Portfolio Project": (
                "Single point forecast (e.g., national total only) with uncalibrated or no "
                "bands."
            ),
            "gridcast (This Project)": (
                "Global LightGBM quantiles across France + 12 regions, WLS reconciliation, "
                "per-region CQR, and online ACI band tracking."
            ),
            "Utility-Grade TSO System (e.g., RTE)": (
                "Multi-model operational ensembles, intraday re-forecasting, and dedicated "
                "holiday/special-event desks."
            ),
        },
        {
            "Dimension": "Evaluation & Stress Tests",
            "Typical Portfolio Project": "Single train/test split; MAE/RMSE reported once.",
            "gridcast (This Project)": (
                "1,000+ day rolling out-of-time backtest vs. RTE `prevision_j1`, pinball & "
                "Winkler scores, plus 7 Golden Reference Event replays in CI."
            ),
            "Utility-Grade TSO System (e.g., RTE)": (
                "Continuous regulatory audits, reserve-sizing stress tests, and multi-year "
                "adequacy studies."
            ),
        },
        {
            "Dimension": "Monitoring & Governance",
            "Typical Portfolio Project": "None; model is never re-checked after notebook run.",
            "gridcast (This Project)": (
                "Season/regime-split drift reports, GitHub Issue human-in-the-loop alert "
                "verdicts, and a 28-day live shadow promotion gate."
            ),
            "Utility-Grade TSO System (e.g., RTE)": (
                "24/7 control-room NOC/SOC paging, redundant failover clusters, and formal "
                "change-control boards."
            ),
        },
        {
            "Dimension": "Operating Cost & Reproducibility",
            "Typical Portfolio Project": "Local laptop notebook; often breaks on fresh clone.",
            "gridcast (This Project)": (
                "$0/month always-on automation (GitHub Actions + HF Hub + Streamlit Cloud) + "
                "one-command local Docker stack."
            ),
            "Utility-Grade TSO System (e.g., RTE)": (
                "Dedicated on-premise / sovereign cloud infrastructure with enterprise "
                "licensing."
            ),
        },
    ]
)
st.dataframe(compare_df, hide_index=True, width="stretch")

# ---------------------------------------------------------------------------
# 4. Annotated Open-Access Bibliography
# ---------------------------------------------------------------------------
st.header("4. Annotated Open-Access Bibliography")
st.caption(
    "Every paper, textbook, guide, data portal, and library linked below is 100% open-access "
    "or OSI-licensed open-source — verified against docs/research/sota-review.md and "
    "docs/project-brief.md."
)

def _render_refs(items: list[tuple[str, str, str]]) -> None:
    """Render clickable open-access references as a clean bulleted list."""
    lines = [f"- [{label}]({url}) — {takeaway}" for label, url, takeaway in items]
    st.markdown("\n".join(lines))


col_left, col_right = st.columns(2)

with col_left:
    st.subheader("Open-Access Papers & Textbooks")
    _render_refs(
        [
            (
                "**Forecasting: Principles and Practice (3rd ed., FPP3)**",
                "https://otexts.com/fpp3/",
                "Hyndman & Athanasopoulos (`OPEN_ACCESS`): Canonical open textbook for "
                "multi-seasonal decomposition (MSTL), hierarchical reconciliation (Ch. 11), "
                "and probabilistic interval scoring (Ch. 5).",
            ),
            (
                "**Adaptive Conformal Inference Under Distribution Shift**",
                "https://arxiv.org/abs/2106.00170",
                "Gibbs & Candès (2021) (`OPEN_ACCESS`): Distribution-free online calibration "
                "of prediction intervals under non-exchangeable grid regime shifts (cold snaps, "
                "sobriety shifts).",
            ),
            (
                "**HierarchicalForecast: A Reference Framework for Hierarchical Forecasting**",
                "https://arxiv.org/abs/2207.03517",
                "Olivares et al. (2022) (`OPEN_ACCESS`): Coherent bottom-up and MinT "
                "trace-minimization reconciliation ensuring 12 regional load forecasts sum to "
                "the national total.",
            ),
            (
                "**N-HiTS: Neural Hierarchical Interpolation for Time Series Forecasting**",
                "https://arxiv.org/abs/2201.12886",
                "Challu et al. (2022) (`OPEN_ACCESS`): Fast multi-rate hierarchical neural "
                "forecaster serving as a Level 2/3 deep-learning benchmark against tabular and "
                "statistical baselines.",
            ),
            (
                "**Temporal Fusion Transformers for Interpretable Multi-horizon Time Series "
                "Forecasting**",
                "https://arxiv.org/abs/1912.09363",
                "Lim et al. (2021) (`OPEN_ACCESS`): Attention-based quantile forecasting "
                "architecture handling known future covariates (calendar, weather forecasts) "
                "with variable importance.",
            ),
        ]
    )

    st.subheader("Production Engineering Guides")
    _render_refs(
        [
            (
                "**How We Structure Our dbt Projects**",
                "https://docs.getdbt.com/best-practices/how-we-structure/1-guide-overview",
                "dbt Labs (`OPEN_ACCESS`): Warehouse modeling standard separating `staging`, "
                "`intermediate`, and `marts` layers with automated SQL schema and freshness "
                "tests.",
            ),
            (
                "**Rules of Machine Learning: Best Practices for ML Engineering**",
                "https://developers.google.com/machine-learning/guides/rules-of-ml",
                "Google (`OPEN_ACCESS`): Operational discipline for shipping simple baselines "
                "first, preventing training-serving skew, and measuring live prediction "
                "quality.",
            ),
            (
                "**Evidently AI ML Monitoring & Drift Guide**",
                "https://docs.evidentlyai.com/",
                "Evidently AI (`OPEN_ACCESS`): Practical separation of input covariate drift "
                "(weather extremes) from target/residual degradation in production monitoring.",
            ),
        ]
    )

with col_right:
    st.subheader("Official Open Data Portals & APIs")
    _render_refs(
        [
            (
                "**ODRÉ National Real-Time (`eco2mix-national-tr`)**",
                "https://opendata.reseaux-energies.fr/explore/dataset/eco2mix-national-tr/",
                "15-minute national consumption, generation mix, CO2 intensity, and RTE "
                "forecasts (`Etalab Open Licence 2.0`, keyless).",
            ),
            (
                "**ODRÉ National Consolidated (`eco2mix-national-cons-def`)**",
                "https://opendata.reseaux-energies.fr/explore/dataset/eco2mix-national-cons-def/",
                "Consolidated and definitive historical national series since 2012, bulk "
                "Parquet export (`Etalab Open Licence 2.0`).",
            ),
            (
                "**ODRÉ Regional Real-Time (`eco2mix-regional-tr`)**",
                "https://opendata.reseaux-energies.fr/explore/dataset/eco2mix-regional-tr/",
                "Hourly/15-minute regional telemetry across 12 metropolitan regions "
                "(`Etalab Open Licence 2.0`).",
            ),
            (
                "**Opendatasoft Explore API v2.1 Documentation**",
                "https://help.opendatasoft.com/apis/ods-explore-v2/",
                "Official `/records` and bulk `/exports/parquet` API specification used to "
                "stay within the 50,000 calls/month per-dataset quota.",
            ),
            (
                "**Météo-France Hourly Climatological Observations (`data.gouv.fr`)**",
                "https://www.data.gouv.fr/datasets/donnees-climatologiques-de-base-horaires/",
                "Department-level hourly weather archives updated daily "
                "(`Etalab Open Licence 2.0`, keyless `.csv.gz`).",
            ),
            (
                "**Open-Meteo Weather Forecast API**",
                "https://open-meteo.com/",
                "Archived 1- and 2-day-lead weather forecasts (Previous Runs) and live "
                "forecast snapshots for honest evaluation and serving (`CC BY 4.0`, free "
                "non-commercial tier).",
            ),
            (
                "**French Public Holidays API (`calendrier.api.gouv.fr`)**",
                "https://calendrier.api.gouv.fr/jours-feries/metropole.json",
                "Official statutory holidays for metropolitan France "
                "(`Etalab Open Licence 2.0`, keyless).",
            ),
        ]
    )

with st.expander("Active OSI Open-Source Repositories & Legacy Watchlist", expanded=True):
    oss_col, legacy_col = st.columns([2, 1])
    with oss_col:
        st.markdown("**Active OSI Open-Source Libraries**")
        st.markdown(
            """
- [`microsoft/LightGBM`](https://github.com/microsoft/LightGBM) (`MIT`) — Fast tabular
  quantile regression incorporating temperature lags and calendar features.
- [`Nixtla/statsforecast`](https://github.com/Nixtla/statsforecast) (`Apache-2.0`) —
  High-throughput statistical baselines (`SeasonalNaive`, `MSTL`, `AutoETS`) for Level 1.
- [`Nixtla/hierarchicalforecast`](https://github.com/Nixtla/hierarchicalforecast) (`MIT`) —
  Reference framework for coherent regional-to-national reconciliation (`BottomUp`, `MinTrace`).
- [`scikit-learn-contrib/MAPIE`](https://github.com/scikit-learn-contrib/MAPIE)
  (`BSD-3-Clause`) — Conformal prediction intervals (`EnbPI`, `ACI`) with distribution-free
  coverage guarantees.
- [`dbt-labs/dbt-core`](https://github.com/dbt-labs/dbt-core) (`Apache-2.0`) — SQL-first
  warehouse transformations, lineage documentation, and data-quality assertions.
- [`postgres/postgres`](https://github.com/postgres/postgres) (`PostgreSQL`) &
  [`duckdb/duckdb`](https://github.com/duckdb/duckdb) (`MIT`) — Zero-cost local OLTP/OLAP
  engines using ANSI SQL portable 1:1 to cloud warehouses.
- [`apache/airflow`](https://github.com/apache/airflow) (`Apache-2.0`) — Industry-standard
  DAG orchestration reference (replaced locally by Prefect + GitHub Actions for $0 hosting).
- [`mlflow/mlflow`](https://github.com/mlflow/mlflow) (`Apache-2.0`) — Reproducible
  experiment tracking, artifact logging, and model registry promotion.
- [`fastapi/fastapi`](https://github.com/fastapi/fastapi) (`MIT`) — Typed, containerized REST
  inference API (`/health`, `/predict`, `/metrics`) with Pydantic validation.
- [`evidentlyai/evidently`](https://github.com/evidentlyai/evidently) (`Apache-2.0`) —
  Reference drift, residual, and data-quality reporting library.
- [`streamlit/streamlit`](https://github.com/streamlit/streamlit) (`Apache-2.0`) &
  [`plotly/plotly.py`](https://github.com/plotly/plotly.py) (`MIT`) — Interactive decision
  dashboards for forecasts, calibrated bands, and anomaly logs.
"""
        )
    with legacy_col:
        st.markdown("**Legacy Watchlist (Avoided)**")
        st.markdown(
            """
- [`linkedin/luminol`](https://github.com/linkedin/luminol) (`Apache-2.0`,
  `LEGACY_UNMAINTAINED`) — Flagged unmaintained anomaly library; avoided in favor of
  calibrated quantile bands and `statsforecast`.
- [`facebookresearch/Kats`](https://github.com/facebookresearch/Kats) (`MIT`,
  `LEGACY_UNMAINTAINED`) — Flagged unmaintained time-series toolkit; avoided in favor of
  `statsforecast` + `LightGBM` + conformal calibration.
"""
        )

st.divider()
st.caption(
    "Offline reference view — no external network requests required. "
    "Data: RTE éCO2mix via ODRÉ (Licence Ouverte / Etalab 2.0); weather: Météo-France "
    "(Etalab 2.0) and Open-Meteo (CC BY 4.0). Code: MIT. Not affiliated with RTE."
)
