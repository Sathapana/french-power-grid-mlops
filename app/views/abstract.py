"""Abstract & Overview landing page: 60-second executive summary for gridcast."""

from __future__ import annotations

import streamlit as st

REPO_URL = "https://github.com/Sathapana/french-power-grid-mlops"
STATIC_SPACE_URL = "https://sathapanac-gridcast.static.hf.space"


def _safe_page_link(path: str, label: str, icon: str | None = None) -> None:
    """Render a Streamlit page link when inside st.navigation, or fall back cleanly."""
    try:
        st.page_link(path, label=label, icon=icon)
    except Exception:  # noqa: BLE001 - allows running this view standalone in tests
        st.caption(f"Open **{label}** from the left sidebar.")


# --- 1. Hero banner & plain-English pitch ------------------------------------
st.title("gridcast: French Power Grid Forecast & Anomaly Service")
st.caption(
    "An end-to-end, zero-cost production MLOps system forecasting France's national and "
    "regional electricity demand a day ahead at 30-minute resolution — and flagging grid "
    "anomalies and nuclear supply shortfalls automatically."
)

st.info(
    "**In 60 seconds:** Every day at **12:00 Paris time**, `gridcast` predicts how much "
    "electricity France and each of its **12 metropolitan regions** will consume tomorrow in "
    "every half-hour slot (48 slots/day), together with a calibrated **90% uncertainty band**. "
    "Every hour, it ingests live grid telemetry from France's grid operator (RTE), checks "
    "whether real demand or nuclear output has gone off-script, and publishes live results — "
    "all on **100% open data** and **free-tier open-source infrastructure**."
)

m1, m2, m3, m4 = st.columns(4)
m1.metric(
    "National Forecast Error (MAE)",
    "1,115 MW",
    "0.87x RTE day-ahead (1,284 MW)",
    delta_color="inverse",
    help=(
        "Mean Absolute Error for France on the 2024-02 to 2026-11 walk-forward backtest "
        "(1,018 scored days, honest 1-day-lead weather forecasts). Lower is better; "
        "RTE's own day-ahead forecast averages 1,284 MW."
    ),
)
m2.metric(
    "90% Band Coverage",
    "88.2%",
    "Target: 87-93% (regions: 88-89%)",
    delta_color="off",
    help=(
        "Share of actual 30-minute demand values falling inside the model's 90% prediction "
        "interval (q05 to q95). Every region sits between 87.9% and 89.1%."
    ),
)
m3.metric(
    "Grid Coverage",
    "13 series",
    "France + 12 regions, 30-min grain",
    delta_color="off",
    help=(
        "12 metropolitan French regions plus the national aggregate, reconciled so the "
        "regional median forecasts always sum exactly to France."
    ),
)
m4.metric(
    "Operating Cost",
    "$0 / month",
    "Zero credit cards, 100% OSS",
    delta_color="off",
    help=(
        "Runs on GitHub Actions, Hugging Face Hub, a free static HF Space, and Streamlit "
        "Community Cloud using Etalab 2.0 and CC BY 4.0 open data."
    ),
)

st.divider()

# --- 2. Why this matters (non-technical framing) -----------------------------
st.subheader("Why this matters")
st.write(
    "Electricity cannot be cheaply stored at national scale: supply and demand must balance "
    "every second. Accurate day-ahead forecasts and early anomaly alerts are the backbone of "
    "grid reliability — and real-world grid data comes with traps that textbook notebooks hide."
)

w1, w2, w3 = st.columns(3)
with w1, st.container(border=True):
    st.markdown("#### Grid stability & renewables")
    st.write(
        "Power plants and cross-border imports are scheduled a day in advance. As wind "
        "and solar grow, operators need both a sharp demand forecast and honest "
        "uncertainty bounds to keep reserve margins safe without over-generating."
    )
with w2, st.container(border=True):
    st.markdown("#### Winter cold-snap sensitivity")
    st.write(
        "Because electric heating is widespread in France, a **1 °C drop in winter "
        "temperature adds roughly 2.4 GW of national demand** (equivalent to about two "
        "nuclear reactors). Static thresholds mistake ordinary cold snaps or summer "
        "holidays for outages."
    )
with w3, st.container(border=True):
    st.markdown("#### The real-world revision trap")
    st.write(
        "RTE's live feed (`tr`) is **provisional**: rows are overwritten in place with no "
        "history and replaced by consolidated figures roughly **3 months later**. "
        "Training on consolidated data leaks the future, so `gridcast` snapshots live "
        "revisions every hour to evaluate honestly."
    )

st.divider()

# --- 3. Key Engineering & MLOps Highlights -----------------------------------
st.subheader("Key Engineering & MLOps Highlights")
st.caption(
    "Production systems engineering demonstrated end-to-end across "
    "16 Architecture Decision Records."
)

row1 = st.columns(3)
with row1[0], st.container(border=True):
    st.markdown("#### Revision-aware ingestion")
    st.markdown(
        "- Hourly GitHub Actions collector hashes rows and appends **only changes** to an "
        "immutable Parquet revision log.\n"
        "- Uses 1 filtered Parquet export per dataset/hour (~744 of 50,000 monthly API calls).\n"
        "- dbt `as_of(t0)` macro reconstructs data exactly as known at forecast issue time."
    )
with row1[1], st.container(border=True):
    st.markdown("#### Leakage-free eval & golden replays")
    st.markdown(
        "- Walk-forward backtest (2024–2026) with quarterly refits and **archived 1-day-lead "
        "weather forecasts** (never future observations).\n"
        "- CI replays golden events: **Storm Ciarán** (only Brittany pages), **Jan 2023 "
        "nuclear strike**, DST 23h/25h transitions, and Assumption Day."
    )
with row1[2], st.container(border=True):
    st.markdown("#### Probabilistic quantiles & conformal bands")
    st.markdown(
        "- Global scale-free **LightGBM** quantile boosters (`q05`, `q50`, `q95`) trained "
        "across France and all 12 regions.\n"
        "- Rolling **Conformalized Quantile Regression (CQR)** + online band tracking cut "
        "under-covered region-months (<80%) from **14% to 2.4%**."
    )

row2 = st.columns(3)
with row2[0], st.container(border=True):
    st.markdown("#### Hierarchical reconciliation")
    st.markdown(
        "- **Weighted Least Squares (WLS)** projection reconciles all 13 series so the "
        "12 regional medians sum identically to the national forecast.\n"
        "- Beats both standalone national models and raw bottom-up sums on MAE "
        "(**1,115 MW** vs. 1,135 MW)."
    )
with row2[1], st.container(border=True):
    st.markdown("#### Closed-loop monitoring & promotion gates")
    st.markdown(
        "- Weekly **drift-by-regime** check separates cold-weather shifts from true model "
        "degradation.\n"
        "- New models earn production only after a **28-day live shadow gate**; monthly "
        "reconciliation audits live `tr` scores against consolidated truth."
    )
with row2[2], st.container(border=True):
    st.markdown("#### Zero-cost, open-source production stack")
    st.markdown(
        "- **Always-on cloud:** GitHub Actions + Hugging Face Hub + static HF Space + "
        "Streamlit Community Cloud.\n"
        "- **Local warehouse & API:** PostgreSQL, `dbt-core`, Prefect, MLflow, and a "
        "containerized FastAPI service (`/health`, `/predict`, `/metrics`)."
    )

st.divider()

# --- 4. How to explore this dashboard ----------------------------------------
st.subheader("How to explore this dashboard")
st.write(
    "Use the sidebar — or the shortcuts below — to jump straight to the view that fits your "
    "interest. Start with **Live Track** to see today's automated forecasts, or **Backtest** "
    "for nearly three years of historical evidence."
)

nav_row1 = st.columns(2)
with nav_row1[0], st.container(border=True):
    st.markdown("#### Live Track")
    st.write(
        "Today's and recent days' forecasts issued at D-1 12:00 Paris, scored live against "
        "RTE's real-time actuals for France and each of the 12 regions — plus active alerts "
        "and human-labelled alert precision."
    )
    _safe_page_link("views/live.py", "Open Live Track", icon=":material/monitoring:")
with nav_row1[1], st.container(border=True):
    st.markdown("#### Backtest 2024-2026")
    st.write(
        "Interactive walk-forward evaluation across 2 years and 10 months: compare LightGBM, "
        "MSTL, RTE's official forecast, and baselines; inspect **108 demand alert incidents** "
        "and **12 nuclear supply shortfalls** (2022–2026)."
    )
    _safe_page_link("views/backtest.py", "Open Backtest 2024-2026", icon=":material/history:")

nav_row2 = st.columns(2)
with nav_row2[0], st.container(border=True):
    st.markdown("#### Methodology & Architecture")
    st.write(
        "System architecture, dbt medallion warehouse (`as_of` vintages), feature engineering, "
        "WLS reconciliation, conformal calibration, anomaly rules, and all 16 ADRs."
    )
    _safe_page_link(
        "views/methodology.py", "Open Methodology & Architecture", icon=":material/architecture:"
    )
with nav_row2[1], st.container(border=True):
    st.markdown("#### State of the Art & References")
    st.write(
        "Where `gridcast` sits in modern energy forecasting and MLOps research, why gradient-"
        "boosted quantiles + conformal bands beat black-box hype here, and verified open-access "
        "papers and repos."
    )
    _safe_page_link(
        "views/state_of_art.py",
        "Open State of the Art & References",
        icon=":material/menu_book:",
    )

st.divider()

# --- 5. Plain-English Glossary -----------------------------------------------
with st.expander("Plain-English Glossary (new to energy forecasting or MLOps? Start here)"):
    st.markdown(
        """
- **MW / GW (Megawatt / Gigawatt):** Units of electrical power (1 GW = 1,000 MW). France's
  national electricity demand ranges from roughly **30 GW** on mild summer nights to **80–90 GW**
  during winter cold snaps. One nuclear reactor produces roughly 0.9–1.6 GW.
- **Day-Ahead Forecast:** A prediction published the day before (**D-1 at 12:00 Paris time**)
  for every 30-minute slot of the next day (48 slots; 46 on spring Daylight Saving Time), using
  only data and weather forecasts actually available at that cutoff.
- **Provisional (`tr`) vs. Consolidated (`cons-def`) Data:** RTE's real-time feed (`tr`) is
  published live for operations but gets quietly corrected in place and finalized into
  consolidated datasets (`cons-def`) roughly **3 months later**. `gridcast` archives every live
  revision so backtests never peek at future corrections.
- **MAE & Pinball Loss:** **MAE (Mean Absolute Error)** is the average miss of the median
  forecast in MW (lower is better; `gridcast` achieves **1,115 MW** vs. RTE's **1,284 MW**).
  **Pinball Loss** scores probabilistic quantile forecasts, rewarding both sharp predictions
  and honest uncertainty bounds.
- **90% Prediction Interval (`q05–q95`) & Coverage:** Instead of a single guess, the model
  outputs a shaded range between the 5th and 95th percentiles that should contain the actual
  demand **90% of the time** (target: **87%–93%**). *Coverage* is the actual share of readings
  that landed inside that band.
- **Regime Drift:** Separating a change in *conditions* (e.g., an unusually cold winter month
  causing higher errors because weather is harder to predict) from genuine *model degradation*
  (worse error even under normal weather).
- **Hierarchical Reconciliation (WLS):** Adjusting the 12 regional forecasts and the national
  forecast together using Weighted Least Squares so the regions always add up cleanly to the
  national total, while improving accuracy at both levels.
        """
    )

st.divider()
st.caption(
    "Data: RTE éCO2mix via ODRÉ (Etalab Open Licence 2.0), Météo-France via data.gouv.fr "
    "(Etalab 2.0), Open-Meteo (CC BY 4.0), French Public Holidays API (Etalab 2.0). "
    f"Not affiliated with RTE. [GitHub repository]({REPO_URL}) · "
    f"[Hourly static dashboard]({STATIC_SPACE_URL})"
)
