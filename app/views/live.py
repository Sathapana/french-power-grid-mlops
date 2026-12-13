"""Live track page: issued forecasts vs actuals, from the Hub archive (ADR-0012)."""

from __future__ import annotations

import os

import altair as alt
import pandas as pd
import streamlit as st

from gridcast import dashboard as D
from gridcast.store import open_store
from gridcast.timegrid import PARIS

STORE = os.environ.get("GRIDCAST_STORE", "hf:SathapanaC/fr-grid-archive")
CARD = os.environ.get("GRIDCAST_MODEL_CARD", "hf:SathapanaC/fr-grid-model")
REPO = "https://github.com/Sathapana/french-power-grid-mlops"
# Replays and tests only: read the archive as of this UTC time instead of now.
AS_OF = os.environ.get("GRIDCAST_DASHBOARD_NOW")


@st.cache_data(ttl=600, show_spinner="Reading the archive on the Hugging Face Hub…")
def window(store: str, as_of: str | None, days: int) -> D.Window:
    now = pd.Timestamp(as_of, tz="UTC") if as_of else None
    return D.load_window(open_store(store), days=days, now=now)


@st.cache_data(ttl=3600)
def production() -> str | None:
    try:
        from gridcast.hub import card_version

        return card_version(CARD)
    except Exception:  # noqa: BLE001 - the dashboard still works without the card
        return None


st.title("gridcast: day-ahead electricity demand, France and its 12 regions")
st.caption(
    "Forecasts issued every day at 12:00 Paris for the next day, from data as known then. "
    "Scored here against RTE's real-time actuals: the live track, nothing is backfilled. "
    f"[Code and method]({REPO})"
)
st.info(
    "**What you are looking at:** Every day at noon (Paris time), **gridcast** predicts how much "
    "electricity France and each of its 12 mainland regions will consume the next day, in "
    "30-minute steps, using only grid data and weather forecasts available at that moment. Once "
    "the next day unfolds, those frozen forecasts are scored live against real-time measurements "
    "from RTE (France's grid operator) — nothing is retroactively adjusted or backfilled.",
    icon=":material/info:",
)
with st.expander("How to read these charts & metrics"):
    st.markdown(
        """
- **Megawatts (MW):** Unit of electrical power (1,000 MW = 1 GW, roughly one nuclear reactor).
  France's national demand ranges from ~35,000 MW on mild summer nights to ~85,000 MW during cold
  winter evenings.
- **Median forecast (`q50`) & 90% prediction band (`q05`–`q95`):** The dashed forecast line is our
  best single-number prediction; the shaded corridor around it is our uncertainty range. Actual
  demand should land inside this shaded band roughly **90% of the time** (target: **87%–93%**).
- **MAE & MAPE:** *Mean Absolute Error* is the average size of the forecast miss in MW (lower is
  better); *MAPE* expresses that miss as a percentage of actual demand. For France, we benchmark
  against **RTE's official day-ahead forecast (`prevision_j1`)** — our goal is to stay within
  **1.15×** of RTE's error (and beat it over the long run).
- **Provisional (`tr`) vs. consolidated data:** This live page scores against RTE's real-time
  (`tr`) feed, which RTE can revise for several days before publishing finalised *consolidated*
  data ~3 months later. Our archive snapshots every revision so forecasts are never judged with
  hindsight.
- **Regional & national alerts:** When actual demand stays outside the 90% band for two
  consecutive 30-minute slots by at least one full band width, an alert fires and opens a GitHub
  Issue for human review (`true_outage`, `weather_regime`, `upstream_data_glitch`, or
  `false_alarm`).
        """
    )

with st.sidebar:
    days = st.slider("Days of history", 3, 30, 14)
    win = window(STORE, AS_OF, days)
    prod = D.production_version(win.forecasts, production())
    regions = list(D.REGION_NAMES)
    region = st.selectbox("Region", regions, format_func=lambda r: D.REGION_NAMES[r])
    issued = sorted(win.forecasts["target_date"].dt.date.unique()) if len(win.forecasts) else []
    today = win.now.tz_convert(PARIS).date()
    default = max([d for d in issued if d <= today], default=issued[-1] if issued else None)
    target = (
        st.selectbox("Forecast day (Paris)", issued[::-1], index=issued[::-1].index(default))
        if issued
        else None
    )
    st.markdown(f"Production model: `{prod}`" if prod else "No forecast issued in this window.")
    st.caption(f"Archive read at {win.now:%Y-%m-%d %H:%M} UTC (refreshes every 10 min).")

if target is None:
    st.info("No forecast has been issued in the selected window yet.")
    st.stop()

band = D.band_version(win, target, region, prod)
day = D.day_frame(win, target, region, band)
if day.empty or "q50" not in day:
    st.warning(
        f"No forecast for {D.REGION_NAMES[region]} on {target}. "
        "Before weekend 6 only France was forecast (MSTL); an issue may also have been refused."
    )
else:
    x = alt.X("ts_paris:T", title=f"{target} (Paris time)")
    band_chart = (
        alt.Chart(day)
        .mark_area(opacity=0.25)
        .encode(x=x, y=alt.Y("q05:Q", title="MW", scale=alt.Scale(zero=False)), y2="q95:Q")
    )
    lines = day.melt(
        id_vars=["ts_paris"],
        value_vars=[c for c in day.columns if c.startswith("q50") or c in ("y", "rte_d1_mw")],
        var_name="series",
        value_name="mw",
    ).dropna()
    names = {"q50": "forecast (median)", "y": "actual", "rte_d1_mw": "RTE day-ahead"}
    lines["series"] = lines["series"].map(lambda s: names.get(s, s.replace("q50:", "")))
    line = (
        alt.Chart(lines)
        .mark_line()
        .encode(
            x=x,
            y="mw:Q",
            color=alt.Color("series:N", title=None),
            strokeDash=alt.condition(
                alt.datum.series == "actual", alt.value([1, 0]), alt.value([4, 3])
            ),
            tooltip=["ts_paris:T", "series:N", alt.Tooltip("mw:Q", format=",.0f")],
        )
    )
    st.subheader(f"{D.REGION_NAMES[region]}, {target}")
    st.caption(
        "Solid line: actual electricity demand measured by RTE. Dashed lines: day-ahead median "
        "forecasts (our models and, for France, RTE's official forecast). Shaded corridor: our "
        "90% uncertainty band."
    )
    st.altair_chart((band_chart + line).properties(height=380), width="stretch")
    judged = day.dropna(subset=["y"])
    if len(judged):
        inside = ((judged["y"] >= judged["q05"]) & (judged["y"] <= judged["q95"])).mean()
        c1, c2, c3 = st.columns(3)
        c1.metric(
            "Slots with an actual",
            f"{len(judged)} / {len(day)}",
            help=(
                "Number of 30-minute intervals in the selected day where RTE has already published "
                "a real-time measurement (48 slots = full day; 46 on spring DST)."
            ),
        )
        c2.metric(
            "MAE (median)",
            f"{(judged['y'] - judged['q50']).abs().mean():,.0f} MW",
            help=(
                "Mean Absolute Error: average distance in megawatts (MW) between our median "
                "forecast (q50) and actual demand across measured slots. Lower is better."
            ),
        )
        c3.metric(
            "Inside the 90% band",
            f"{inside:.0%}",
            help=(
                "Share of measured 30-minute slots where actual demand landed inside the shaded "
                "90% prediction band (q05–q95). A well-calibrated model targets 87%–93%."
            ),
        )
    st.caption(
        "Shaded: the 90% band (q05-q95) of the production model."
        if band == prod
        else f"Shaded: the 90% band (q05-q95) of `{band}`: production did not issue this day."
    )

st.subheader("Live scores over the window")
scores = D.live_scores(win)
if scores.empty:
    st.info("No issued slot has an actual yet.")
else:
    st.caption(
        "Accuracy across every issued 30-minute slot whose real-time actual is known in the "
        "selected history window (`mae_mw` = average miss in MW, `mape_pct` = average % miss, "
        "`coverage90` = share inside the 90% band). Operational targets: 87–93% coverage and a "
        "France MAE within 1.15× RTE's. A few days of weather are noise — use the Backtest page "
        "for multi-year evidence."
    )
    st.dataframe(
        scores.drop(columns="region_code")
        .sort_values(["model_version", "region"])
        .style.format(
            {"mae_mw": "{:,.0f}", "mape_pct": "{:.2f}", "coverage90": "{:.1%}"}, na_rep="-"
        ),
        hide_index=True,
        width="stretch",
    )

st.subheader("Alerts")
if win.alerts.empty:
    st.info("No alert in the window.")
else:
    al = D.alerts_with_labels(win)
    if st.checkbox("Only the selected region", value=False):
        al = al[al["region_code"] == region]
    st.caption(
        "Triggered when actual demand breaks far outside the 90% prediction band for 2 consecutive "
        "30-minute slots (by at least one full band width). Nearby alerts are grouped into one "
        "incident and filed as a GitHub issue for human triage (`true_outage`, `weather_regime`, "
        "`upstream_data_glitch`, or `false_alarm`)."
    )
    st.dataframe(
        al.sort_values("ts_utc", ascending=False)[
            [
                "ts_paris",
                "region",
                "kind",
                "severity",
                "detail",
                "incident_id",
                "verdict",
                "issue_url",
            ]
        ],  # fmt: skip
        hide_index=True,
        width="stretch",
        column_config={"issue_url": st.column_config.LinkColumn("issue", display_text="open")},
    )

if not win.labels.empty:
    from gridcast.tracker import precision

    st.subheader("Alert precision (labelled incidents, all time)")
    st.caption(
        "Share of human-reviewed alert incidents that turned out to be real grid or data events "
        "rather than false alarms. Target: at most 2 false alarms per 30 days (ADR-0005, ADR-0013)."
    )
    st.dataframe(
        precision(win.labels).style.format(
            {"precision": "{:.0%}", "false_per_30d": "{:.1f}"}, na_rep="-"
        ),
        hide_index=True,
        width="stretch",
    )

st.divider()
st.caption(
    "Data: RTE éCO2mix via ODRÉ (Licence Ouverte / Etalab 2.0); weather: Météo-France "
    "(Etalab 2.0) and Open-Meteo (CC BY 4.0). Not affiliated with RTE."
)
