"""gridcast public dashboard (ADR-0012): issued forecasts vs actuals, from the Hub archive.

Run locally:  uv run --extra dashboard streamlit run app/streamlit_app.py
Config (env): GRIDCAST_STORE (default hf:SathapanaC/fr-grid-archive),
GRIDCAST_MODEL_CARD (default hf:SathapanaC/fr-grid-model, for the production version),
GRIDCAST_DASHBOARD_NOW (optional UTC time to read the archive as of; tests and replays).
"""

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

st.set_page_config(page_title="gridcast: French load, day-ahead", layout="wide")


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

day = D.day_frame(win, target, region, prod)
if day.empty or "q50" not in day:
    st.warning(
        f"No forecast from the production model for {D.REGION_NAMES[region]} on {target}. "
        "Before weekend 6 only France was forecast (MSTL); an issue may also have been refused."
    )
else:
    x = alt.X("ts_paris:T", title=f"{target} (Paris time)")
    band = (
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
    st.altair_chart((band + line).properties(height=380), width="stretch")
    judged = day.dropna(subset=["y"])
    if len(judged):
        inside = ((judged["y"] >= judged["q05"]) & (judged["y"] <= judged["q95"])).mean()
        c1, c2, c3 = st.columns(3)
        c1.metric("Slots with an actual", f"{len(judged)} / {len(day)}")
        c2.metric("MAE (median)", f"{(judged['y'] - judged['q50']).abs().mean():,.0f} MW")
        c3.metric("Inside the 90% band", f"{inside:.0%}")
    st.caption("Shaded: the 90% band (q05-q95) of the production model.")

st.subheader("Live scores over the window")
scores = D.live_scores(win)
if scores.empty:
    st.info("No issued slot has an actual yet.")
else:
    st.caption(
        "Every issued slot whose actual is known. The target is 87-93% coverage of the 90% "
        "band and a France MAE within 1.15x RTE's. A few days are noise, not evidence."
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
        "Each incident is a GitHub issue; a person labels it with a verdict "
        "(true_outage, weather_regime, upstream_data_glitch or false_alarm)."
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
    st.caption("Target: at most 2 false alarms per 30 days (ADR-0005, ADR-0013).")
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
