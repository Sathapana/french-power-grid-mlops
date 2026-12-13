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
# Replays and tests only: read the archive as of this UTC time instead of now.
AS_OF = os.environ.get("GRIDCAST_DASHBOARD_NOW")
# One colour per series family, on both pages: the actual is always neutral grey.
ACTUAL, OURS, MSTL, RTE, OTHER = "#8c8c8c", "#4c78a8", "#f58518", "#54a24b", "#b279a2"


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


def mw(x: float) -> str:
    return f"{x:,.0f} MW"


st.title("gridcast: tomorrow's electricity demand, France and its 12 regions")
st.markdown(
    "Every day at noon (Paris), gridcast forecasts the next day's electricity demand for "
    "France and each of its 12 mainland regions, half-hour by half-hour, with a 90% band "
    "around each value. It uses only the data published by then. This page scores those "
    "forecasts against what the grid actually drew, as RTE reports it. A forecast counts as "
    "it was issued: nothing is backfilled."
)
try:
    st.page_link("views/backtest.py", label="How the same setup did over 2024-2026: the backtest")
except Exception:  # noqa: BLE001 - outside st.navigation (tests run this view on its own)
    st.caption("How the same setup did over 2024-2026: see **Backtest 2024-2026** in the sidebar.")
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

name = D.REGION_NAMES[region]
band = D.band_version(win, target, region, prod)
day = D.day_frame(win, target, region, band)
st.subheader(f"{name}, {pd.Timestamp(target):%A %d %B %Y}")
if day.empty or "q50" not in day:
    st.warning(
        f"No forecast for {name} on {target}. "
        "Before weekend 6 only France was forecast (MSTL); an issue may also have been refused."
    )
else:
    judged = day.dropna(subset=["y"])
    if len(judged):
        miss = (judged["y"] - judged["q50"]).abs().mean()
        inside = int(((judged["y"] >= judged["q05"]) & (judged["y"] <= judged["q95"])).sum())
        so_far = "" if len(judged) == len(day) else " so far"
        finding = (
            f"The forecast missed by **{mw(miss)}** on average over the {len(judged)} "
            f"half-hours with an actual{so_far}, and **{inside} of {len(judged)}** fell inside "
            "its 90% band."
        )
        if "rte_d1_mw" in judged and judged["rte_d1_mw"].notna().any():
            r = judged.dropna(subset=["rte_d1_mw"])
            rte_miss = (r["y"] - r["rte_d1_mw"]).abs().mean()
            if len(r) == len(judged):
                finding += f" RTE's own day-ahead forecast missed by {mw(rte_miss)}."
            else:  # compare on the same half-hours only
                ours = (r["y"] - r["q50"]).abs().mean()
                finding += (
                    f" On the {len(r)} half-hours RTE's day-ahead forecast covers, it missed by "
                    f"{mw(rte_miss)}, against {mw(ours)} for this forecast."
                )
        st.markdown(finding)
    else:
        st.markdown("Issued, not yet judged: no actual has been published for this day.")

    x = alt.X("ts_paris:T", title=f"{target} (Paris time)")
    band_chart = (
        alt.Chart(day)
        .mark_area(opacity=0.25, color=OURS)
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
    present = list(dict.fromkeys(lines["series"]))
    family = {"actual": ACTUAL, "forecast (median)": OURS, "RTE day-ahead": RTE}
    colours = [family.get(s, MSTL if s.startswith("mstl") else OTHER) for s in present]
    line = (
        alt.Chart(lines)
        .mark_line()
        .encode(
            x=x,
            y="mw:Q",
            color=alt.Color(
                "series:N",
                title=None,
                legend=alt.Legend(orient="bottom"),
                scale=alt.Scale(domain=present, range=colours),
            ),
            strokeDash=alt.condition(
                alt.datum.series == "actual", alt.value([1, 0]), alt.value([4, 3])
            ),
            tooltip=["ts_paris:T", "series:N", alt.Tooltip("mw:Q", format=",.0f")],
        )
    )
    st.caption(
        "Solid grey line: actual electricity demand measured by RTE. Dashed lines: day-ahead "
        "median forecasts (our models and, for France, RTE's official forecast). Shaded "
        "corridor: our 90% uncertainty band."
    )
    st.altair_chart((band_chart + line).properties(height=380), width="stretch")
    st.caption(
        "Shaded: the 90% band (q05-q95) of the production model."
        if band == prod
        else f"Shaded: the 90% band (q05-q95) of `{band}`: production did not issue this day."
    )

scores = D.live_scores(win)
st.subheader(f"The last {days} days")
if scores.empty:
    st.info("No issued slot has an actual yet.")
else:
    fr = scores[(scores["region_code"] == "FR") & (scores["model_version"] == prod)]
    if len(fr):
        f = fr.iloc[0]
        n = int(f["days"])
        text = (
            f"For France, over {n} day{'' if n == 1 else 's'}, the production model missed by "
            f"**{mw(f['mae_mw'])}** on average"
        )
        # RTE against the production model on the same half-hours, not over its own span.
        both = (
            win.forecasts[
                (win.forecasts["region_code"] == "FR") & (win.forecasts["model_version"] == prod)
            ]
            .merge(win.actuals, on=["region_code", "ts_utc"])
            .merge(win.rte, on="ts_utc")
            .dropna(subset=["y", "q50", "rte_d1_mw"])
        )
        if len(both):
            ours = (both["y"] - both["q50"]).abs().mean()
            theirs = (both["y"] - both["rte_d1_mw"]).abs().mean()
            text += (
                f"; on the same half-hours that is **{ours / theirs:.2f}×** RTE's day-ahead "
                f"error ({mw(ours)} against {mw(theirs)})"
            )
        if pd.notna(f["coverage90"]):
            text += f"; **{f['coverage90']:.0%}** of half-hours fell inside its 90% band"
        st.markdown(text + ".")
    st.caption(
        "Accuracy across every issued 30-minute slot whose real-time actual is known in the "
        "selected history window. Operational targets: 87-93% of half-hours inside the 90% "
        "band and a France error within 1.15× RTE's. A few days of weather are noise: use the "
        "Backtest page for multi-year evidence."
    )
    st.dataframe(
        scores.drop(columns="region_code")
        .sort_values(["model_version", "region"])
        .style.format(
            {"mae_mw": "{:,.0f}", "mape_pct": "{:.2f}", "coverage90": "{:.1%}"}, na_rep="-"
        ),
        hide_index=True,
        width="stretch",
        column_config={
            "model_version": "model",
            "slots": "half-hours",
            "mae_mw": "mean miss (MW)",
            "mape_pct": "mean miss (%)",
            "coverage90": "inside 90% band",
        },
    )

n_inc = win.alerts["incident_id"].nunique() if len(win.alerts) else 0
st.subheader(f"Alerts: {n_inc or 'no'} incident{'' if n_inc == 1 else 's'} in the last {days} days")
st.caption(
    "Every hour, each issued forecast is checked against the newest actuals. An alert fires "
    "when the actual stays outside the 90% band for 2 half-hours in a row, by at least one "
    "band width; alerts close in time are one incident. Each incident opens a GitHub issue, "
    "and a person labels it: true_outage, weather_regime, upstream_data_glitch or false_alarm."
)
if not win.alerts.empty:
    al = D.alerts_with_labels(win)
    if st.checkbox("Only the selected region", value=False):
        al = al[al["region_code"] == region]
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
        column_config={
            "ts_paris": st.column_config.DatetimeColumn("when (Paris)", format="YYYY-MM-DD HH:mm"),
            "issue_url": st.column_config.LinkColumn("issue", display_text="open"),
        },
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
