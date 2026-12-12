"""Backtest page: the walk-forward backtest behind the production model (ADR-0007, ADR-0010).

Every model's forecasts for every day from February 2024 to November 2026, made as they
would have been at D-1 11:00 UTC: refit every 3 months on data known then, with the weather
forecast of the time (not observations). Read from backtests/ in the archive, which
`gridcast publish-backtest` fills.
"""

from __future__ import annotations

import os
from datetime import timedelta

import altair as alt
import pandas as pd
import streamlit as st

from gridcast import dashboard as D
from gridcast.store import open_store

STORE = os.environ.get("GRIDCAST_STORE", "hf:SathapanaC/fr-grid-archive")
NAMES = {
    "lgbm_wls_cqr": "LightGBM, WLS-reconciled, CQR band (production)",
    "lgbm_global_cqr": "LightGBM global, CQR band",
    "lgbm_global": "LightGBM global, raw quantiles",
    "lgbm_national": "LightGBM trained on France only",
    "lgbm_bottom_up": "LightGBM, sum of regions",
    "mstl": "MSTL (Level 1 baseline)",
    "rte_d1": "RTE day-ahead (prevision_j1)",
    "persistence_168h": "Same slot last week",
    "calendar_band": "Calendar band",
}


# cache_resource, not cache_data: 2.2 million rows are shared read-only between sessions
# instead of being pickled and copied on every rerun (about 40 s each).
@st.cache_resource(ttl=24 * 3600, show_spinner="Reading the backtest from the Hugging Face Hub…")
def backtest(store: str) -> tuple[pd.DataFrame, dict]:
    return D.load_backtest(open_store(store))


@st.cache_data(ttl=24 * 3600)
def monthly(store: str, region: str) -> pd.DataFrame:
    return D.monthly_scores(backtest(store)[0], region)


st.title("Backtest: two years and ten months, every model, every day")
points, summary = backtest(STORE)
if points.empty:
    st.info("No backtest has been published to the archive yet (`gridcast publish-backtest`).")
    st.stop()
cfg = summary.get("config", {})
st.caption(
    f"Backtest `{summary.get('backtest_id', '?')}`: {cfg.get('start', '?')} to "
    f"{cfg.get('end', '?')}, issued as at D-1 11:00 UTC, refit every "
    f"{cfg.get('refit_months', '?')} months, weather: {cfg.get('weather', '?')}. "
    "Actuals are RTE's consolidated data. Nothing here was seen by the model in advance."
)

with st.sidebar:
    present = set(points["region_code"].unique())
    regions = [r for r in D.REGION_NAMES if r in present]
    region = st.selectbox(
        "Region", regions, index=regions.index("FR"), format_func=lambda r: D.REGION_NAMES[r]
    )
    here = points[points["region_code"] == region]
    order = {m: k for k, m in enumerate(NAMES)}
    models = sorted(set(here["model"].unique()), key=lambda m: order.get(m, 99))
    banded = [m for m in models if here.loc[here["model"] == m, "q05"].notna().any()]
    band = st.selectbox("Band of", banded, format_func=lambda m: NAMES.get(m, m))
    default = [m for m in ("lgbm_wls_cqr", "mstl", "rte_d1") if m in models]
    shown = st.multiselect(
        "Medians of", models, default=default, format_func=lambda m: NAMES.get(m, m)
    )
    first, last = here["target_date"].min().date(), here["target_date"].max().date()
    span = st.date_input(
        "Days (Paris), up to 31",
        value=(last - timedelta(days=6), last),
        min_value=first,
        max_value=last,
    )

start, end = (span[0], span[-1]) if isinstance(span, tuple) and span else (last, last)
end = min(end, start + timedelta(days=30))
sel = here[(here["target_date"].dt.date >= start) & (here["target_date"].dt.date <= end)]

st.subheader(f"{D.REGION_NAMES[region]}, {start} to {end}")
x = alt.X("ts_paris:T", title="Paris time")
b = sel[sel["model"] == band]
area = (
    alt.Chart(b)
    .mark_area(opacity=0.25)
    .encode(x=x, y=alt.Y("q05:Q", title="MW", scale=alt.Scale(zero=False)), y2="q95:Q")
)
actual = b if len(b) else sel.drop_duplicates("ts_utc")
lines = pd.concat(
    [
        actual[["ts_paris", "y"]].rename(columns={"y": "mw"}).assign(series="actual"),
        *[
            sel.loc[sel["model"] == m, ["ts_paris", "q50"]]
            .rename(columns={"q50": "mw"})
            .assign(series=NAMES.get(m, m))
            for m in shown
        ],
    ],
    ignore_index=True,
).dropna()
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
            # The actual is always the same neutral grey, never a model's colour.
            scale=alt.Scale(
                domain=["actual", *[NAMES.get(m, m) for m in shown]],
                range=[
                    "#8c8c8c",
                    "#4c78a8",
                    "#f58518",
                    "#54a24b",
                    "#b279a2",
                    "#e45756",
                    "#72b7b2",
                    "#eeca3b",
                    "#9d755d",
                    "#ff9da6",
                ],
            ),  # fmt: skip
        ),
        strokeDash=alt.condition(
            alt.datum.series == "actual", alt.value([1, 0]), alt.value([4, 3])
        ),
        tooltip=["ts_paris:T", "series:N", alt.Tooltip("mw:Q", format=",.0f")],
    )
)
st.altair_chart((area + line).properties(height=400), width="stretch")
st.caption(f"Shaded: the 90% band of {NAMES.get(band, band)}.")


def scores(p: pd.DataFrame) -> pd.DataFrame:
    p = p.dropna(subset=["y", "q50"])
    err = (p["y"] - p["q50"]).abs()
    inside = ((p["y"] >= p["q05"]) & (p["y"] <= p["q95"])).astype(float)
    p = p.assign(err=err, ape=err / p["y"] * 100, inside=inside.where(p["q05"].notna()))
    out = p.groupby("model", observed=True).agg(
        days=("target_date", "nunique"),
        mae_mw=("err", "mean"),
        mape_pct=("ape", "mean"),
        coverage90=("inside", "mean"),
    )
    out.index = [NAMES.get(m, m) for m in out.index]
    return out.astype({"coverage90": float}).sort_values("mae_mw")


fmt = {"mae_mw": "{:,.0f}", "mape_pct": "{:.2f}", "coverage90": "{:.1%}"}
c1, c2 = st.columns(2)
with c1:
    st.markdown("**These days**")
    st.dataframe(scores(sel).style.format(fmt, na_rep="-"), width="stretch")
with c2:
    st.markdown("**The whole backtest**")
    st.dataframe(scores(here).style.format(fmt, na_rep="-"), width="stretch")

st.subheader("Month by month")
m = monthly(STORE, region)
m = m[m["model"].isin(shown or models)].assign(model=lambda d: d["model"].map(NAMES))
color = alt.Color("model:N", title=None, legend=alt.Legend(orient="bottom"))
mae = (
    alt.Chart(m)
    .mark_line(point=True)
    .encode(
        x=alt.X("month:T", title=None),
        y=alt.Y("mae_mw:Q", title="MAE (MW)"),
        color=color,
        tooltip=["month:T", "model:N", alt.Tooltip("mae_mw:Q", format=",.0f")],
    )
)
st.altair_chart(mae.properties(height=280), width="stretch")
cov = m.dropna(subset=["coverage90"])
if len(cov):
    rule = alt.Chart(pd.DataFrame({"y": [0.87, 0.93]})).mark_rule(strokeDash=[3, 3]).encode(y="y:Q")
    chart = (
        alt.Chart(cov)
        .mark_line(point=True)
        .encode(
            x=alt.X("month:T", title=None),
            y=alt.Y(
                "coverage90:Q",
                title="Inside the 90% band",
                axis=alt.Axis(format="%"),
                scale=alt.Scale(zero=False),
            ),  # fmt: skip
            color=color,
            tooltip=["month:T", "model:N", alt.Tooltip("coverage90:Q", format=".1%")],
        )
    )
    st.altair_chart((chart + rule).properties(height=240), width="stretch")
    st.caption("Dashed: the 87-93% target for a 90% band (ADR-0010).")
