"""Backtest page: the walk-forward backtest of the serving setup (ADR-0007, ADR-0010, ADR-0017).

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
    "lgbm_wls_cqr": "LightGBM, WLS-reconciled, CQR band",
    "lgbm_global_cqr": "LightGBM global, CQR band",
    "lgbm_global": "LightGBM global, raw quantiles",
    "lgbm_national": "LightGBM trained on France only",
    "lgbm_bottom_up": "LightGBM, sum of regions",
    "mstl": "MSTL (Level 1 baseline)",
    "rte_d1": "RTE day-ahead (prevision_j1)",
    "persistence_168h": "Same slot last week",
    "calendar_band": "Calendar band",
}
# A model keeps its colour whatever else is shown; the actual is always neutral grey.
ACTUAL = "#8c8c8c"
COLOURS = {
    "lgbm_wls_cqr": "#4c78a8",
    "mstl": "#f58518",
    "rte_d1": "#54a24b",
    "lgbm_global_cqr": "#b279a2",
    "lgbm_global": "#72b7b2",
    "lgbm_national": "#eeca3b",
    "lgbm_bottom_up": "#9d755d",
    "persistence_168h": "#ff9da6",
    "calendar_band": "#bab0ac",
}
OURS = "lgbm_wls_cqr"


# The run latest.json names, checked every 10 minutes: the caches below are keyed on it, so
# a new `gridcast publish-backtest` shows up without restarting the app.
@st.cache_data(ttl=600, show_spinner=False)
def latest_run(store: str) -> str | None:
    return D.latest_backtest_id(open_store(store))


# cache_resource, not cache_data: 2.2 million rows are shared read-only between sessions
# instead of being pickled and copied on every rerun (about 40 s each). One run at a time.
@st.cache_resource(
    ttl=24 * 3600, max_entries=1, show_spinner="Reading the backtest from the Hugging Face Hub…"
)
def backtest(store: str, run: str | None) -> tuple[pd.DataFrame, dict]:
    return D.load_backtest(open_store(store), run)


@st.cache_data(ttl=24 * 3600)
def monthly(store: str, run: str | None, region: str) -> pd.DataFrame:
    return D.monthly_scores(backtest(store, run)[0], region)


@st.cache_data(ttl=24 * 3600)
def alerts(store: str, run: str | None) -> pd.DataFrame:
    return D.load_backtest_incidents(open_store(store), run)


@st.cache_resource(ttl=24 * 3600)
def supply_replay(store: str) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    return D.load_supply_replay(open_store(store))


st.title("Backtest: every day from February 2024 to November 2026, replayed")
st.markdown(
    "A forecast is easy to make look good on clean history. Here each day was forecast as it "
    "would have been at the time: issued the day before, from the data published by then, "
    "with the weather *forecast* of the day rather than the weather that followed, and "
    "models refitted every 3 months on what was known. Then each forecast is scored against "
    "what France actually drew, next to RTE's own day-ahead forecast."
)
RUN = latest_run(STORE)
points, summary = backtest(STORE, RUN)
if points.empty:
    st.info("No backtest has been published to the archive yet (`gridcast publish-backtest`).")
    st.stop()
cfg = summary.get("config", {})

first = points["target_date"].min().date()
last = points["target_date"].max().date()
# Widget state lives in session_state so that picking an incident can move the view.
st.session_state.setdefault("bt_region", "FR")
st.session_state.setdefault("bt_span", (last - timedelta(days=6), last))

with st.sidebar:
    present = set(points["region_code"].unique())
    regions = [r for r in D.REGION_NAMES if r in present]
    region = st.selectbox(
        "Region", regions, key="bt_region", format_func=lambda r: D.REGION_NAMES[r]
    )
    here = points[points["region_code"] == region]
    order = {m: k for k, m in enumerate(NAMES)}
    models = sorted(set(here["model"].unique()), key=lambda m: order.get(m, 99))
    banded = [m for m in models if here.loc[here["model"] == m, "q05"].notna().any()]
    st.markdown("**Close-up**")
    band = st.selectbox("Band of", banded, format_func=lambda m: NAMES.get(m, m))
    default = [m for m in ("lgbm_wls_cqr", "mstl", "rte_d1") if m in models]
    shown = st.multiselect(
        "Medians of", models, default=default, format_func=lambda m: NAMES.get(m, m)
    )
    span = st.date_input("Days (Paris), up to 31", key="bt_span", min_value=first, max_value=last)

start, end = (span[0], span[-1]) if isinstance(span, tuple) and span else (last, last)
end = min(end, start + timedelta(days=30))
sel = here[(here["target_date"].dt.date >= start) & (here["target_date"].dt.date <= end)]
name = D.REGION_NAMES[region]


def mw(x: float) -> str:
    return f"{x:,.0f} MW"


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
    return out.astype({"coverage90": float}).sort_values("mae_mw")


fmt = {"mae_mw": "{:,.0f}", "mape_pct": "{:.2f}", "coverage90": "{:.1%}"}
cols = {
    "mae_mw": "mean miss (MW)",
    "mape_pct": "mean miss (%)",
    "coverage90": "inside 90% band",
}
whole = scores(here)
n_days = here["target_date"].nunique()
# The yardstick: RTE's own forecast where it exists (France), else the Level 1 baseline.
ref = "rte_d1" if "rte_d1" in models else "mstl" if "mstl" in models else None
ref_label = {"rte_d1": "RTE's own forecast", "mstl": "the MSTL baseline"}.get(ref, "")
has = OURS in whole.index and ref in whole.index
if has:
    ours, theirs = whole.loc[OURS], whole.loc[ref]
    ratio = ours["mae_mw"] / theirs["mae_mw"]
    lead = (
        f"{1 - ratio:.0%} smaller errors than {ref_label}"
        if ratio < 1
        else f"errors {ratio:.2f}× those of {ref_label}"
    )
    st.subheader(f"{name}: {lead}, over {n_days:,} days")
    text = (
        f"The reconciled LightGBM missed by **{mw(ours['mae_mw'])}** per half-hour on average; "
        f"{ref_label} missed by **{mw(theirs['mae_mw'])}**"
    )
    if ref == "rte_d1" and "mstl" in whole.index:
        text += f", and the MSTL baseline by {mw(whole.loc['mstl', 'mae_mw'])}"
    text += "."
    if pd.notna(ours["coverage90"]):
        text += (
            f" **{ours['coverage90']:.1%}** of half-hours fell inside its 90% band (target 87-93%)."
        )
    st.markdown(text)
elif OURS in whole.index:
    ours = whole.loc[OURS]
    st.subheader(f"{name}: {mw(ours['mae_mw'])} mean miss per half-hour, over {n_days:,} days")
    text = (
        "That is the reconciled LightGBM's average miss. This archive holds RTE's day-ahead "
        "forecast for France only, so the region has no outside yardstick here."
    )
    if pd.notna(ours["coverage90"]):
        text += (
            f" **{ours['coverage90']:.1%}** of half-hours fell inside its 90% band (target 87-93%)."
        )
    st.markdown(text)
else:
    st.subheader(f"{name}: {n_days:,} days replayed")

bars = whole.reset_index(names="model").assign(label=lambda d: d["model"].map(NAMES))
bars["role"] = bars["model"].map({OURS: "ours", ref: "yardstick"}).fillna("other")
bar = (
    alt.Chart(bars)
    .mark_bar(cornerRadiusEnd=4, height=18)
    .encode(
        x=alt.X("mae_mw:Q", title="Mean miss per half-hour (MW), whole backtest"),
        # whole is sorted best first: keep that order, and the full model names.
        y=alt.Y("label:N", title=None, sort=list(bars["label"]), axis=alt.Axis(labelLimit=320)),
        color=alt.Color(
            "role:N",
            legend=None,
            scale=alt.Scale(
                domain=["ours", "yardstick", "other"],
                range=[COLOURS[OURS], COLOURS.get(ref, ACTUAL), "#bab0ac"],
            ),
        ),
        opacity=alt.condition(alt.datum.role == "other", alt.value(0.55), alt.value(1.0)),
        tooltip=[
            alt.Tooltip("label:N", title="model"),
            alt.Tooltip("mae_mw:Q", title="mean miss (MW)", format=",.0f"),
            alt.Tooltip("mape_pct:Q", title="mean miss (%)", format=".2f"),
            alt.Tooltip("coverage90:Q", title="inside 90% band", format=".1%"),
        ],
    )
)
labels = bar.mark_text(align="left", dx=4).encode(
    text=alt.Text("mae_mw:Q", format=",.0f"), color=alt.value("#8c8c8c"), opacity=alt.value(1)
)
st.altair_chart((bar + labels).properties(height=28 * len(bars) + 60), width="stretch")
with st.expander("The scores as a table"):
    st.dataframe(
        whole.rename(index=NAMES).style.format(fmt, na_rep="-"),
        width="stretch",
        column_config=cols,
    )
with st.expander("How to read these charts & metrics"):
    st.markdown(
        """
- **Walk-forward backtest (no hindsight):** Models never see future demand or future weather
  observations. Actuals here are RTE's **consolidated** measurements (finalised ~3 months after
  real time), unlike the Live Track's provisional (`tr`) feed.
- **Models compared:**
  - *LightGBM, WLS-reconciled, CQR band* — the 23-feature setup on the shadow track,
    combining weather-aware gradient boosting, hierarchical reconciliation (so the 12 regions
    sum consistently to France), and conformal calibration for honest uncertainty intervals.
  - *RTE day-ahead (`prevision_j1`)* — France's grid operator's own official day-ahead forecast
    (national benchmark).
  - *MSTL* — our weather-free statistical baseline; *Same slot last week* — naive persistence.
- **Megawatts (MW), MAE, MAPE & 90% coverage:** 1,000 MW = 1 GW (roughly one nuclear reactor).
  **MAE** is the average absolute miss in MW (lower is better); **MAPE** is the average percentage
  miss. **90% coverage** is the share of 30-minute slots where actual demand landed inside the
  shaded `q05`–`q95` prediction band (target: **87%–93%**).
- **Stress regimes & load anomalies:** Cold snaps, storms (e.g. Storm Ciarán), public holidays,
  and Daylight Saving Time (DST) transitions are the toughest stress regimes for grid forecasting.
  Red triangles mark slots where actual demand broke far outside the 90% band for 2 consecutive
  slots.
- **Nuclear supply detector (bottom section):** Estimates expected nuclear output from reactors
  online and residual demand (consumption minus wind and solar). Large negative z-scores
  (`z <= -4.5` over 6 hours on weekdays) flag unexplained shortfalls such as national strikes,
  river-temperature curtailments, or sudden reactor shutdowns.
        """
    )
with st.expander("How this backtest was run"):
    st.markdown(
        f"Backtest `{summary.get('backtest_id', '?')}`: {cfg.get('start', '?')} to "
        f"{cfg.get('end', '?')}, issued as at D-1 11:00 UTC, refit every "
        f"{cfg.get('refit_months', '?')} months, weather: {cfg.get('weather', '?')}. "
        "Actuals are RTE's consolidated data. Nothing here was seen by the model in advance.\n\n"
        "The LightGBM models use the current feature set (23 features since ADR-0017). The "
        "model issuing live forecasts changes only through the 28-day shadow gate "
        "(ADR-0015), so the live track can lag the best model here. The reconciled LightGBM "
        "makes one quantile model per region, reconciles the medians so the regions add up "
        "to France (WLS), and calibrates each region's band on its own recent errors (CQR)."
    )

st.divider()
m_all = monthly(STORE, RUN, region)
piv = m_all.pivot_table(index="month", columns="model", values="mae_mw", aggfunc="first")
if OURS in piv and ref in piv:
    both = piv[[OURS, ref]].dropna()
    ahead = int((both[OURS] < both[ref]).sum())
    st.subheader(
        f"Month by month: ahead of {'RTE' if ref == 'rte_d1' else 'MSTL'} "
        f"in {ahead} of {len(both)} months"
    )
    worst = piv[OURS].idxmax()
    msg = f"Its hardest month was {worst:%B %Y}, at {mw(piv.loc[worst, OURS])}."
    cov_ours = m_all[m_all["model"] == OURS]["coverage90"].dropna()
    if len(cov_ours):
        on = int(cov_ours.between(0.87, 0.93).sum())
        msg += f" Its band landed inside the 87-93% target in {on} of {len(cov_ours)} months."
    st.markdown(msg)
else:
    st.subheader("Month by month")
st.caption(
    "How forecast error (top) and 90% band calibration (bottom) behave across seasonal stress "
    "regimes. Winter heating peaks naturally carry higher MW error than mild summer months, while "
    "a well-calibrated uncertainty band should stay near the dashed 87%–93% target year-round."
)
m = m_all[m_all["model"].isin(shown or models)]
in_view = [mod for mod in NAMES if mod in set(m["model"])]
color = alt.Color(
    "label:N",
    title=None,
    legend=alt.Legend(orient="bottom", labelLimit=320),
    scale=alt.Scale(
        domain=[NAMES[mod] for mod in in_view], range=[COLOURS[mod] for mod in in_view]
    ),
)
m = m.assign(label=lambda d: d["model"].map(NAMES))
mae = (
    alt.Chart(m)
    .mark_line(point=True)
    .encode(
        x=alt.X("month:T", title=None),
        y=alt.Y("mae_mw:Q", title="Mean miss (MW)"),
        color=color,
        tooltip=["month:T", "label:N", alt.Tooltip("mae_mw:Q", format=",.0f")],
    )
)
st.altair_chart(mae.properties(height=280), width="stretch")
cov = m.dropna(subset=["coverage90"])
if len(cov):
    target = pd.DataFrame({"y": [0.87, 0.93]})
    rule = alt.Chart(target).mark_rule(strokeDash=[3, 3], color=ACTUAL).encode(y="y:Q")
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
            tooltip=["month:T", "label:N", alt.Tooltip("coverage90:Q", format=".1%")],
        )
    )
    st.altair_chart((chart + rule).properties(height=240), width="stretch")
    st.caption(
        "Dashed: the 87-93% target for a 90% band (ADR-0010). RTE and the other point "
        "forecasts have no band. The models shown follow the sidebar's medians."
    )

st.divider()
st.subheader(f"Close-up: {name}, {start} to {end}")
st.caption(
    "Solid grey line: actual consolidated demand. Dashed coloured lines: day-ahead median "
    "forecasts of the selected models. Shaded corridor: 90% prediction band (`q05`–`q95`) of the "
    "band model chosen in the sidebar. Pick the days, the band and the medians in the sidebar, "
    "or select an anomaly below to jump to it."
)
x = alt.X("ts_paris:T", title="Paris time")
b = sel[sel["model"] == band]
area = (
    alt.Chart(b)
    .mark_area(opacity=0.25, color=COLOURS.get(band, ACTUAL))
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
            legend=alt.Legend(orient="bottom", labelLimit=320),
            # The actual is always the same neutral grey, never a model's colour.
            scale=alt.Scale(
                domain=["actual", *[NAMES.get(m, m) for m in shown]],
                range=[ACTUAL, *[COLOURS.get(m, "#bab0ac") for m in shown]],
            ),
        ),
        strokeDash=alt.condition(
            alt.datum.series == "actual", alt.value([1, 0]), alt.value([4, 3])
        ),
        tooltip=["ts_paris:T", "series:N", alt.Tooltip("mw:Q", format=",.0f")],
    )
)
al = alerts(STORE, RUN)
if len(al):
    hit = al[
        (al["region_code"] == region)
        & (al["ts_paris"].dt.date >= start)
        & (al["ts_paris"].dt.date <= end)
    ]
    marks = (
        alt.Chart(hit)
        .mark_point(shape="triangle-up", size=140, filled=True, color="#e45756")
        .encode(
            x=x,
            y="y:Q",
            tooltip=[
                "ts_paris:T",
                "detail:N",
                alt.Tooltip("severity:Q", format=".2f"),
                "incident_id:N",
            ],  # fmt: skip
        )
    )
    chart = area + line + marks
else:
    chart, hit = area + line, al
st.altair_chart(chart.properties(height=400), width="stretch")
st.caption(
    f"Shaded: the 90% band of {NAMES.get(band, band)}. Red triangles: alerts the live rule "
    "raises on the WLS-reconciled LightGBM model (below)."
)

st.markdown("**Scores over these days**")
st.dataframe(scores(sel).rename(index=NAMES).style.format(fmt, na_rep="-"), width="stretch",
             column_config=cols)  # fmt: skip

st.divider()
incidents = D.incident_list(al)
if incidents.empty:
    st.subheader("Anomalies the live alert rule would have raised")
    st.info("No incident list was published with this backtest.")
else:
    span_days = (last - first).days + 1
    st.subheader(
        f"Anomalies: {len(incidents)} incidents the live alert rule would have raised, "
        f"{len(incidents) / span_days * 30:.1f} per 30 days"
    )
    st.markdown(
        "When the actual stays outside the 90% band for 2 half-hours in a row, by at least "
        "one band width, the live rule raises an alert (ADR-0005, ADR-0011). Replayed on the "
        f"reconciled LightGBM over all 13 series, that gives {int(incidents['alerts'].sum())} "
        "alerts; alerts within 2 h of each other, in any region, are one incident. Not all are "
        "false alarms: some are real events, and some are data. **Select a row** to see that "
        "day in the close-up above, in the region hit hardest."
    )
    if st.toggle(f"Only incidents in {D.REGION_NAMES[region]}", value=False):
        target_name = D.REGION_NAMES[region]
        incidents = incidents[
            incidents["regions"]
            .fillna("")
            .map(lambda s: target_name in [p.strip() for p in s.split(",")])
        ]
    view = incidents.reset_index(drop=True)

    def jump() -> None:
        rows = st.session_state["bt_incidents"].selection.rows
        if not rows:
            return
        r = view.iloc[rows[0]]
        day = r["day"].date()
        st.session_state["bt_region"] = r["worst_region_code"]
        st.session_state["bt_span"] = (
            max(first, day - timedelta(days=1)),
            min(last, day + timedelta(days=1)),
        )

    st.dataframe(
        view[
            [
                "start",
                "regions",
                "alerts",
                "severity",
                "side",
                "worst_region",
                "worst_gap_mw",
                "worst_gap_pct",
                "note",
            ]
        ],  # fmt: skip
        key="bt_incidents",
        on_select=jump,
        selection_mode="single-row",
        hide_index=True,
        width="stretch",
        column_config={
            "start": st.column_config.DatetimeColumn("start (Paris)", format="YYYY-MM-DD HH:mm"),
            "severity": st.column_config.NumberColumn("max severity", format="%.2f"),
            "side": st.column_config.TextColumn("vs band"),
            "worst_region": st.column_config.TextColumn("hit hardest"),
            "worst_gap_mw": st.column_config.NumberColumn("actual - median (MW)", format="%+.0f"),
            "worst_gap_pct": st.column_config.NumberColumn("(% of median)", format="%+.0f%%"),
        },
    )


st.divider()
sup_alerts, sup_scores, sup_meta = supply_replay(STORE)
sup = D.supply_incident_list(sup_alerts)
if sup.empty or sup_scores.empty:
    st.subheader("Nuclear supply: unexplained drops in nuclear output")
    st.info("No nuclear supply replay has been published (`gridcast publish-supply-replay`).")
    st.stop()
st.subheader(
    f"Nuclear supply: {len(sup)} unexplained drops in nuclear output, "
    f"{sup['first_day'].min():%Y} to {sup['last_day'].max():%Y}"
)
st.markdown(
    "A demand forecast cannot see the supply side. A second detector asks whether the "
    "nuclear fleet produced what it should have, given the reactors online and the demand "
    "left after wind and solar. A strike or a wave of shutdowns shows up here, not above. "
    "**Select a row** to see it below."
)
st.caption(
    f"The hourly supply detector (ADR-0014, `{sup_meta.get('version')}`) replayed on "
    f"weekdays from {sup_meta.get('first')} to {sup_meta.get('last')}: "
    f"{sup_meta.get('alerts')} days flagged in {len(sup)} incidents. Each day, nuclear "
    "output is modelled from the reactors online (the week's peak) and residual demand "
    "(consumption - wind - solar), refitted on the previous 28 days. A day is flagged when "
    f"the 6-hour mean shortfall reaches {sup_meta.get('k')} robust standard deviations "
    "(z <= -4.5); flagged days less than 36 h apart are one incident. Weekends, holidays and "
    "24 Dec - 2 Jan are not scored. Causes are likely, not labelled."
)
st.session_state.setdefault("bt_supply_pick", sup.loc[0, "incident_id"])


def pick_supply() -> None:
    rows = st.session_state["bt_supply"].selection.rows
    if rows:
        st.session_state["bt_supply_pick"] = sup.loc[rows[0], "incident_id"]


st.dataframe(
    sup[
        [
            "first_day",
            "last_day",
            "days_flagged",
            "z",
            "shortfall_mw",
            "actual_mw",
            "expected_mw",
            "cause",
            "note",
        ]
    ],  # fmt: skip
    key="bt_supply",
    on_select=pick_supply,
    selection_mode="single-row",
    hide_index=True,
    width="stretch",
    column_config={
        "first_day": st.column_config.DateColumn("first day"),
        "last_day": st.column_config.DateColumn("last day"),
        "days_flagged": st.column_config.NumberColumn("days"),
        "z": st.column_config.NumberColumn("lowest z", format="%.1f"),
        "shortfall_mw": st.column_config.NumberColumn("6 h shortfall (MW)", format="%.0f"),
        "actual_mw": st.column_config.NumberColumn("nuclear (MW)", format="%.0f"),
        "expected_mw": st.column_config.NumberColumn("expected (MW)", format="%.0f"),
    },
)

inc = sup[sup["incident_id"] == st.session_state["bt_supply_pick"]].iloc[0]
lo = inc["first_day"] - pd.Timedelta(days=3)
hi = inc["last_day"] + pd.Timedelta(days=4)
win = sup_scores[(sup_scores["ts_paris"] >= lo) & (sup_scores["ts_paris"] < hi)]
st.markdown(
    f"**{inc['first_day']:%d %b %Y}"
    + (f" - {inc['last_day']:%d %b %Y}" if inc["last_day"] != inc["first_day"] else "")
    + f"**: {inc['cause']}"
)
st.caption(
    "Top chart: actual French nuclear generation (solid grey) vs. expected output given reactor "
    "availability and residual demand (dashed blue). Bottom chart: 6-hour rolling shortfall "
    "z-score — crossing below the dashed red line triggers a supply alert."
)
# One time axis for both charts, over the whole window.
xs = alt.X(
    "ts_paris:T", title="Paris time", scale=alt.Scale(domain=[lo.isoformat(), hi.isoformat()])
)
mw = win.melt(id_vars=["ts_paris"], value_vars=["nuclear_mw", "expected_mw"], var_name="series",
              value_name="mw").dropna()  # fmt: skip
mw["series"] = mw["series"].map({"nuclear_mw": "nuclear output", "expected_mw": "expected"})
out_chart = (
    alt.Chart(mw)
    .mark_line()
    .encode(
        x=xs,
        y=alt.Y("mw:Q", title="MW", scale=alt.Scale(zero=False)),
        color=alt.Color(
            "series:N",
            title=None,
            legend=alt.Legend(orient="bottom", labelLimit=320),
            scale=alt.Scale(domain=["nuclear output", "expected"], range=["#8c8c8c", "#4c78a8"]),
        ),
        strokeDash=alt.condition(
            alt.datum.series == "expected", alt.value([4, 3]), alt.value([1, 0])
        ),
        tooltip=["ts_paris:T", "series:N", alt.Tooltip("mw:Q", format=",.0f")],
    )
)
flagged = sup_alerts[sup_alerts["incident_id"] == inc["incident_id"]].assign(
    mw=lambda d: d["actual_mw"]
)
marks = (
    alt.Chart(flagged)
    .mark_point(shape="triangle-down", size=160, filled=True, color="#e45756")
    .encode(x=xs, y="mw:Q", tooltip=["ts_paris:T", alt.Tooltip("z:Q", format=".2f")])
)
st.altair_chart((out_chart + marks).properties(height=320), width="stretch")
# A new segment after every unscored stretch, so the line does not bridge weekends.
zs = win.assign(seg=win["z"].isna().cumsum()).dropna(subset=["z"])
z_chart = (
    alt.Chart(zs)
    .mark_line(color="#4c78a8")
    .encode(
        x=xs,
        y=alt.Y("z:Q", title="z (6 h mean)"),
        detail="seg:N",
        tooltip=["ts_paris:T", alt.Tooltip("z:Q", format=".2f")],
    )
)
threshold = (
    alt.Chart(pd.DataFrame({"z": [-float(sup_meta.get("k", 4.5))]}))
    .mark_rule(color="#e45756", strokeDash=[4, 3])
    .encode(y="z:Q")
)
st.altair_chart((z_chart + threshold).properties(height=180), width="stretch")
st.caption(
    "Red triangles: the first flagged slot of each flagged day. Dashed red line: the alert "
    "threshold. Gaps in z are weekends and holidays, which are not scored."
)
