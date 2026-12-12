"""The public dashboard as one static page (ADR-0012, amended 2026-12-12).

Hugging Face only hosts static Spaces for free, so the dashboard is a single
``index.html`` instead of a Streamlit server. It is rebuilt every hour after the collect
job. It shows the same things the Streamlit app does (``app/streamlit_app.py``, still
runnable locally), from the same data layer (``gridcast.dashboard``):

- the forecast band and medians against the actuals, for each region and target day;
- live scores over the window;
- alerts with their issue and verdict;
- alert precision.

The days are embedded as JSON (MW rounded to integers). Plotly.js draws them in the reader's
browser, and a region or day picker only redraws, so nothing is fetched after the page
loads. The tables are static HTML.
"""

from __future__ import annotations

import html
import json
from datetime import date
from pathlib import Path

import pandas as pd

from gridcast import dashboard as D
from gridcast.timegrid import PARIS

REPO = "https://github.com/Sathapana/french-power-grid-mlops"
ARCHIVE = "https://huggingface.co/datasets/SathapanaC/fr-grid-archive"
PLOTLY = "https://cdn.plot.ly/plotly-2.35.2.min.js"
APP = "https://french-gridcast.streamlit.app"  # Streamlit Community Cloud: history + backtest
NAMES = {"q50": "forecast (median)", "y": "actual", "rte_d1_mw": "RTE day-ahead"}


def _num(s: pd.Series) -> list:
    return [None if pd.isna(v) else round(float(v)) for v in s]


def days_payload(win: D.Window, production: str | None) -> dict:
    """{region: {day: {"t": [...Paris times], "q05"/"q50"/"q95"/<other series>: [...]}}}."""
    out: dict = {}
    if win.forecasts.empty:
        return out
    targets = sorted(win.forecasts["target_date"].dt.date.unique())
    for region in D.REGION_NAMES:
        per = {}
        for target in targets:
            # A day production did not issue (before it was promoted) shows the band of
            # the model that did; its median is then labelled with that version.
            primary = D.band_version(win, target, region, production)
            if primary is None:
                continue
            day = D.day_frame(win, target, region, primary)
            if day.empty or "q50" not in day:
                continue
            series = {"t": [f"{t:%Y-%m-%d %H:%M}" for t in day["ts_paris"]]}
            for c in day.columns:
                if c in ("ts_utc", "ts_paris"):
                    continue
                name = NAMES.get(c, c.replace("q50:", "") if c.startswith("q50:") else c)
                series[name] = _num(day[c])
            series["_band"] = primary
            per[f"{target}"] = series
        if per:
            out[region] = per
    return out


def _table(df: pd.DataFrame, formats: dict, links: dict | None = None) -> str:
    links = links or {}
    head = "".join(f"<th>{html.escape(str(c))}</th>" for c in df.columns)
    rows = []
    for _, r in df.iterrows():
        cells = []
        for c in df.columns:
            v = r[c]
            if c in links:
                cells.append(
                    f'<td><a href="{html.escape(str(v))}">{links[c]}</a></td>'
                    if isinstance(v, str) and v.startswith("https://")
                    else "<td>-</td>"
                )
                continue
            if v is None or (not isinstance(v, str) and pd.isna(v)):
                text = "-"
            elif c in formats:
                text = formats[c].format(v)
            else:
                text = str(v)
            cells.append(f"<td>{html.escape(text)}</td>")
        rows.append("<tr>" + "".join(cells) + "</tr>")
    return f"<table><thead><tr>{head}</tr></thead><tbody>{''.join(rows)}</tbody></table>"


def render(win: D.Window, production: str | None) -> str:
    payload = days_payload(win, production)
    today = win.now.tz_convert(PARIS).date()
    issued = sorted({d for per in payload.values() for d in per})
    default = max([d for d in issued if date.fromisoformat(d) <= today], default=None)
    default = default or (issued[-1] if issued else None)

    scores = D.live_scores(win)
    if scores.empty:
        scores_html = "<p>No issued slot has an actual yet.</p>"
    else:
        s = scores.drop(columns="region_code").sort_values(["model_version", "region"])
        scores_html = _table(s, {"mae_mw": "{:,.0f}", "mape_pct": "{:.2f}", "coverage90": "{:.1%}"})

    if win.alerts.empty:
        alerts_html = "<p>No alert in the window.</p>"
    else:
        al = D.alerts_with_labels(win).sort_values("ts_utc", ascending=False)
        al = al.assign(ts_paris=al["ts_paris"].map(lambda t: f"{t:%Y-%m-%d %H:%M}"))
        cols = ["ts_paris", "region", "kind", "severity", "detail", "incident_id", "verdict",
                "issue_url"]  # fmt: skip
        alerts_html = _table(al[cols], {"severity": "{:.1f}"}, {"issue_url": "open"})

    precision_html = ""
    if not win.labels.empty:
        from gridcast.tracker import precision

        precision_html = (
            "<h2>Alert precision (labelled incidents, all time)</h2>"
            "<p class=note>Target: at most 2 false alarms per 30 days (ADR-0005, ADR-0013).</p>"
            + _table(precision(win.labels), {"precision": "{:.0%}", "false_per_30d": "{:.1f}"})
        )

    data = json.dumps(
        {"days": payload, "names": D.REGION_NAMES, "default": default, "production": production},
        separators=(",", ":"),
    ).replace("</", "<\\/")
    prod = html.escape(production or "none issued in this window")
    return PAGE.format(
        plotly=PLOTLY,
        repo=REPO,
        app=APP,
        archive=ARCHIVE,
        production=prod,
        built=f"{win.now:%Y-%m-%d %H:%M}",
        scores=scores_html,
        alerts=alerts_html,
        precision=precision_html,
        data=data,
    )


SPACE_CARD = Path(__file__).resolve().parents[2] / "space" / "README.md"


def publish(space: str, page: Path) -> str:
    """Create the static Space if needed and replace its page in one commit."""
    from huggingface_hub import CommitOperationAdd, HfApi

    api = HfApi()
    api.create_repo(space, repo_type="space", space_sdk="static", exist_ok=True)
    ops = [CommitOperationAdd("index.html", str(page))]
    if SPACE_CARD.exists():
        ops.append(CommitOperationAdd("README.md", str(SPACE_CARD)))
    info = api.create_commit(space, ops, commit_message="Rebuild the dashboard page",
                             repo_type="space")  # fmt: skip
    return info.commit_url


PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>gridcast: French load, day-ahead</title>
<script src="{plotly}" charset="utf-8"></script>
<style>
  :root {{ color-scheme: light dark; --muted: #6b7280; --line: #d1d5db; }}
  body {{ font: 15px/1.5 system-ui, -apple-system, "Segoe UI", sans-serif; margin: 0 auto;
         max-width: 1180px; padding: 1.5rem 1rem 3rem; }}
  h1 {{ font-size: 1.5rem; margin: 0 0 .25rem; }}
  h2 {{ font-size: 1.15rem; margin: 2rem 0 .5rem; }}
  .note, footer {{ color: var(--muted); font-size: .9rem; }}
  .controls {{ display: flex; gap: 1rem; flex-wrap: wrap; align-items: end; margin: 1rem 0; }}
  label {{ display: flex; flex-direction: column; font-size: .85rem; color: var(--muted); }}
  select {{ font: inherit; padding: .3rem .5rem; min-width: 14rem; }}
  .metrics {{ display: flex; gap: 2.5rem; flex-wrap: wrap; margin: .5rem 0; }}
  .metrics div b {{ display: block; font-size: 1.35rem; font-variant-numeric: tabular-nums; }}
  .scroll {{ overflow-x: auto; }}
  table {{ border-collapse: collapse; font-size: .88rem; font-variant-numeric: tabular-nums; }}
  th, td {{ padding: .3rem .6rem; border-bottom: 1px solid var(--line); text-align: left;
           white-space: nowrap; }}
  #chart {{ height: 420px; }}
  code {{ font-size: .85em; }}
  .app {{ margin: .75rem 0 0; padding: .6rem .8rem; border: 1px solid var(--line);
          border-radius: 6px; }}
</style>
</head>
<body>
<h1>gridcast: day-ahead electricity demand, France and its 12 regions</h1>
<p class="note">Forecasts issued every day at 12:00 Paris for the next day, from data as
known then, scored against RTE's real-time actuals: the live track, nothing is backfilled.
Production model: <code>{production}</code>. Page built {built} UTC, rebuilt every hour.
<a href="{repo}">Code and method</a> &middot; <a href="{archive}">data archive</a>.</p>
<p class="app">Older days and the whole 2024-2026 backtest, every model, any region:
<a href="{app}">open the interactive app</a> <span class="note">(it may take a moment to
wake up)</span>.</p>

<div class="controls">
  <label>Region <select id="region"></select></label>
  <label>Forecast day (Paris) <select id="day"></select></label>
</div>
<div id="empty" class="note" hidden></div>
<div id="chart"></div>
<div class="metrics" id="metrics"></div>
<p class="note" id="bandnote"></p>

<h2>Live scores over the last 14 days</h2>
<p class="note">Every issued slot whose actual is known. The target is 87-93% coverage of the
90% band and a France MAE within 1.15x RTE's. A few days are noise, not evidence.</p>
<div class="scroll">{scores}</div>

<h2>Alerts</h2>
<p class="note">Each incident is a GitHub issue; a person labels it with a verdict
(true_outage, weather_regime, upstream_data_glitch or false_alarm).</p>
<div class="scroll">{alerts}</div>
{precision}

<footer><p>Data: RTE éCO2mix via ODRÉ (Licence Ouverte / Etalab 2.0); weather: Météo-France
(Etalab 2.0) and Open-Meteo (CC BY 4.0). Not affiliated with RTE.</p></footer>

<script id="data" type="application/json">{data}</script>
<script>
const D = JSON.parse(document.getElementById("data").textContent);
const regionSel = document.getElementById("region"), daySel = document.getElementById("day");
const regions = Object.keys(D.names).filter(r => D.days[r]);
for (const r of regions) regionSel.add(new Option(D.names[r], r));
const fmt = v => Math.round(v).toLocaleString("en-US");

function fillDays() {{
  const keep = daySel.value || D.default;
  daySel.length = 0;
  const days = Object.keys(D.days[regionSel.value] || {{}}).sort().reverse();
  for (const d of days) daySel.add(new Option(d, d));
  if (days.includes(keep)) daySel.value = keep;
}}

function draw() {{
  const s = (D.days[regionSel.value] || {{}})[daySel.value];
  const empty = document.getElementById("empty"), metrics = document.getElementById("metrics");
  if (!s) {{
    empty.hidden = false; empty.textContent = "No forecast issued in this window.";
    Plotly.purge("chart"); metrics.innerHTML = ""; return;
  }}
  empty.hidden = true;
  const dark = matchMedia("(prefers-color-scheme: dark)").matches;
  const traces = [
    {{x: s.t, y: s.q95, mode: "lines", line: {{width: 0}}, hoverinfo: "skip", showlegend: false}},
    {{x: s.t, y: s.q05, mode: "lines", line: {{width: 0}}, fill: "tonexty",
      fillcolor: "rgba(59,130,246,0.22)", name: "90% band", hoverinfo: "skip"}},
  ];
  document.getElementById("bandnote").textContent =
    "Shaded: the 90% band (q05-q95) of " + s._band +
    (s._band === D.production ? ", the production model." : " (no production issue that day).");
  const skip = new Set(["t", "q05", "q95", "_band"]);
  for (const [name, y] of Object.entries(s)) {{
    if (skip.has(name)) continue;
    const actual = name === "actual", median = name === "forecast (median)";
    traces.push({{x: s.t, y, name, mode: "lines",
      line: {{width: actual ? 2.5 : 1.8, dash: actual || median ? "solid" : "dot",
             color: actual ? (dark ? "#f3f4f6" : "#111827") : undefined}},
      hovertemplate: "%{{y:,.0f}} MW<extra>" + name + "</extra>"}});
  }}
  Plotly.react("chart", traces, {{
    margin: {{l: 60, r: 10, t: 30, b: 40}}, hovermode: "x unified",
    title: {{text: D.names[regionSel.value] + ", " + daySel.value, x: 0, font: {{size: 15}}}},
    yaxis: {{title: "MW", tickformat: ",.0f"}}, legend: {{orientation: "h", y: -0.15}},
    paper_bgcolor: "rgba(0,0,0,0)", plot_bgcolor: "rgba(0,0,0,0)",
    font: {{color: dark ? "#e5e7eb" : "#111827"}},
  }}, {{responsive: true, displaylogo: false}});
  const idx = s.actual ? s.actual.map((v, i) => v === null ? -1 : i).filter(i => i >= 0) : [];
  if (!idx.length) {{ metrics.innerHTML = "<div>No actual yet for this day.</div>"; return; }}
  const y = s.actual, m = s["forecast (median)"], n = idx.length;
  const mae = idx.reduce((a, i) => a + Math.abs(y[i] - m[i]), 0) / n;
  const inside = idx.filter(i => y[i] >= s.q05[i] && y[i] <= s.q95[i]).length / n;
  metrics.innerHTML = `<div>Slots with an actual<b>${{idx.length}} / ${{s.t.length}}</b></div>` +
    `<div>MAE (median)<b>${{fmt(mae)}} MW</b></div>` +
    `<div>Inside the 90% band<b>${{Math.round(inside * 100)}}%</b></div>`;
}}

regionSel.value = regions.includes("FR") ? "FR" : regions[0];
regionSel.onchange = () => {{ fillDays(); draw(); }};
daySel.onchange = draw;
fillDays(); draw();
</script>
</body>
</html>
"""
