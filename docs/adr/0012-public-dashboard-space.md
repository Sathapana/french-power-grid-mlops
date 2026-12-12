# ADR-0012: Public dashboard on a Hugging Face Docker Space

**Status:** accepted (2026-12-12). Level 2, weekend 8. Amends ADR-0006 (Space contents).
**Amended 2026-12-12:** a static Space, not a Docker Space; see the amendment at the end.

## Context
ADR-0006 puts the public demo on a free Hugging Face Space. Since weekend 7, the archive on
the Hub holds everything the demo needs:
- issued forecasts for 13 series;
- the `tr` revision log;
- RTE's day-ahead forecast;
- alerts.

What is missing is a page that shows, without any setup, how the issued forecasts did.

## Decision

### 1. Streamlit only, reading only the Hub
- **What runs:** `app/streamlit_app.py` on a Docker Space (`space/Dockerfile`, port 7860,
  uid 1000).
- **What it reads:** `gridcast.dashboard` reads the archive with anonymous Hub calls. It
  never trains or forecasts.
- **FastAPI stays off the Space,** although ADR-0006 planned it there. It runs from the CI
  image and the local Compose stack.
  - The page needs no API: it reads the same files.
  - A second process on a free CPU Space adds a supervisor and a second cold start, for no
    public use.

### 2. What the page shows, and the live-track rule
For one region and one issued day, the page shows:
- the production model's 90% band and median;
- the other models' medians (for example the `mstl-baseline`);
- the actuals and, for France, RTE's day-ahead forecast.

The live scores (MAE, MAPE and 90% coverage per model version and region) cover every issued
slot whose actual is known.
- **Forecasts:** only the latest issue of each (version, day) counts.
- **Actuals:** the revision log's newest value.
- **RTE:** its newest published `prevision_j1`. This is close to, but not exactly, what was
  known at D-1 noon. The caveat is stated here rather than on the page.

The page states the targets (coverage 87–93%, France MAE ≤ 1.15 × RTE). It also says that a
few days of scores are noise, not evidence.

### 3. Read cost
Only the partitions of the window are fetched:
- forecasts and alerts by target date;
- revisions by ingestion date.

A 14-day window reads about 40 files in one snapshot call per table: 5 s from Europe, cached
for 10 minutes. The `days` slider goes up to 30.

### 4. Deployment from `main`, with nothing to click
- **What triggers it:** `.github/workflows/space.yml` runs on any change to the code the
  Space runs.
- **What it pushes:** `scripts/deploy_space.py` stages the Space as one Hub commit and deletes
  files `main` no longer has:
  - `space/Dockerfile` and `space/README.md` at the Space root;
  - `pyproject.toml`, `uv.lock`, `src/gridcast` and `app`.
  The Space then rebuilds itself.
- **Nothing is deployed** until the repository variable `GRIDCAST_SPACE` names the Space. The
  owner creates the public Space deliberately, not as a side effect of a push.
- **CI builds the image** and checks Streamlit's health endpoint against
  `tests/fixtures/api`. `tests/test_dashboard.py` runs the page itself with `AppTest` on a
  synthetic archive.
- **Tests and replays** pin the read time with `GRIDCAST_DASHBOARD_NOW`.

## Consequences
- **Image size:** 2.3 GB, mostly pandas, pyarrow and Streamlit. It is built on the Space, so
  only the first build after a dependency change is slow.
- **Sleep:** the free Space sleeps after 48 h idle and wakes in under a minute (ADR-0006).
- **Rate limits:** anonymous Hub reads share the Space's IP limits. A 10-minute cache per
  window keeps one visitor at one read per table per 10 minutes. A token secret on the Space
  would raise the limit if it ever becomes a problem.

## Amendment (2026-12-12): a static page on a free static Space
**What happened:** the first deploy failed. Hugging Face answered `402 Payment Required`:
hosting a Docker or Gradio Space on the free CPU now needs a PRO subscription, and only
static Spaces remain free. ADR-0006 rules out paid hosting, so the dashboard changed form.

**What the public dashboard is now:**
- One `index.html`, built by `gridcast site` (`gridcast/site.py`) from the same data layer
  (`gridcast/dashboard.py`).
- Pushed to the static Space `GRIDCAST_SPACE` by `collect.yml` every hour, and by
  `space.yml` when the page's code changes.
- The 14-day window is embedded as JSON (MW rounded to integers), about 35 KB today and a
  few hundred KB once the window is full. Plotly.js, loaded from its CDN, draws it in the
  browser.
- The region and day pickers only redraw. The score, alert and precision tables are plain
  HTML, and alert text is escaped.
- A day production did not issue (before its promotion) shows the band of the model that
  did, and says so.

**What it loses against Streamlit:**
- **Freshness:** the page is up to an hour old, where the app read the archive every
  10 minutes. Forecasts change once a day and actuals every hour, so nothing is lost.
- **History:** the window is fixed at 14 days instead of a slider.
- **Alert filter:** there is no "only this region" filter.

**What happens to Streamlit:** its Dockerfile, its deploy script and CI's image build are
removed. The app itself moves to Streamlit Community Cloud (next amendment).

## Amendment (2026-12-12): the Streamlit app on Streamlit Community Cloud, with the backtest
**Why:** the static page covers 14 days. Looking back, at the live track and at the
backtest that chose the production model, needs a server. Streamlit Community Cloud
deploys a Streamlit app from a public GitHub repository for free. It needs no card, which
keeps ADR-0006.

**What the app is now:**
- `app/streamlit_app.py` routes (`st.navigation`) to two pages:
  - **Live track:** the former app.
  - **Backtest 2024-2026:** any region, any span of up to 31 days, every model's median,
    one model's band, and the scores for those days and for the whole backtest. It also
    shows MAE and coverage month by month, against the 87-93% target.
- The backtest comes from `backtests/<run>/` in the archive. `gridcast publish-backtest`
  writes it from the latest LightGBM run:
  - float32 MW and only the columns the page uses;
  - France rows of the models that are in the regional file, kept once (they are identical);
  - 2.8 MB national, 32 MB regional, and `latest.json` naming the run.
- The page holds it with `st.cache_resource`: 2.2 million rows, about 160 MB in memory,
  shared by every session. `st.cache_data` would have pickled and copied it on every rerun,
  about 40 s each. The first load takes about 5 s, and later reruns under a second.

**How the Cloud installs it:**
- Cloud reads `app/requirements.txt`, because it looks in the entrypoint's directory before
  the root's `uv.lock`. That file pins the 7 packages the dashboard needs to uv.lock's
  versions, so no dbt, Prefect or LightGBM.
- The app puts `src/` on the path when `gridcast` is not installed.
- Python 3.12 is the Cloud's default.
- The archive is public, so no secret is needed.
- Tested in a fresh environment with only those packages.

**Limits (Community Cloud's own):**
- **Sleep:** an app with no traffic for 12 hours goes to sleep, and the first visitor
  wakes it.
- **Resources:** about 2.7 GB of memory at most.

**Anomalies in the backtest:** `publish-backtest` also replays the live alert rule over the
production model's backtest (`monitor.replay_backtest`), with the same rule and the same
incident grouping, and writes `incidents.parquet` (223 alerts, 108 incidents).
- Public holidays and DST days are marked, from the dbt seed, at publish time.
- The Backtest page lists the incidents and marks the alerts on the chart.
- Selecting an incident moves the chart to its day and to the region it hit hardest.

**Nuclear supply incidents:** `gridcast publish-supply-replay` replays the nuclear supply
detector (ADR-0014) over the warehouse's national data, 1 January 2022 to the latest day,
with a year of history before each scored day. It writes `backtests/supply/`:
- `alerts.parquet`: 18 days in 12 incidents;
- `scores.parquet`: the actual and expected output, the 6 h residual and z per slot, about
  2 MB;
- `meta.json`.

It needs the warehouse, like the backtests. The Backtest page lists the incidents with
their likely cause from ADR-0014. Selecting one draws actual vs expected nuclear output
and z against the −4.5 threshold, 3 days on either side.

The hourly static page stays the always-on public face and links to the app, deployed at
https://french-gridcast.streamlit.app. Both front ends pick a day's band the same way
(`dashboard.band_version`): production's, or that of the model that issued on a day
production did not.

