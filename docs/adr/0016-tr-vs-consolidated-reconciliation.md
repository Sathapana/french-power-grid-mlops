# ADR-0016: Reconciling the live (tr) track with RTE's consolidated data

**Status:** accepted (2026-12-12). Level 3, weekend 12. The code is tested on a synthetic
month; the first real month (September 2026) can be reconciled only once ODRÉ publishes it.

## Context
Everything live is judged on `tr`, RTE's real-time figures:
- actuals for the hourly alerts (ADR-0005, ADR-0011);
- scores on the dashboard (ADR-0012);
- the shadow track behind the promotion gate (ADR-0015).

RTE overwrites tr in place, and the collector keeps every vintage it saw (`revisions/`).
RTE later publishes consolidated figures (`eco2mix-*-cons-def`, nature "Données
consolidées"), which are what the backtests were trained and scored on. On 2026-12-12 they
reach 2026-08-31 21:45 UTC. The lag is about 3 months.

The plan asks whether the live track is honest: how far tr is from the truth, and whether
it moves scores or alerts.

## Decision
`gridcast reconcile` (`reconcile.yml`, weekly on Wednesdays) finds every month that meets
both conditions:
- ODRÉ's consolidated data covers its last slot;
- the month has no report yet.

**Cost of a run:** one records call. Each due month adds one export per dataset (about
3,000 national and 18,000 regional rows).

**Output, per month:**
- `consolidated/<dataset>/month=YYYY-MM.parquet`: the consolidated month, archived next to
  the tr log;
- `reports/reconcile/month=YYYY-MM.json`, with the three checks below.

| Check | Compared | Reported, per series |
|---|---|---|
| **Revisions** | First tr value seen and latest tr value, against consolidated | MAE, bias, 95th percentile, MAPE, share of slots revised; also the first-value MAE over "prompt" slots (first seen within 3 h) |
| **Scores** | Every version issued that month, scored on latest tr and on consolidated | MAE and 90% coverage on each, and the MAE gap |
| **Alerts** | Every recorded load alert, re-evaluated with the same rule (ADR-0005) on consolidated actuals | kept, or vanished (with its incident) |

An alert that vanishes is the data's fault, not the grid's. Its incident's verdict label
should be `upstream_data_glitch` (ADR-0013). The report names the incident, but labelling it
stays a human call.

**Month boundaries:** months are Paris calendar months, so October has 31 days plus one hour.
Only half-hour slots are compared, because the alerts and forecasts are on that grid.

## Consequences
- **Earliest report:** the collector started on 2026-12-09, so the first report will be for
  December 2026, due around March 2027.
- **September to November 2026:** a report runs automatically when each month is published,
  because `due_months` starts at 2026-09. It is not a first-publication measure: the
  collector's first run copied the whole tr window at a late vintage. `prompt_slots` says
  how many slots really were first seen promptly, which for those months is almost none.
- **Live track:** if the score gap or vanished alerts turn out to be material, the live track
  can rescore on consolidated data when it arrives. Not done now, because there is no
  evidence yet.
- **Not reconciled:** supply alerts (ADR-0014) and drift (ADR-0015). Supply alerts use the
  production mix, whose revisions this ADR does not track. Drift compares errors measured
  on tr with a reference measured on consolidated data, so a revision bias would show
  there as a small error ratio. The first reports will say how small.
