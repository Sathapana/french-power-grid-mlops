# ADR-0014: A nuclear supply detector instead of per-fuel z-scores

**Status:** accepted (2026-12-12). Level 3, weekend 10.

## Context
The plan asked for "a lightweight detector per fuel (robust z-score against a calendar
baseline), as its own alert type", with the 2023 strikes as its golden replay.

Before building it, the pass criterion was checked against France's half-hourly output by
fuel (warehouse, Oct 2021 – Dec 2026). The method was:
- the same-day-type median of the previous 4 days as the baseline;
- a 6-hour mean residual, scaled by its robust spread over 56 days.

| Fuel | Strike days (2023) visible? | z on those days | Ordinary days at z ≤ −3 |
|---|---|---|---|
| Nuclear | yes: 19 Jan −5.1 GW, 7 Mar −4.1 GW (6 h mean) | −1.9 at best | about 20 a year |
| Thermal | 31 Jan −5.7 GW, 7 Mar −4.5 GW | −2.6 at best | 18–49 a year, more since 2024 |
| Hydro | 31 Jan −4.4 GW | −2.7 at best | 10–31 a year |

**The strikes are in the data, but a per-fuel calendar z-score cannot separate them.** Outages,
modulation and dispatch move every fuel as much as a strike does. At any threshold that
flags a strike day, the detector also flags dozens of ordinary days.

## Decision

### 1. Model what nuclear should produce, and score the shortfall (`gridcast.supply`)
```
nuclear(t) ~ a + b·availability(t) + c·(consumption − wind − solar)(t) + d·Saturday + e·Sunday/holiday
```
- **Availability:** the highest output of the 7 days that end 24 h before t, a proxy for the
  reactors online. Residual demand is what nuclear modulates to.
- **Fit:** refitted every day on the 28 days before it, so the score does not depend on
  where the history starts.
- **Score:** the 6-hour mean residual, divided by 1.4826 × its median absolute deviation over
  the previous 56 days.
- **Alert:** one per day, at the first slot with z ≤ −4.5.

### 2. Weekdays only
Weekends, public holidays and 24 Dec – 2 Jan are not scored, and their slots are kept out of
the 6-hour mean and its scale.
- On those days nuclear modulates deeply (up to 15 GW) for market reasons.
- In a first replay with them, every flag except 19 Jan 2023 fell on one of them: Christmas
  Eve, New Year, Easter, Pentecost, spring weekends with high solar.

A drop on those days goes undetected. It is the price of a detector that pages rarely.

### 3. Nuclear only
Thermal and hydro output follow prices and the weather. Their strike-day scores did not
separate from ordinary days with this model either (thermal: 19 Jan scores −0.5 and ranks
213th of 2023's 365 days). Exchanges are an outcome of the market, not a supply fault.

### 4. Replay, and the alert type
On 1,223 weekdays from February 2022 to December 2026, z ≤ −4.5 flags 19 days. With a
36-hour incident window, these form about 13 incidents, 2.7 a year:

| Days flagged | Likely cause | Expected label |
|---|---|---|
| 14–16 Mar 2022 | reactors shut in quick succession (2022 stress-corrosion checks) | `true_outage` |
| 17–19 Jan 2023 | the first national strike day (19th, z −6.5) and the 2 days before | to label |
| 18–19 Jul 2022, 23–24 Jun 2026 | summer heat or river-temperature limits | to label |
| 2022-01-03, 2023-11-06, 2024-11-25, 2025-01-06, 2025-01-27, … | unknown | to label |

Supply alerts:
- **Alert type:** kind `supply_nuclear`, family `supply`, labelled `kind:supply` on GitHub.
- **Fields:** the actual and expected output stand in for the band.
- **Runs:** in the hourly alert job, on the `tr` revision log, which holds about 100 days, so
  scores exist from 18 Nov 2026.
- **Incidents:** run for 36 h instead of 2 h, because a lasting outage scores on consecutive
  days and should be one issue.

**Golden replays** (`gridcast golden-supply`, `tests/fixtures/golden_supply`, 130 days of
history each):

| Event | Result | Expected |
|---|---|---|
| Strike, 19 Jan 2023 | alert (z −6.6) | alert |
| Reactor shutdowns, 14 Mar 2022 | alert (z −7.0) | alert |
| Sunday 24 Mar 2024, 15 GW below the weekday level | not scored | none |
| Wednesday 12 Mar 2025 | none | none |

## Consequences
- **The 2023 strike replay covers only 19 Jan.** The later strike days do not stand out. Their
  action mostly delayed restarts, which the availability proxy absorbs within a week.
- **Unknown flags need labels.** Until labelled, they count as incidents, not false alarms.
  At 2.7 a year, they cost little of the ≤ 2 false alarms a month budget.
- **Supply alerts are national only.** Regional nuclear output exists, but regions host few
  plants, and one reactor trip there is a 0.9–1.5 GW step: a per-plant problem, outside
  this model.

## Correction (2026-12-12): 18 days and 12 incidents, not 19 and 13
**The replay:** the dashboard's replay (`gridcast publish-supply-replay`, ADR-0012) runs the
shipped detector on a year of history before each day scored. From 1 January 2022 to
9 December 2026 it flags **18 days in 12 incidents**. 3 January 2022, listed above, is not
among them.

**Why the difference:** that flag came from a short history. The 56-day scale skips the
days that are not scored (24 Dec - 2 Jan, holidays), so with only `NEEDED_DAYS` (130) of
history the scale for early January is half-filled. 3 January 2022 then scores −4.2; from
7 months of history or more it scores −4.0. The other 18 days are the same either way.

**Consequence for the live job, fixed the same day:** the tr log starts on 1 September
2026 (about 100 days), so the live job scored from 18 November only. Even then, its z
differed from the replay's by up to 0.7, and early January would have been worse.

The live job now scores on 400 days. Consolidated history comes first, and tr covers the
slots after it:
- the months `gridcast reconcile` archives (`consolidated/national_cons_def/`, ADR-0016);
- then a seed, `history/national_supply.parquet`, written once by `gridcast
  seed-supply-history` from the warehouse up to the last consolidated slot (31 August 2026
  21:45 UTC, the slot before the tr log starts). It holds 19,198 slots.

**Checked on the Hub:**
- Live z from 18 November to 9 December matches the replay exactly: largest gap 0.00,
  where it was 0.71 on tr alone.
- The live job can now score from 4 February 2026.
- The hourly check takes about 4 s more (reading the seed, then scoring).
- A test splits the 2022 outages into history and tr. The live path gives the same alert
  as scoring the whole series, while tr alone cannot score.

As `reconcile` archives each month and the tr log grows, the seed matters less and less.


