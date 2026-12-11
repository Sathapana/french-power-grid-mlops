# ADR-0009: LightGBM quantile models with honest weather

**Status:** accepted (2026-12-11). Level 2, weekend 5. Calibration, reconciliation and serving: [ADR-0010](0010-calibration-reconciliation-serving.md).

## Model
- **LightGBM**, one booster per quantile (5%, 50%, 95%), 400 rounds, 63 leaves, learning
  rate 0.05. Predicted quantiles are sorted, so they never cross.
- **Scale-free target.** Regions range from 1 to 12 GW and France reaches 90 GW. Every model
  learns `y / scale`, where `scale` is the mean load of days D-9..D-2, and load lags enter as
  the same ratios. One model can then serve all 13 series.
- **Features** (`gridcast/features.py`), all known at D-1 12:00 Paris:
  - calendar: half-hour of day, day of week, day of year, DST day;
  - holidays: public holiday, bridge day ("pont": the Monday before a Tuesday holiday or the
    Friday after a Thursday holiday), day within Christmas week;
  - load: lags of 48 h, 168 h and 336 h as ratios;
  - temperature: the slot's value and D's daily mean (observed in training, honest forecast
    when scoring), plus observed values 168 h earlier and on D-2, and the change against
    168 h.
- Wind and cloud cover are left out for now. Météo-France observations carry no cloud cover,
  so there is nothing to train on before the forecast archive starts in 2024.
- Two set-ups:
  - `lgbm_global`: one model for the 12 regions and France, with the region as a category;
  - `lgbm_national`: France rows only.
  - `lgbm_bottom_up` is France as the sum of the 12 regional medians from `lgbm_global`.

## Backtest protocol
- **Refits** every 3 months, on the 1st of February, May, August and November, from February
  2024 to November 2026: 12 refits, 1,034 scored days.
- **Training data:** Paris dates from 2021-01-01, leaving out the 2020 lockdowns, up to R-2,
  the last complete day at the first issue that uses the model. Temperatures are observed.
- **Scoring:** the frozen model scores every day until the next refit, using the honest
  forecast temperature (ADR-0008).
- **Tracks:** weather is honest. Load inputs and labels are consolidated, so the load track is
  "historical", the same as MSTL's. Live `tr` lags are noisier, and the size of that gap is
  measured by L3 reconciliation.
- `*_cb` variants keep the median and replace the raw quantiles with MSTL's rolling relative
  band (ADR-0007), which separates point accuracy from calibration.
- `tests/test_gbm.py` checks:
  - the training cutoff of each refit;
  - that observed weather of D and D-1 cannot reach the scoring features;
  - that quantiles never cross.

## Results: France, 2024-02-01 .. 2026-11-30, common slots (49,234)
| Model | MAE | MAPE | Pinball | 90% coverage | MAE / RTE |
|---|---|---|---|---|---|
| **lgbm_bottom_up** (sum of regions) | **1,122** | 2.20% | — | — | **0.87** |
| lgbm_global, rolling band | 1,135 | 2.23% | **303** | 0.857 | 0.88 |
| lgbm_global, raw quantiles | 1,135 | 2.23% | 311 | 0.751 | 0.88 |
| lgbm_national, rolling band | 1,156 | 2.28% | 310 | 0.865 | 0.90 |
| RTE day-ahead | 1,284 | 2.61% | — | — | 1.00 |
| MSTL (Level 1) | 1,458 | 2.84% | 399 | 0.873 | 1.14 |
| calendar band | 2,884 | 5.60% | 760 | 0.827 | 2.25 |
| persistence t-168h | 3,092 | 5.88% | 844 | 0.821 | 2.41 |

- The Level 2 bar was a MAE of at most 1.15 × RTE. The weather models pass it with room to
  spare, in every year: 2024 1,087 vs 1,314; 2025 1,179 vs 1,324; 2026 1,148 vs 1,221.
- **One global model beats a France-only model** (1,135 vs 1,156). The regions add
  training data and the scale-free target lets them share it. Summing the regions is better
  still (1,122), a good sign for reconciliation (MinT, weekend 6).
- **The intervals are not calibrated.** Raw quantiles cover 75% instead of 90%: quantile
  boosting is overconfident out of sample. MSTL's rolling band raises that to 86%, still
  under the 87-93% target. Calibration is weekend 6 (conformal, per region).
- The most important features are the 168 h and 48 h load ratios, then day of week, the
  336 h lag, the temperature change against 168 h, and D's mean temperature.

Where RTE still wins (MAE, MW):

| Days | lgbm_global | RTE | MSTL |
|---|---|---|---|
| Winter (Dec-Feb, 209 days) | 1,645 | **1,427** | 2,300 |
| Summer (Jun-Aug, 276 days) | **735** | 1,137 | 909 |
| Public holidays (31) | **1,493** | 2,023 | 1,853 |
| Bridge days (10) | 1,658 | **1,165** | 4,198 |
| Christmas week (18) | 2,361 | **1,836** | 3,322 |

Most of the overall gain comes from summer. In winter RTE is still about 15% better, most
likely through a better temperature response (many stations, smoothed temperature) and
intraday information. Winter is the next target: smoothed temperature, more stations, and
cold-day weighting. Bridge days and Christmas have only 28 days of examples in total.

## Regions (lgbm_global, MAE vs t-168h persistence)
Every region beats persistence by about half: MAPE ranges from 2.8% (Hauts-de-France) to
5.2% (Centre-Val de Loire). There is no RTE regional day-ahead forecast to compare with.
Raw coverage runs from 0.77 to 0.88.

## Not decided here
- **Promotion to the live issuer.** That needs the live weather snapshot in `issue`
  (as of t0), calibrated bands, golden replays with weather, and MinT reconciliation.
  Weekend 6.
- Monthly instead of quarterly refits. A global fit takes about 3 minutes on 1M rows, so
  monthly refits are affordable live; the backtest uses quarterly refits to keep a run near
  40 minutes.
