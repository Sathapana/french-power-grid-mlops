"""Alert rule (ADR-0005): pure functions, shared by golden replays and, from Level 2,
the hourly ``gridcast alert`` job.

- Load alert: the actual is outside the issued 90% band for >= 2 consecutive 30-min
  slots *and* the current slot's severity is >= 1, where severity = exceedance beyond
  the band / band width. It fires on the first slot meeting both. A new load alert is
  suppressed for 2 h after one fires.

  Why the severity floor (ADR-0005 amendment, 2026-12-09): without it, a 90% band leaves
  10% of slots outside by design and errors come in streaks, so the 2-slot rule fired on
  34% of ordinary days in the 2024-2026 backtest (44 alerts per 30 days) and on 4 of 5 DST
  days. With severity >= 1: 0.9 alerts per 30 ordinary days, no DST or holiday alerts,
  and the real cold onset of 18 Nov 2025 still raises 7.
- DQ alert: a flat line (>= 4 identical consecutive values, i.e. 2 h) or a missing
  actual. DQ slots never count towards a load alert, and no load alert fires while a DQ
  condition is active: a frozen feed must not page anyone as a "demand anomaly".
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

MIN_RUN = 2
MIN_SEVERITY = 1.0
COOLDOWN = pd.Timedelta(hours=2)
FLATLINE_SLOTS = 4


@dataclass(frozen=True)
class Alert:
    kind: str  # "load" | "dq_flatline" | "dq_missing"
    ts_utc: pd.Timestamp
    severity: float
    detail: str


def _flatline_mask(y: np.ndarray, n: int = FLATLINE_SLOTS) -> np.ndarray:
    """True for every slot inside a run of >= n identical consecutive values."""
    mask = np.zeros(len(y), bool)
    start = 0
    for i in range(1, len(y) + 1):
        if i == len(y) or not (np.isfinite(y[i]) and y[i] == y[start]):
            if np.isfinite(y[start]) and i - start >= n:
                mask[start:i] = True
            start = i
    return mask


def evaluate(df: pd.DataFrame) -> list[Alert]:
    """Run the rule over one issued forecast joined to actuals.

    ``df`` columns: ``ts_utc``, ``y`` (actual, NaN if missing), ``q05``, ``q95``.
    """
    df = df.sort_values("ts_utc").reset_index(drop=True)
    y = df["y"].to_numpy(float)
    lo, hi = df["q05"].to_numpy(float), df["q95"].to_numpy(float)
    times = list(df["ts_utc"])
    flat = _flatline_mask(y)
    missing = ~np.isfinite(y)
    dq = flat | missing

    alerts: list[Alert] = []
    for kind, mask in (("dq_flatline", flat), ("dq_missing", missing)):
        starts = np.flatnonzero(mask & ~np.r_[False, mask[:-1]])
        for s in starts:
            alerts.append(Alert(kind, times[s], float("nan"), f"{kind} from slot {s}"))

    band_ok = np.isfinite(lo) & np.isfinite(hi)
    outside = ~dq & band_ok & ((y < lo) | (y > hi))
    run = 0
    last_fired: pd.Timestamp | None = None
    for i in range(len(df)):
        run = run + 1 if outside[i] else 0
        if run < MIN_RUN:
            continue
        ts = times[i]
        if last_fired is not None and ts - last_fired < COOLDOWN:
            continue
        width = hi[i] - lo[i]
        excess = (lo[i] - y[i]) if y[i] < lo[i] else (y[i] - hi[i])
        severity = float(excess / width) if width > 0 else (float("inf") if excess > 0 else 0.0)
        if severity < MIN_SEVERITY:
            continue
        side = "below" if y[i] < lo[i] else "above"
        alerts.append(Alert("load", ts, severity, f"{side} band for {run} slots"))
        last_fired = ts
    return sorted(alerts, key=lambda a: a.ts_utc)
