"""MSTL (daily + weekly seasonality) with a naive trend, refit at every issue.

MSTL is a local model: it is refit on the trailing ``train_weeks`` at each issue time, so
the "model" that gets promoted and exported is this recipe plus its calibration, not a
weights file (ADR-0007).

Choice of trend forecaster, from a 39-day 2025 spot check on national load:
naive trend MAE 1.61 GW vs AutoETS 1.84 GW, at the same cost (the STL decomposition
dominates, about 3 s per fit). MSTL's own intervals are not used: with a naive trend they
covered 62% instead of 90%. Bands come from ``gridcast.models.intervals`` instead.
"""

from __future__ import annotations

import warnings
from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd

from gridcast.timegrid import SLOT


@dataclass(frozen=True)
class MSTLForecaster:
    name = "mstl"
    train_weeks: int = 8
    season_lengths: tuple[int, ...] = field(default=(48, 336))

    def params(self) -> dict:
        p = asdict(self)
        p["season_lengths"] = list(self.season_lengths)
        return p

    def point(self, history: pd.Series, targets: pd.DatetimeIndex) -> np.ndarray:
        from statsforecast.models import MSTL, Naive

        last = history.index.max()
        train = history[history.index > last - pd.Timedelta(weeks=self.train_weeks)]
        if len(train) < 2 * max(self.season_lengths):
            raise ValueError(f"need >= 2 weekly cycles of history, got {len(train)} slots")
        horizon = int((targets.max() - last) / SLOT)
        model = MSTL(season_length=list(self.season_lengths), trend_forecaster=Naive())
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fc = model.forecast(train.to_numpy(dtype=float), h=horizon)["mean"]
        path = pd.Series(fc, index=pd.date_range(last + SLOT, periods=horizon, freq=SLOT))
        return path.reindex(targets).to_numpy(dtype=float)
