"""LightGBM quantile regressors on the scale-free target (ADR-0009).

One booster per quantile. Quantiles are sorted after prediction so q05 <= q50 <= q95 always
holds (separately trained quantile models can cross).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

QUANTILES = (0.05, 0.5, 0.95)
DEFAULT_PARAMS = {
    "learning_rate": 0.05,
    "num_leaves": 63,
    "min_child_samples": 50,
    "feature_fraction": 0.9,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "lambda_l2": 1.0,
    "verbose": -1,
}


@dataclass
class QuantileGBM:
    num_boost_round: int = 400
    params: dict = field(default_factory=lambda: dict(DEFAULT_PARAMS))
    quantiles: tuple[float, ...] = QUANTILES
    seed: int = 0
    boosters: dict = field(default_factory=dict, repr=False)

    name = "lgbm"

    def fit(self, X: pd.DataFrame, y: pd.Series) -> QuantileGBM:
        import lightgbm as lgb

        ok = y.notna().to_numpy() & np.isfinite(y.to_numpy())
        data = lgb.Dataset(X[ok], y[ok], categorical_feature="auto", free_raw_data=False)
        for q in self.quantiles:
            params = {**self.params, "objective": "quantile", "alpha": q, "seed": self.seed}
            self.boosters[q] = lgb.train(params, data, num_boost_round=self.num_boost_round)
        return self

    def predict(self, X: pd.DataFrame) -> pd.DataFrame:
        if not self.boosters:
            raise RuntimeError("fit first")
        preds = np.column_stack([self.boosters[q].predict(X) for q in self.quantiles])
        preds.sort(axis=1)
        return pd.DataFrame(
            preds, index=X.index, columns=[f"q{round(q * 100):02d}" for q in self.quantiles]
        )

    def importance(self, q: float = 0.5) -> pd.Series:
        b = self.boosters[q]
        return pd.Series(b.feature_importance("gain"), index=b.feature_name()).sort_values(
            ascending=False
        )
