"""LightGBM quantile regressors on the scale-free target (ADR-0009).

One booster per quantile. Quantiles are sorted after prediction so q05 <= q50 <= q95 always
holds (separately trained quantile models can cross).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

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
DEFAULT_TAIL_PARAMS = {
    "num_leaves": 31,
    "min_child_samples": 80,
    "lambda_l2": 3.0,
}


@dataclass
class QuantileGBM:
    num_boost_round: int = 400
    params: dict = field(default_factory=lambda: dict(DEFAULT_PARAMS))
    tail_params: dict = field(default_factory=dict)
    quantiles: tuple[float, ...] = QUANTILES
    seed: int = 0
    early_stopping_rounds: int | None = None
    val_fraction: float = 0.0
    temp_noise_std: float = 0.0
    boosters: dict = field(default_factory=dict, repr=False)

    name = "lgbm"

    def fit(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        sample_weight=None,
        dates: pd.Series | None = None,
    ) -> QuantileGBM:
        import lightgbm as lgb

        ok = y.notna().to_numpy() & np.isfinite(y.to_numpy())
        X_ok = X.loc[ok].copy()
        y_ok = y.loc[ok]
        w_ok = np.asarray(sample_weight)[ok] if sample_weight is not None else None
        d_ok = pd.to_datetime(dates.loc[ok]) if dates is not None else None

        use_val = (
            self.early_stopping_rounds is not None
            and 0.0 < self.val_fraction < 0.5
            and len(X_ok) >= 200
        )
        ds_params = {"feature_pre_filter": False} if self.tail_params else None
        if use_val:
            if d_ok is not None:
                uniq = np.sort(d_ok.unique())
                cutoff = uniq[max(1, int(len(uniq) * (1.0 - self.val_fraction)))]
                is_val = (d_ok >= cutoff).to_numpy()
            elif "region" in X_ok.columns:
                is_val = np.zeros(len(X_ok), dtype=bool)
                for _, grp in X_ok.groupby("region", observed=True):
                    n_val = max(1, int(len(grp) * self.val_fraction))
                    pos = X_ok.index.get_indexer(grp.index[-n_val:])
                    is_val[pos] = True
            else:
                split = int(len(X_ok) * (1.0 - self.val_fraction))
                is_val = np.arange(len(X_ok)) >= split
            tr_mask = ~is_val
            X_tr, y_tr = X_ok.loc[tr_mask].copy(), y_ok.loc[tr_mask]
            X_va, y_va = X_ok.loc[is_val].copy(), y_ok.loc[is_val]
            w_tr = w_ok[tr_mask] if w_ok is not None else None
            w_va = w_ok[is_val] if w_ok is not None else None
            d_tr = d_ok.loc[tr_mask] if d_ok is not None else None
        else:
            X_tr, y_tr = X_ok, y_ok
            w_tr = w_ok
            d_tr = d_ok
            X_va = y_va = w_va = None

        if self.temp_noise_std > 0 and "temp" in X_tr.columns:
            rng = np.random.default_rng(self.seed)
            if d_tr is not None and "region" in X_tr.columns:
                grp_keys = pd.MultiIndex.from_arrays([X_tr["region"].astype(str), d_tr])
                uniq_keys, inv = np.unique(grp_keys, return_inverse=True)
                eps = rng.normal(0.0, self.temp_noise_std, size=len(uniq_keys))[inv]
            else:
                eps = rng.normal(0.0, self.temp_noise_std, size=len(X_tr))
            X_tr["temp"] = X_tr["temp"] + eps
            if "hdd" in X_tr.columns:
                X_tr["hdd"] = np.maximum(15.0 - X_tr["temp"], 0.0)
            if "temp_minus_lag_168h" in X_tr.columns and "temp_lag_168h" in X_tr.columns:
                X_tr["temp_minus_lag_168h"] = X_tr["temp"] - X_tr["temp_lag_168h"]
            if "temp_day_mean" in X_tr.columns:
                if d_tr is not None and "region" in X_tr.columns:
                    X_tr["temp_day_mean"] = (
                        X_tr["temp"].groupby([X_tr["region"].astype(str), d_tr]).transform("mean")
                    )
                else:
                    X_tr["temp_day_mean"] = X_tr["temp_day_mean"] + eps

        data = lgb.Dataset(
            X_tr,
            y_tr,
            weight=w_tr,
            params=ds_params,
            categorical_feature="auto",
            free_raw_data=False,
        )
        val_ds = (
            lgb.Dataset(
                X_va,
                y_va,
                weight=w_va,
                params=ds_params,
                categorical_feature="auto",
                reference=data,
            )
            if X_va is not None
            else None
        )

        for q in self.quantiles:
            extra = self.tail_params if q != 0.5 and self.tail_params else {}
            params = {
                **self.params,
                **extra,
                **({"feature_pre_filter": False} if self.tail_params else {}),
                "objective": "quantile",
                "alpha": q,
                "seed": self.seed,
            }
            callbacks = (
                [lgb.early_stopping(self.early_stopping_rounds, verbose=False)]
                if val_ds is not None
                else None
            )
            self.boosters[q] = lgb.train(
                params,
                data,
                num_boost_round=self.num_boost_round,
                valid_sets=[val_ds] if val_ds is not None else None,
                callbacks=callbacks,
            )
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

    @staticmethod
    def file_name(q: float) -> str:
        return f"q{round(q * 100):02d}.txt"

    def save(self, directory: Path) -> list[Path]:
        """One LightGBM text model per quantile (keeps the pandas categories of ``region``)."""
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        paths = []
        for q, b in self.boosters.items():
            path = directory / self.file_name(q)
            b.save_model(str(path))
            paths.append(path)
        return paths

    @classmethod
    def load(cls, directory: Path, quantiles=QUANTILES) -> QuantileGBM:
        import lightgbm as lgb

        m = cls(quantiles=tuple(quantiles))
        for q in m.quantiles:
            m.boosters[q] = lgb.Booster(model_file=str(Path(directory) / cls.file_name(q)))
        return m
