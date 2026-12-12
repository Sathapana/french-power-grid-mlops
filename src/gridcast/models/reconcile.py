"""Hierarchical reconciliation: France = sum of the 12 regions (ADR-0010).

The global model forecasts the 13 series separately, so its France q50 and the sum of its
regional q50s disagree. Reconciliation projects the 13 base forecasts onto the coherent
subspace:

    y_tilde = S P y_hat,   P = (S' W^-1 S)^-1 S' W^-1

S (13 x 12) stacks a row of ones (France) on the identity (regions). W is the covariance of
the base forecast errors:

- ``ols``: W = I.
- ``wls``: W = diag of the error variances (noisier series move more).
- ``mint``: MinT-shrink (Wickramasuriya, Athanasopoulos & Hyndman, 2019): the sample
  covariance shrunk toward its diagonal with the Schäfer-Strimmer intensity, because 13
  correlated series and a few weeks of errors make the raw covariance close to singular.

W is estimated on the same rolling window as the intervals: the errors of days
D-1-window .. D-2, so a reconciled forecast never uses its own day's actuals.

This is ``hierarchicalforecast``'s MinTrace(method="mint_shrink") arithmetic for a two-level
hierarchy, without its data-frame conventions or a fitted-values pass.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

TOP = "FR"


def summing_matrix(bottom: list[str]) -> np.ndarray:
    return np.vstack([np.ones((1, len(bottom))), np.eye(len(bottom))])


def shrunk_covariance(resid: np.ndarray) -> np.ndarray:
    """Schäfer-Strimmer shrinkage of the error covariance toward its diagonal.

    ``resid``: (n_obs, n_series), no NaNs.
    """
    n = resid.shape[0]
    x = resid - resid.mean(axis=0)
    cov = x.T @ x / (n - 1)
    var = np.maximum(np.diag(cov), 1e-12)
    sd = np.sqrt(var)
    if np.any(np.diag(cov) <= 0):
        return np.diag(var)
    z = x / sd
    corr = z.T @ z / (n - 1)
    # Variance of each sample correlation, from the products of standardized errors.
    w = np.einsum("ki,kj->kij", z, z)
    var_corr = n / (n - 1) ** 3 * ((w - w.mean(axis=0)) ** 2).sum(axis=0)
    off = ~np.eye(cov.shape[0], dtype=bool)
    denom = float((corr[off] ** 2).sum())
    lam = float(np.clip(var_corr[off].sum() / denom, 0.0, 1.0)) if denom > 0 else 1.0
    shrunk = corr * (1 - lam)
    np.fill_diagonal(shrunk, 1.0)
    return shrunk * np.outer(sd, sd)


def projection(W: np.ndarray, S: np.ndarray) -> np.ndarray:
    WiS = np.linalg.solve(W, S)
    return np.linalg.solve(S.T @ WiS, WiS.T)


def weight_matrix(resid: np.ndarray, method: str) -> np.ndarray:
    if method == "ols":
        return np.eye(resid.shape[1])
    if method == "wls":
        return np.diag(np.maximum(resid.var(axis=0, ddof=1), 1e-12))
    if method == "mint":
        return shrunk_covariance(resid)
    raise ValueError(f"unknown reconciliation method {method!r}")


def reconcile_matrix(base: np.ndarray, S: np.ndarray, P: np.ndarray) -> np.ndarray:
    """Rows of ``base`` are (n_slots, 13) in hierarchy order [top, *bottom]."""
    return base @ (S @ P).T


def _wide(points: pd.DataFrame, value: str, order: list[str]) -> pd.DataFrame:
    w = points.pivot_table(index="ts_utc", columns="region_code", values=value, aggfunc="first")
    return w.reindex(columns=order)


def _long(rec: pd.DataFrame) -> pd.DataFrame:
    """Wide (ts_utc x region) reconciled q50 -> long rows, slots with NaN dropped."""
    rec = rec.rename_axis("ts_utc").reset_index()
    long = rec.melt(id_vars="ts_utc", var_name="region_code", value_name="q50_rec")
    return long.dropna(subset=["q50_rec"])


def rolling_reconcile(
    points: pd.DataFrame, bottom: list[str], method: str = "mint", window_days: int = 28
) -> pd.DataFrame:
    """Reconciled q50 for every slot where all 13 series exist; q05/q95 shift with it.

    ``points``: one model, long by region (region_code, ts_utc, target_date, y, q05, q50,
    q95). Days without enough history to estimate W are left out.
    """
    order = [TOP, *bottom]
    S = summing_matrix(bottom)
    yw, fw = _wide(points, "y", order), _wide(points, "q50", order)
    days = points.drop_duplicates("ts_utc").set_index("ts_utc")["target_date"].reindex(fw.index)
    complete = fw.notna().all(axis=1)
    resid = (yw - fw)[complete & yw.notna().all(axis=1)]
    resid_days = days.reindex(resid.index)
    rec = pd.DataFrame(np.nan, index=fw.index, columns=order)
    for d in np.unique(days[complete]):
        d = pd.Timestamp(d)
        cal = resid[
            (resid_days >= d - pd.Timedelta(days=window_days + 1))
            & (resid_days <= d - pd.Timedelta(days=2))
        ].to_numpy()
        if len(cal) < 48 * 7:
            continue
        P = projection(weight_matrix(cal, method), S)
        tgt = complete & (days == d)
        rec.loc[tgt] = reconcile_matrix(fw.loc[tgt].to_numpy(), S, P)
    long = _long(rec)
    out = points.merge(long, on=["ts_utc", "region_code"], how="inner")
    shift = out["q50_rec"] - out["q50"]
    out["q50"] = np.maximum(0.0, out["q50_rec"])
    out["q05"] = np.clip(out["q05"] + shift, 0.0, out["q50"])
    out["q95"] = np.maximum(out["q95"] + shift, out["q50"])
    return out.drop(columns="q50_rec")


def reconcile_frame(points: pd.DataFrame, P: np.ndarray, bottom: list[str]) -> pd.DataFrame:
    """Apply a frozen ``P`` to a long frame of complete slots (the live issuer's path).

    q05/q95 move by the same amount as q50, so the interval keeps its width.
    """
    order = [TOP, *bottom]
    S = summing_matrix(bottom)
    fw = _wide(points, "q50", order)
    if fw.isna().any().any():
        raise ValueError("reconciliation needs all 13 series for every slot")
    rec = pd.DataFrame(
        reconcile_matrix(fw.to_numpy(), S, np.asarray(P)), index=fw.index, columns=order
    )
    long = _long(rec)
    out = points.merge(long, on=["ts_utc", "region_code"], how="left")
    shift = out["q50_rec"] - out["q50"]
    out["q50"] = np.maximum(0.0, out["q50_rec"])
    out["q05"] = np.clip(out["q05"] + shift, 0.0, out["q50"])
    out["q95"] = np.maximum(out["q95"] + shift, out["q50"])
    return out.drop(columns="q50_rec")


def fit_projection(points: pd.DataFrame, bottom: list[str], method: str, window_days: int):
    """P frozen from the last ``window_days`` days of errors (model export)."""
    order = [TOP, *bottom]
    last = points["target_date"].max()
    cal = points[points["target_date"] > last - pd.Timedelta(days=window_days)]
    resid = (_wide(cal, "y", order) - _wide(cal, "q50", order)).dropna()
    return projection(weight_matrix(resid.to_numpy(), method), summing_matrix(bottom))
