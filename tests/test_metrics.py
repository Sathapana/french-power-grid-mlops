import numpy as np
import pytest

from gridcast.eval import metrics


def test_point_metrics():
    y, q = np.array([100.0, 200.0]), np.array([110.0, 180.0])
    assert metrics.mae(y, q) == 15
    assert metrics.mape(y, q) == pytest.approx(10.0)


def test_pinball_is_asymmetric():
    y = np.array([100.0])
    assert metrics.pinball(y, np.array([90.0]), 0.95) == pytest.approx(9.5)  # under: 0.95*10
    assert metrics.pinball(y, np.array([110.0]), 0.95) == pytest.approx(0.5)  # over: 0.05*10


def test_coverage_and_winkler():
    y = np.array([5.0, 15.0])
    lo, hi = np.array([0.0, 0.0]), np.array([10.0, 10.0])
    assert metrics.coverage(y, lo, hi) == 0.5
    # widths 10 each, second misses by 5 -> + 2/0.1 * 5 = 100
    assert metrics.winkler(y, lo, hi) == pytest.approx((10 + 110) / 2)


def test_point_only_model_has_nan_interval_scores():
    y, q = np.array([1.0, 2.0]), np.array([1.0, 2.0])
    nan = np.full(2, np.nan)
    s = metrics.summarize(y, nan, q, nan)
    assert s["mae_mw"] == 0 and np.isnan(s["coverage90"])
