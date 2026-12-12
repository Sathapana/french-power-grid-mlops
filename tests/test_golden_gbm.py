"""Golden-event replays of the served LightGBM pipeline (ADR-0011): the alert rule on the
committed forecast of each event day, for France and the 12 regions."""

import pytest

from gridcast.eval import gbm_golden


@pytest.mark.parametrize("event", gbm_golden.EVENTS, ids=lambda e: e.key)
def test_golden_event(event):
    result = gbm_golden.replay(event, gbm_golden.load(event.key))
    assert result.passed, f"{event.key}: {result.reasons} (alerts: {result.alert_times})"


def test_every_series_is_in_every_fixture():
    for e in gbm_golden.EVENTS:
        fx = gbm_golden.load(e.key)
        assert fx.groupby("region_code").size().nunique() == 1, e.key
        assert fx["region_code"].nunique() == 13, e.key
