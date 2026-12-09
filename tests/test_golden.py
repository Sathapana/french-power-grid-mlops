"""Golden-event replays (ADR-0007): the forecaster plus the alert rule on real days.

Fixtures are committed slices of the warehouse (`gridcast golden --build`); each replay
refits MSTL once, so this module takes a few seconds per event.
"""

import pytest

from gridcast.eval import golden


@pytest.mark.parametrize("event", golden.EVENTS, ids=lambda e: e.key)
def test_golden_event(event):
    history, band = golden.load_fixture(event)
    result = golden.replay(event, history, band)
    assert result.passed, (
        f"{event.key}: {result.reasons} (alerts: {golden.alert_times(event, history, band)})"
    )
