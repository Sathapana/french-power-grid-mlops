"""Golden replays of the nuclear supply detector (ADR-0014).

Each fixture holds France's half-hourly consumption, nuclear, wind and solar output for the
``supply.NEEDED_DAYS`` before the event day, as the detector would read them live. The
fixtures are cut from the warehouse's latest values (``int_grid_latest``):

    uv run gridcast golden-supply --build
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

from gridcast import supply

FIXTURES = Path(__file__).resolve().parents[3] / "tests" / "fixtures" / "golden_supply"


@dataclass(frozen=True)
class SupplyEvent:
    key: str
    day: date
    description: str
    alert: bool


EVENTS = (
    SupplyEvent(
        "strike_2023_01_19",
        date(2023, 1, 19),
        "Pension-reform strike, first national day: nuclear about 5 GW down for hours",
        True,
    ),
    SupplyEvent(
        "outages_2022_03_14",
        date(2022, 3, 14),
        "Several reactors shut within days (2022 stress-corrosion checks)",
        True,
    ),
    SupplyEvent(
        "weekend_modulation_2024_03_24",
        date(2024, 3, 24),
        "Sunday, deep modulation (15 GW below the weekday level): not scored",
        False,
    ),
    SupplyEvent(
        "ordinary_weekday_2025_03_12",
        date(2025, 3, 12),
        "An ordinary Wednesday",
        False,
    ),
)


def build(events=EVENTS, dsn: str | None = None) -> list[str]:
    import psycopg

    from gridcast import pg

    FIXTURES.mkdir(parents=True, exist_ok=True)
    out = []
    with psycopg.connect(dsn or pg.dsn_from_env()) as conn, conn.cursor() as cur:
        for e in events:
            first = e.day - timedelta(days=supply.NEEDED_DAYS)
            cur.execute(
                f"select {', '.join(supply.COLUMNS)} from intermediate.int_grid_latest "
                "where region_code = 'FR' and paris_date between %s and %s order by ts_utc",
                (first, e.day),
            )
            df = pd.DataFrame(cur.fetchall(), columns=supply.COLUMNS)
            for c in supply.COLUMNS[1:]:
                df[c] = df[c].astype(float)
            path = FIXTURES / f"{e.key}.parquet"
            df.to_parquet(path, index=False)
            out.append(str(path))
    return out


def replay(event: SupplyEvent) -> dict:
    grid = pd.read_parquet(FIXTURES / f"{event.key}.parquet")
    found = supply.detect(grid, days=[event.day])
    return {
        **asdict(event),
        "day": str(event.day),
        "alerts": [
            {"ts_paris": f"{a.ts_utc.tz_convert('Europe/Paris'):%H:%M}", "detail": a.detail}
            for a in found
        ],
        "passed": bool(found) == event.alert,
    }
