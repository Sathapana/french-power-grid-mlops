"""French statutory public holidays (metropole) from calendrier.api.gouv.fr (Etalab 2.0).

The endpoint returns about 20 years back and 5 ahead (2006-2031 as of 2026-12) in one keyless
call. It's written to a dbt seed so warehouse builds are offline and reproducible; refresh
it once a year.
"""

from __future__ import annotations

import csv
from pathlib import Path

import httpx

URL = "https://calendrier.api.gouv.fr/jours-feries/metropole.json"


def fetch_holidays(http: httpx.Client | None = None) -> dict[str, str]:
    client = http or httpx.Client(timeout=30, headers={"User-Agent": "gridcast/0.1"})
    r = client.get(URL)
    r.raise_for_status()
    data = r.json()
    if not isinstance(data, dict) or not data:
        raise ValueError("unexpected holidays payload")
    return dict(sorted(data.items()))


def write_seed(holidays: dict[str, str], dest: Path) -> int:
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["holiday_date", "holiday_name"])
        w.writerows(holidays.items())
    return len(holidays)
