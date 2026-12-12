"""Alert incidents as GitHub Issues, and their labels back to the Hub (ADR-0013).

- ``open_issues``: every incident in ``alerts/`` of the last few days gets exactly one
  issue. Alerts that join an incident after its issue was opened are added as a comment.
  The function is derived from the archive, not from one alert run, so a failed run is
  repaired by the next one. Hidden markers in the issue body and comments record which
  incident and which alerts each one reports.
- ``sync_labels``: a person labels each issue with one of ``VERDICTS``.
  ``labels/incidents.parquet`` on the Hub is rewritten with one row per issue.
- ``precision``: per month and family, incidents, labelled incidents, false alarms per
  30 days and precision.
"""

from __future__ import annotations

import contextlib
import os
import re
import time
from datetime import timedelta
from typing import Protocol

import httpx
import pandas as pd

from gridcast.dashboard import REGION_NAMES
from gridcast.monitor import ALERTS, family
from gridcast.store import Store, read_parquet, read_parquet_trees, to_parquet_bytes
from gridcast.timegrid import PARIS

TAG = "gridcast-alert"
VERDICTS = {
    "true_outage": ("b60205", "Real load drop or surge: outage, strike, grid event"),
    "weather_regime": ("fbca04", "Real deviation driven by weather the forecast missed"),
    "upstream_data_glitch": ("5319e7", "The data was wrong or late, not the grid"),
    "false_alarm": ("c5def5", "Nothing happened: the rule fired on noise"),
}
LABELS = {
    TAG: ("0e8a16", "Raised by gridcast's hourly alert job"),
    "kind:load": ("1d76db", "Load outside the forecast band"),
    "kind:dq": ("d4c5f9", "Data quality: flat line or missing data"),
    "kind:supply": ("fef2c0", "Nuclear output far below what availability and demand imply"),
    **VERDICTS,
}
LOOKBACK_DAYS = 3
LABELS_PATH = "labels/incidents.parquet"
MARK_INCIDENT = re.compile(r"<!-- gridcast-incident: (\S+) -->")
MARK_ALERTS = re.compile(r"<!-- gridcast-alerts: ([\w,]*) -->")


class Tracker(Protocol):
    def issues(self, label: str = ...) -> list[dict]: ...
    def comments(self, number: int) -> list[dict]: ...
    def create_issue(self, title: str, body: str, labels: list[str]) -> dict: ...
    def comment(self, number: int, body: str) -> dict: ...
    def ensure_labels(self, labels: dict[str, tuple[str, str]]) -> None: ...


class GitHub:
    """The few REST calls the tracker needs (token: the workflow's GITHUB_TOKEN)."""

    def __init__(
        self,
        repo: str | None = None,
        token: str | None = None,
        *,
        max_retries: int = 3,
        backoff: float = 1.0,
    ) -> None:
        self.repo = repo or os.environ["GITHUB_REPOSITORY"]
        token = token or os.environ["GITHUB_TOKEN"]
        self.max_retries = max_retries
        self.backoff = backoff
        self.http = httpx.Client(
            base_url=f"https://api.github.com/repos/{self.repo}",
            headers={
                "Authorization": f"Bearer {token}",
                "Accept": "application/vnd.github+json",
                "X-GitHub-Api-Version": "2022-11-28",
            },
            timeout=30,
        )

    def _request(self, method: str, path: str, **kwargs) -> httpx.Response:
        call = getattr(self.http, method.lower())
        last_exc: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                r = call(path, **kwargs)
            except httpx.TransportError as exc:
                last_exc = exc
                if attempt == self.max_retries:
                    raise
                time.sleep(self.backoff * (2**attempt))
                continue
            if (r.status_code == 429 or 500 <= r.status_code < 600) and attempt < self.max_retries:
                delay = self.backoff * (2**attempt)
                retry_after = r.headers.get("Retry-After")
                if retry_after is not None:
                    with contextlib.suppress(ValueError):
                        delay = max(0.0, float(retry_after))
                time.sleep(delay)
                continue
            r.raise_for_status()
            return r
        assert last_exc is not None
        raise last_exc

    def _get_all(self, path: str, **params) -> list[dict]:
        out, page = [], 1
        while True:
            r = self._request("GET", path, params={**params, "per_page": 100, "page": page})
            batch = r.json()
            out += batch
            if len(batch) < 100:
                return out
            page += 1

    def issues(self, label: str = TAG) -> list[dict]:
        items = self._get_all("/issues", labels=label, state="all")
        return [i for i in items if "pull_request" not in i]

    def comments(self, number: int) -> list[dict]:
        return self._get_all(f"/issues/{number}/comments")

    def create_issue(self, title: str, body: str, labels: list[str]) -> dict:
        return self._request(
            "POST", "/issues", json={"title": title, "body": body, "labels": labels}
        ).json()

    def comment(self, number: int, body: str) -> dict:
        return self._request("POST", f"/issues/{number}/comments", json={"body": body}).json()

    def ensure_labels(self, labels: dict[str, tuple[str, str]]) -> None:
        have = {x["name"] for x in self._get_all("/labels")}
        for name, (color, description) in labels.items():
            if name not in have:
                body = {"name": name, "color": color, "description": description}
                self._request("POST", "/labels", json=body)


# --- issues from incidents --------------------------------------------------------------
def recent_alerts(store: Store, now: pd.Timestamp, days: int = LOOKBACK_DAYS) -> pd.DataFrame:
    today = now.tz_convert(PARIS).date()
    dates = [today - timedelta(days=k) for k in range(days)]
    return read_parquet_trees(store, [f"{ALERTS}date={d:%Y-%m-%d}/" for d in dates])


def _table(alerts: pd.DataFrame) -> str:
    lines = [
        "| Paris time | Region | Kind | Severity | Actual | Band (q05-q95) | Detail |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in alerts.sort_values(["ts_utc", "region_code"]).itertuples():
        band = (
            f"{r.q05:,.0f}-{r.q95:,.0f}"
            if pd.notna(r.q05)
            else (f"expected {r.q50:,.0f}" if pd.notna(r.q50) else "-")
        )
        actual = f"{r.y_mw:,.0f}" if pd.notna(r.y_mw) else "missing"
        lines.append(
            f"| {r.ts_paris:%Y-%m-%d %H:%M} | {REGION_NAMES.get(r.region_code, r.region_code)} "
            f"| {r.kind} | {r.severity:.2f} | {actual} | {band} | {r.detail} |"
        )
    return "\n".join(lines)


def _alert_marker(alerts: pd.DataFrame) -> str:
    return f"<!-- gridcast-alerts: {','.join(sorted(alerts['alert_id']))} -->"


def issue_title(incident: str, alerts: pd.DataFrame) -> str:
    first = alerts.sort_values("ts_utc").iloc[0]
    regions = alerts.drop_duplicates("region_code")["region_code"]
    names = ", ".join(REGION_NAMES.get(r, r) for r in regions)
    fam = family(first["kind"])
    what = {"load": "Load outside the band", "supply": "Nuclear output drop"}.get(
        fam, "Data quality"
    )
    return (
        f"{what}: {names}, {first['ts_paris']:%Y-%m-%d %H:%M} Paris "
        f"(max severity {alerts['severity'].max():.1f})"
    )


def issue_body(incident: str, alerts: pd.DataFrame, space: str | None = None) -> str:
    version = ", ".join(sorted(alerts["model_version"].astype(str).unique()))
    link = (
        f"\n[See the forecast on the dashboard](https://huggingface.co/spaces/{space})\n"
        if space
        else ""
    )
    verdicts = "\n".join(f"- `{k}`: {d}" for k, (_, d) in VERDICTS.items())
    return f"""<!-- gridcast-incident: {incident} -->
Incident `{incident}`, raised by the hourly alert job (ADR-0011). Model: `{version}`.

{_table(alerts)}
{link}
**To label it:** add exactly one of these labels, then close the issue. The nightly sync
copies the label to the archive and counts it in the alert precision (ADR-0013).

{verdicts}

{_alert_marker(alerts)}
"""


def reported(tracker: Tracker, issue: dict) -> set[str]:
    texts = [issue.get("body") or ""]
    if issue.get("comments", 0):
        texts += [c.get("body") or "" for c in tracker.comments(issue["number"])]
    ids: set[str] = set()
    for t in texts:
        for m in MARK_ALERTS.findall(t):
            ids |= {x for x in m.split(",") if x}
    return ids


def open_issues(
    store: Store, tracker: Tracker, now: pd.Timestamp | None = None, space: str | None = None
) -> dict:
    now = pd.Timestamp.now(tz="UTC") if now is None else now
    alerts = recent_alerts(store, now)
    summary = {"incidents": 0, "opened": [], "commented": []}
    if alerts.empty:
        return summary
    tracker.ensure_labels(LABELS)
    by_incident = {}
    for issue in tracker.issues():
        m = MARK_INCIDENT.search(issue.get("body") or "")
        if m:
            by_incident.setdefault(m.group(1), issue)
    for incident, g in alerts.groupby("incident_id"):
        summary["incidents"] += 1
        issue = by_incident.get(incident)
        kind = f"kind:{family(g['kind'].iloc[0])}"
        if issue is None:
            made = tracker.create_issue(
                issue_title(incident, g), issue_body(incident, g, space), [TAG, kind]
            )
            summary["opened"].append({"incident": incident, "issue": made["number"]})
            continue
        fresh = g[~g["alert_id"].isin(reported(tracker, issue))]
        if len(fresh):
            tracker.comment(
                issue["number"],
                f"{len(fresh)} more alert(s) joined this incident:\n\n{_table(fresh)}\n\n"
                f"{_alert_marker(fresh)}\n",
            )
            summary["commented"].append({"incident": incident, "issue": issue["number"]})
    return summary


# --- labels back to the Hub, precision ---------------------------------------------------
LABEL_COLUMNS = [
    "incident_id", "family", "issue_number", "issue_url", "state", "verdict",
    "opened_at_utc", "closed_at_utc", "synced_at_utc",
]  # fmt: skip


def label_rows(issues: list[dict], now: pd.Timestamp) -> pd.DataFrame:
    rows = []
    for i in issues:
        m = MARK_INCIDENT.search(i.get("body") or "")
        if not m:
            continue
        names = {lab["name"] for lab in i.get("labels", [])}
        verdicts = sorted(names & set(VERDICTS))
        verdict = verdicts[0] if len(verdicts) == 1 else ("conflict" if verdicts else None)
        fam = next((k[5:] for k in ("kind:dq", "kind:supply") if k in names), "load")
        rows.append(
            {
                "incident_id": m.group(1),
                "family": fam,
                "issue_number": i["number"],
                "issue_url": i.get("html_url"),
                "state": i.get("state"),
                "verdict": verdict,
                "opened_at_utc": pd.Timestamp(i["created_at"]),
                "closed_at_utc": pd.Timestamp(i["closed_at"]) if i.get("closed_at") else pd.NaT,
                "synced_at_utc": now,
            }
        )
    df = pd.DataFrame(rows, columns=LABEL_COLUMNS)
    return df.sort_values("issue_number").reset_index(drop=True)


def sync_labels(store: Store, tracker: Tracker, now: pd.Timestamp | None = None) -> dict:
    now = pd.Timestamp.now(tz="UTC") if now is None else now
    rows = label_rows(tracker.issues(), now)
    old = read_parquet(store, LABELS_PATH)
    keep = [c for c in LABEL_COLUMNS if c != "synced_at_utc"]
    same = (
        old is not None
        and len(old) == len(rows)
        # Compared as text: a Parquet round trip changes timestamp units and None vs NaN.
        and old[keep].astype(str).reset_index(drop=True).equals(rows[keep].astype(str))
    )
    summary = {
        "issues": len(rows),
        "labelled": int(rows["verdict"].isin(VERDICTS).sum()),
        "changed": not same,
    }
    if not same:
        store.commit({LABELS_PATH: to_parquet_bytes(rows)}, f"labels: {len(rows)} incidents")
    return summary


def precision(labels: pd.DataFrame, by: str = "M") -> pd.DataFrame:
    """Per period and family: incidents, labelled, false alarms, precision, false per 30 d.

    Precision counts labelled incidents only: every verdict but ``false_alarm`` is a true
    detection (the cause differs, the deviation was real). False alarms per 30 days use the
    period's length, so a partial month is not flattered.
    """
    if labels.empty:
        return pd.DataFrame()
    df = labels.assign(
        period=labels["incident_id"]
        .str.extract(r"-(\d{8})T")[0]
        .pipe(pd.to_datetime, format="%Y%m%d")
        .dt.to_period(by)
    )
    rows = []
    for (period, fam), g in df.groupby(["period", "family"]):
        labelled = g[g["verdict"].isin(VERDICTS)]
        false = int((labelled["verdict"] == "false_alarm").sum())
        days = period.end_time.normalize() - period.start_time.normalize()
        rows.append(
            {
                "period": str(period),
                "family": fam,
                "incidents": len(g),
                "labelled": len(labelled),
                "false_alarms": false,
                "precision": 1 - false / len(labelled) if len(labelled) else float("nan"),
                "false_per_30d": false * 30 / (days.days + 1),
            }
        )
    return pd.DataFrame(rows)


# --- drift: one issue per production version (ADR-0015) ---------------------------------
DRIFT_TAG = "gridcast-drift"
MARK_DRIFT = re.compile(r"<!-- gridcast-drift: (\S+) -->")


def drift_issue(tracker: Tracker, report: dict) -> dict:
    """Open an issue when retraining is recommended; later weeks add a comment."""
    tracker.ensure_labels({DRIFT_TAG: ("e99695", "Weekly drift check: retraining recommended")})
    version = report["version"]
    lines = "\n".join(f"- {x}" for x in report["degradation"])
    covariate = "\n".join(f"- {x}" for x in report["covariate_drift"]) or "- none"
    text = (
        f"Week of {report['now_utc'][:10]}: the live error of `{version}` is beyond anything "
        f"the backtest showed, within the same weather regime and season:\n\n{lines}\n\n"
        f"Inputs outside the season's range (covariate drift):\n{covariate}\n\n"
        "Retrain locally (`gridcast backtest-gbm`, `gridcast train-gbm`), commit the card to "
        "`models/challenger/` for its shadow track, then promote it through the gate."
    )
    for issue in tracker.issues(DRIFT_TAG):
        m = MARK_DRIFT.search(issue.get("body") or "")
        if m and m.group(1) == version and issue.get("state") == "open":
            tracker.comment(issue["number"], text)
            return {"commented": issue["number"]}
    made = tracker.create_issue(
        f"Drift: retraining recommended for {version}",
        f"<!-- gridcast-drift: {version} -->\n{text}\n",
        [DRIFT_TAG],
    )
    return {"opened": made["number"]}
