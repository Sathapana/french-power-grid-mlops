"""Alert incidents to GitHub Issues and labels back (ADR-0013), with an in-memory tracker."""

import pandas as pd
import pytest

from gridcast import tracker
from gridcast.store import LocalStore, read_parquet, to_parquet_bytes

NOW = pd.Timestamp("2026-12-12 14:20", tz="UTC")


class FakeTracker:
    def __init__(self):
        self.items, self.notes, self.labels = [], {}, {}

    def issues(self):
        return self.items

    def comments(self, number):
        return self.notes.get(number, [])

    def create_issue(self, title, body, labels):
        n = len(self.items) + 1
        self.items.append(
            {
                "number": n,
                "title": title,
                "body": body,
                "labels": [{"name": x} for x in labels],
                "comments": 0,
                "state": "open",
                "html_url": f"https://github.com/o/r/issues/{n}",
                "created_at": "2026-12-12T14:20:00Z",
                "closed_at": None,
            }
        )
        return self.items[-1]

    def comment(self, number, body):
        self.notes.setdefault(number, []).append({"body": body})
        self.items[number - 1]["comments"] += 1
        return {}

    def ensure_labels(self, labels):
        self.labels.update(labels)


def alert(aid, incident, region, ts, kind="load", sev=1.5):
    t = pd.Timestamp(ts, tz="UTC")
    return {
        "alert_id": aid, "incident_id": incident, "new_incident": True,
        "target_date": pd.Timestamp("2026-12-12"), "region_code": region, "kind": kind,
        "ts_utc": t, "ts_paris": t.tz_convert("Europe/Paris").tz_localize(None),
        "severity": sev, "detail": "above band", "y_mw": 5000.0, "q05": 4000.0,
        "q50": 4200.0, "q95": 4400.0, "model_version": "prod-v1", "detected_at_utc": t,
    }  # fmt: skip


def put(store, rows, stamp):
    store.commit(
        {f"alerts/date=2026-12-12/{stamp}.parquet": to_parquet_bytes(pd.DataFrame(rows))}, "a"
    )


@pytest.fixture
def store(tmp_path):
    return LocalStore(tmp_path)


def test_one_issue_per_incident_and_reruns_are_noops(store):
    put(store, [alert("a1", "load-20261212T1000Z", "53", "2026-12-12 10:00"),
                alert("a2", "load-20261212T1000Z", "52", "2026-12-12 10:30"),
                alert("d1", "dq-20261212T1200Z", "11", "2026-12-12 12:00", "dq_flatline")],
        "1")  # fmt: skip
    gh = FakeTracker()
    out = tracker.open_issues(store, gh, NOW, space="o/space")
    assert len(out["opened"]) == 2 and set(gh.labels) >= set(tracker.VERDICTS)
    load = next(i for i in gh.items if "Bretagne" in i["title"])
    assert "Pays de la Loire" in load["title"] and "kind:load" in str(load["labels"])
    assert "huggingface.co/spaces/o/space" in load["body"]
    again = tracker.open_issues(store, gh, NOW)
    assert again["opened"] == [] and again["commented"] == [] and len(gh.items) == 2


def test_late_alerts_are_a_comment_once(store):
    put(store, [alert("a1", "load-20261212T1000Z", "53", "2026-12-12 10:00")], "1")
    gh = FakeTracker()
    tracker.open_issues(store, gh, NOW)
    put(store, [alert("a3", "load-20261212T1000Z", "28", "2026-12-12 11:30")], "2")
    out = tracker.open_issues(store, gh, NOW)
    assert out["commented"] == [{"incident": "load-20261212T1000Z", "issue": 1}]
    assert "Normandie" in gh.notes[1][0]["body"]
    assert tracker.open_issues(store, gh, NOW)["commented"] == []


def test_no_alerts_no_calls(store):
    gh = FakeTracker()
    assert tracker.open_issues(store, gh, NOW)["incidents"] == 0 and gh.labels == {}


def test_labels_sync_and_precision(store):
    put(store, [alert("a1", "load-20261212T1000Z", "53", "2026-12-12 10:00"),
                alert("a2", "load-20261212T1500Z", "53", "2026-12-12 15:00"),
                alert("d1", "dq-20261212T1200Z", "11", "2026-12-12 12:00", "dq_flatline")],
        "1")  # fmt: skip
    gh = FakeTracker()
    tracker.open_issues(store, gh, NOW)
    by = {tracker.MARK_INCIDENT.search(i["body"]).group(1): i for i in gh.items}
    by["load-20261212T1000Z"]["labels"].append({"name": "weather_regime"})
    by["load-20261212T1500Z"]["labels"].append({"name": "false_alarm"})
    by["load-20261212T1500Z"]["state"] = "closed"
    first = tracker.sync_labels(store, gh, NOW)
    assert first == {"issues": 3, "labelled": 2, "changed": True}
    assert tracker.sync_labels(store, gh, NOW + pd.Timedelta(days=1))["changed"] is False
    labels = read_parquet(store, tracker.LABELS_PATH)
    assert labels.set_index("incident_id").loc["dq-20261212T1200Z", "family"] == "dq"
    p = tracker.precision(labels).set_index("family")
    assert p.loc["load", "precision"] == 0.5 and p.loc["load", "incidents"] == 2
    assert p.loc["load", "false_per_30d"] == pytest.approx(30 / 31)
    assert p.loc["dq", "labelled"] == 0


def test_two_verdicts_are_a_conflict():
    issue = {"number": 1, "body": "<!-- gridcast-incident: load-20261212T1000Z -->",
             "labels": [{"name": "false_alarm"}, {"name": "true_outage"}],
             "created_at": "2026-12-12T10:00:00Z"}  # fmt: skip
    assert tracker.label_rows([issue], NOW)["verdict"].tolist() == ["conflict"]


def test_github_retries_transient_503_and_transport_error():
    import httpx

    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise httpx.ConnectError("transient network blip", request=request)
        if calls == 2:
            return httpx.Response(503, request=request)
        return httpx.Response(200, json=[{"number": 42, "body": ""}], request=request)

    gh = tracker.GitHub("o/r", "tok", max_retries=3, backoff=0.0)
    gh.http = httpx.Client(
        base_url="https://api.github.com/repos/o/r", transport=httpx.MockTransport(handler)
    )
    issues = gh.issues()
    assert calls == 3
    assert len(issues) == 1 and issues[0]["number"] == 42

    # Non-transient 404 is not retried.
    calls_404 = 0

    def handler_404(request: httpx.Request) -> httpx.Response:
        nonlocal calls_404
        calls_404 += 1
        return httpx.Response(404, request=request)

    gh.http = httpx.Client(
        base_url="https://api.github.com/repos/o/r", transport=httpx.MockTransport(handler_404)
    )
    with pytest.raises(httpx.HTTPStatusError):
        gh.issues()
    assert calls_404 == 1
