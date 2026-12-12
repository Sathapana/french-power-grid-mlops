from typer.testing import CliRunner

from gridcast.cli import app


def _issue(tmp_path, target):
    return CliRunner().invoke(
        app, ["issue", "--store", f"local:{tmp_path}", "--model", "tests/fixtures/api/model.json",
              "--target-date", target],
    )  # fmt: skip


def test_too_early_is_a_skip_not_a_failure(tmp_path):
    r = _issue(tmp_path, "2999-01-01")
    assert r.exit_code == 0
    assert "issue skipped: too early" in r.output
    assert "Traceback" not in r.output


def test_issue_refusal_is_one_clear_line(tmp_path):
    r = _issue(tmp_path, "2026-12-10")  # empty archive: no revision log
    assert r.exit_code == 1
    assert "issue refused: no revision log" in r.output
    assert "Traceback" not in r.output


def test_python_m_gridcast_cli_exposes_bottom_commands():
    import os
    import subprocess
    import sys

    # Rich draws boxes in UTF-8; decode as UTF-8 whatever the locale (cp874 on Thai Windows).
    proc = subprocess.run(
        [sys.executable, "-m", "gridcast.cli", "--help"],
        capture_output=True,
        encoding="utf-8",
        env={**os.environ, "PYTHONIOENCODING": "utf-8"},
        check=True,
    )
    for cmd in ("fetch-weather", "load-weather", "weather-snapshot", "backtest-gbm"):
        assert cmd in proc.stdout


def test_log_backtest_dispatches_mstl_and_gbm(tmp_path, monkeypatch):
    import json

    from gridcast import jobs

    calls = []
    monkeypatch.setattr(
        "gridcast.eval.backtest.log_to_mlflow",
        lambda s, d, u: calls.append(("mstl", s["backtest_id"])) or ["r1"],
    )
    monkeypatch.setattr(
        "gridcast.eval.gbm_backtest.log_to_mlflow",
        lambda s, d, u: calls.append(("gbm", s["backtest_id"])) or ["r2"],
    )

    mstl_dir = tmp_path / "mstl"
    mstl_dir.mkdir()
    (mstl_dir / "summary.json").write_text(json.dumps({"backtest_id": "m1"}))
    assert jobs.log_backtest(mstl_dir, "http://localhost:5000") == ["r1"]

    gbm_dir = tmp_path / "gbm"
    gbm_dir.mkdir()
    (gbm_dir / "summary.json").write_text(json.dumps({"kind": "gbm", "backtest_id": "g1"}))
    assert jobs.log_backtest(gbm_dir, "http://localhost:5000") == ["r2"]
    assert calls == [("mstl", "m1"), ("gbm", "g1")]


def test_jobs_load_revisions_uses_read_parquet_tree(tmp_path, monkeypatch):
    import pandas as pd

    from gridcast import jobs, pg
    from gridcast.store import LocalStore, to_parquet_bytes

    store = LocalStore(tmp_path / "archive")
    df = pd.DataFrame(
        {
            "region_code": ["FR"],
            "ts_utc": pd.to_datetime(["2026-12-10 00:00"], utc=True),
            "ingested_at_utc": pd.to_datetime(["2026-12-10 00:20"], utc=True),
            "consommation": [50000.0],
        }
    )
    store.commit({"revisions/national_tr/date=2026-12-10/r.parquet": to_parquet_bytes(df)}, "seed")

    loaded_tables = []
    monkeypatch.setattr(pg, "dsn_from_env", lambda: "postgresql://fake")
    monkeypatch.setattr(
        pg,
        "load_append_idempotent",
        lambda dsn, table, frame: loaded_tables.append((table, len(frame))) or len(frame),
    )

    out = jobs.load_revisions(f"local:{tmp_path / 'archive'}", datasets=("national_tr",))
    assert out == {"raw.odre_national_tr_revisions": 1}
    assert loaded_tables == [("odre_national_tr_revisions", 1)]


def test_verify_card_cli_passes_and_fails(tmp_path):
    import json
    from pathlib import Path

    card_data = json.loads(Path("tests/fixtures/api/model.json").read_text())
    good = tmp_path / "good.json"
    card_data["backtest"]["coverage90"] = 0.90
    good.write_text(json.dumps(card_data))

    r_ok = CliRunner().invoke(app, ["verify-card", "--card", str(good)])
    assert r_ok.exit_code == 0
    assert '"passed": true' in r_ok.output

    bad = tmp_path / "bad.json"
    card_data["backtest"]["coverage90"] = 0.50
    bad.write_text(json.dumps(card_data))

    r_fail = CliRunner().invoke(app, ["verify-card", "--card", str(bad)])
    assert r_fail.exit_code == 1
    assert '"passed": false' in r_fail.output
