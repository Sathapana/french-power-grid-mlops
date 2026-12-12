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
