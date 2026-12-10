from typer.testing import CliRunner

from gridcast.cli import app


def test_issue_refusal_is_one_clear_line(tmp_path):
    r = CliRunner().invoke(
        app, ["issue", "--store", f"local:{tmp_path}", "--model", "tests/fixtures/api/model.json",
              "--target-date", "2999-01-01"],
    )  # fmt: skip
    assert r.exit_code == 1
    assert "issue refused: too early" in r.output
    assert "Traceback" not in r.output
