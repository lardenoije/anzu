from typer.testing import CliRunner

import anzu
from anzu.cli import app


def test_version_is_set():
    assert anzu.__version__ not in ("", "unknown")


def test_cli_reports_version():
    result = CliRunner().invoke(app, ["--version"])
    assert result.exit_code == 0
    assert anzu.__version__ in result.stdout
