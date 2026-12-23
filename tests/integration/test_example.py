"""The README's worked example: `anzu example` writes data that `anzu run` completes on."""

import pandas as pd
import pytest
from typer.testing import CliRunner

from anzu.cli import app

runner = CliRunner()


def test_example_runs_end_to_end(tmp_path):
    folder = tmp_path / "anzu_example"
    result = runner.invoke(app, ["example", str(folder)])
    assert result.exit_code == 0, result.output
    config = folder / "anzu.yaml"
    assert config.exists()

    result = runner.invoke(app, ["run", str(config)])
    assert result.exit_code == 0, result.output
    out = folder / "anzu_output"
    assert (out / "report.html").exists() and (out / "anzu_spatialdata.zarr").exists()
    # The second section's protein image is shifted by (0.3, -0.4) pixels on purpose.
    registration = pd.read_csv(out / "tables" / "qc_registration.csv").set_index("sample_id")
    pixel_um = 0.2125
    assert registration.loc["S2", "median_shift_um"] == pytest.approx(0.5 * pixel_um, abs=0.02)
    assert registration.loc["S1", "median_shift_um"] < 0.01


def test_example_refuses_a_folder_that_is_not_empty(tmp_path):
    (tmp_path / "something.txt").write_text("keep me")
    result = runner.invoke(app, ["example", str(tmp_path)])
    assert result.exit_code == 1
    assert (tmp_path / "something.txt").read_text() == "keep me"
