"""End-to-end runs of `anzu qc-registration` and `anzu overlay` on synthetic data."""

import json

import pandas as pd
from tests.conftest import sample_entry, write_config
from typer.testing import CliRunner

from anzu import synthetic
from anzu.cli import app

runner = CliRunner()


def test_qc_registration(tmp_path, large_section):
    protein = synthetic.write_protein_image(
        large_section, tmp_path / "p.ome.tif", shift_px=(0.5, 0.0)
    )
    config = write_config(
        tmp_path / "anzu.yaml",
        [sample_entry("A", large_section, protein)],
        qc={"registration": {"tile_um": 40, "max_tiles": 30, "n_workers": 2}},
    )
    result = runner.invoke(app, ["qc-registration", str(config)])
    assert result.exit_code == 0, result.output
    out = tmp_path / "out"
    tiles = pd.read_csv(out / "tables" / "registration_tiles.csv")
    assert 0 < len(tiles) <= 30
    summary = json.loads((out / "results" / "qc_registration.json").read_text())["summaries"]["A"]
    assert abs(summary["mean_dy_um"] - 0.5 * large_section.pixel_size_um) < 0.02
    for name in (
        "registration_shift_map",
        "registration_shift_histogram",
        "registration_example_tiles",
    ):
        assert (out / "figures" / f"{name}.png").is_file()
    for name in ("registration_shift_map", "registration_example_tiles"):
        assert 'id="scale-bar"' in (out / "figures" / f"{name}.svg").read_text(), name
    assert "Registration" in (out / "report.html").read_text()


def test_overlay(tmp_path, large_section):
    protein = synthetic.write_protein_image(large_section, tmp_path / "p.ome.tif")
    config = write_config(tmp_path / "anzu.yaml", [sample_entry("A", large_section, protein)])
    result = runner.invoke(
        app,
        ["overlay", str(config), "--sample", "A", "--center", "150", "150", "--size", "60",
         "--channel", "CD45", "--gene", "PTPRC", "--gene", "KRT8"],
    )  # fmt: skip
    assert result.exit_code == 0, result.output
    assert (tmp_path / "out" / "figures" / "overlay_A_150_150.png").is_file()
    assert 'id="scale-bar"' in (tmp_path / "out" / "figures" / "overlay_A_150_150.svg").read_text()


def test_overlay_unknown_channel(tmp_path, large_section):
    protein = synthetic.write_protein_image(large_section, tmp_path / "p.ome.tif")
    config = write_config(tmp_path / "anzu.yaml", [sample_entry("A", large_section, protein)])
    result = runner.invoke(
        app, ["overlay", str(config), "--sample", "A", "--center", "100", "100", "--channel", "XYZ"]
    )
    assert result.exit_code == 1 and "XYZ" in result.output
