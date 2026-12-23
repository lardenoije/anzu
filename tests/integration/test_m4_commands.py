"""End-to-end run of `anzu qc` with channel checks and cell filters, on synthetic data."""

import json

import pandas as pd
from tests.conftest import sample_entry, write_config
from typer.testing import CliRunner

from anzu.cli import app

runner = CliRunner()


def test_qc_after_quantify(tmp_path, xenium_section, protein_image):
    config = write_config(
        tmp_path / "anzu.yaml",
        [sample_entry("A", xenium_section, protein_image)],
        quantify={"n_workers": 1},
        qc={"channels": {"overview_um": 0.25, "n_sample_tiles": 5}},
        protein={"filters": {"top_intensity_percent": 5, "sum_zscore_top_percent": 5}},
    )
    assert runner.invoke(app, ["quantify", str(config)]).exit_code == 0
    result = runner.invoke(app, ["qc", str(config)])
    assert result.exit_code == 0, result.output
    out = tmp_path / "out"
    channels = pd.read_csv(out / "tables" / "qc_channels.csv")
    assert set(channels["channel"]) == set(protein_image.channel_names)
    cells = pd.read_parquet(out / "tables" / "cells_qc.parquet")
    assert len(cells) == len(protein_image.expected_cell_mean)
    assert cells["keep"].equals(cells.filter(like="pass_").all(axis=1))
    filters = pd.read_csv(out / "tables" / "qc_filters.csv", index_col=0)
    assert (
        filters.loc["A", "removed_pass_protein_intensity"]
        == (~cells["pass_protein_intensity"]).sum()
    )
    run = json.loads((out / "run.json").read_text())
    assert run["steps"]["qc"]["cells_removed"]["A"]["n_kept"] == int(cells["keep"].sum())
    for name in ("qc_channel_scores", "qc_channel_maps_A", "qc_rna", "qc_protein_filters"):
        assert (out / "figures" / f"{name}.png").is_file()
    # Figures in tissue coordinates carry a scale bar by default (figures.scale_bar).
    for name in ("qc_channel_maps_A", "qc_rna", "qc_protein_filters", "ids_coverage_map"):
        assert 'id="scale-bar"' in (out / "figures" / f"{name}.svg").read_text(), name
    assert 'id="scale-bar"' not in (out / "figures" / "qc_channel_scores.svg").read_text()
    report = (out / "report.html").read_text()
    assert "Channels" in report and "Cell filters" in report


def test_qc_without_quantify_warns(tmp_path, xenium_section, protein_image):
    config = write_config(
        tmp_path / "anzu.yaml",
        [sample_entry("A", xenium_section, protein_image)],
        qc={"channels": {"overview_um": 0.25, "n_sample_tiles": 5}},
    )
    result = runner.invoke(app, ["qc", str(config)])
    assert result.exit_code == 0, result.output
    assert "run anzu quantify" in result.output
    cells = pd.read_parquet(tmp_path / "out" / "tables" / "cells_qc.parquet")
    assert "pass_protein_intensity" not in cells and "pass_rna_counts" in cells
