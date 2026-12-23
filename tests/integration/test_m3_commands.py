"""End-to-end run of `anzu quantify` on synthetic data."""

import json

import pandas as pd
from tests.conftest import sample_entry, write_config
from typer.testing import CliRunner

from anzu.cli import app

runner = CliRunner()


def test_quantify(tmp_path, xenium_section, protein_image, second_section, second_protein_image):
    config = write_config(
        tmp_path / "anzu.yaml",
        [
            sample_entry("A", xenium_section, protein_image),
            sample_entry("B", second_section, second_protein_image),
        ],
        quantify={"median": True, "n_workers": 1},
    )
    result = runner.invoke(app, ["quantify", str(config)])
    assert result.exit_code == 0, result.output
    out = tmp_path / "out"
    tables = out / "tables"
    mean = pd.read_parquet(tables / "protein_mean.parquet")
    n_cells = len(protein_image.expected_cell_mean) + len(second_protein_image.expected_cell_mean)
    assert len(mean) == 3 * n_cells
    # Both sections have the same cell IDs; the cell keys keep them apart.
    assert mean["cell_key"].is_unique is False  # one row per compartment
    assert mean.groupby("compartment", observed=True)["cell_key"].nunique().eq(n_cells).all()
    for name in ("sd", "median", "saturated", "pixels"):
        assert (tables / f"protein_{name}.parquet").is_file()
    dapi = pd.read_parquet(tables / "qc_dapi_cells.parquet")
    assert len(dapi) == n_cells and dapi["dapi_r"].min() > 0.99
    for name in (
        "quantify_channel_distributions",
        "quantify_compartment_ratio",
        "quantify_dapi_correlation",
    ):
        assert (out / "figures" / f"{name}.png").is_file()
    run = json.loads((out / "run.json").read_text())
    assert run["steps"]["quantify"]["peak_memory"]["main_gb"] > 0
    assert "Protein quantification" in (out / "report.html").read_text()


def test_quantify_without_median(tmp_path, xenium_section, protein_image):
    config = write_config(
        tmp_path / "anzu.yaml",
        [sample_entry("A", xenium_section, protein_image)],
        quantify={"n_workers": 1},
    )
    assert runner.invoke(app, ["quantify", str(config)]).exit_code == 0
    assert not (tmp_path / "out" / "tables" / "protein_median.parquet").exists()
