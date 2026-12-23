"""End-to-end runs of `anzu init`, `anzu inspect` and `anzu qc` on synthetic data."""

import shutil

import numpy as np
import pandas as pd
import pytest
from tests.conftest import sample_entry, write_config
from typer.testing import CliRunner

from anzu.cli import app
from anzu.qc.ids import CELL_TABLE_COLUMNS

runner = CliRunner()


@pytest.fixture
def two_sample_config(
    tmp_path, xenium_section, protein_image, second_section, second_protein_image
):
    return write_config(
        tmp_path / "anzu.yaml",
        [
            sample_entry("A", xenium_section, protein_image),
            sample_entry("B", second_section, second_protein_image),
        ],
    )


def test_init_writes_a_template(tmp_path):
    path = tmp_path / "anzu.yaml"
    assert runner.invoke(app, ["init", str(path)]).exit_code == 0
    assert "clean_patterns" in path.read_text()
    assert runner.invoke(app, ["init", str(path)]).exit_code == 1  # no silent overwrite


def test_invalid_config_exits_with_code_2(tmp_path):
    path = tmp_path / "bad.yaml"
    path.write_text("project: x\n")
    result = runner.invoke(app, ["inspect", str(path)])
    assert result.exit_code == 2 and "required setting is missing" in result.output


def test_inspect(two_sample_config):
    result = runner.invoke(app, ["inspect", str(two_sample_config)])
    assert result.exit_code == 0, result.output
    out = two_sample_config.parent / "out"
    assert (out / "report.html").is_file()
    assert (out / "results" / "inputs.json").is_file()
    assert not (out / "tables").exists()  # inspect reads metadata only
    assert "reference grid" in result.output


def test_qc_builds_the_cell_table(two_sample_config, xenium_section):
    result = runner.invoke(app, ["qc", str(two_sample_config)])
    assert result.exit_code == 0, result.output
    out = two_sample_config.parent / "out"
    cells = pd.read_parquet(out / "tables" / "cells.parquet")
    assert list(cells.columns) == list(CELL_TABLE_COLUMNS)
    n = xenium_section.layout.n_cells
    assert len(cells) == 2 * n
    assert cells["cell_key"].is_unique  # same cell IDs in both samples, distinct keys
    assert (cells["cell_id"][:n].to_numpy() == cells["cell_id"][n:].to_numpy()).all()
    # Synthetic centroids are exact polygon centroids (vertices stored as float32).
    assert cells["centroid_offset_um"].max() < 1e-4
    assert (cells["protein_coverage"] == "inside").all()
    without = sum(p is None for p in xenium_section.layout.nucleus_polygons_um)
    assert (cells.loc[cells["sample_id"] == "A", "n_nuclei"] == 0).sum() == without
    html = (out / "report.html").read_text()
    for text in ("Cell IDs and coordinates", "Inputs", "data:image/png;base64"):
        assert text in html
    for name in ("ids_centroid_offsets", "ids_offset_vectors", "ids_coverage_map"):
        assert (out / "figures" / f"{name}.png").is_file()


def test_qc_detects_shifted_centroids(tmp_path, xenium_section, protein_image):
    # Copy the Xenium folder and move the platform centroids by 3 µm, as a bounding-box
    # corner or a wrong join would.
    copy = tmp_path / "xenium_copy"
    shutil.copytree(xenium_section.path, copy)
    cells = pd.read_parquet(copy / "cells.parquet")
    cells["x_centroid"] += 3.0
    cells.to_parquet(copy / "cells.parquet", index=False)
    entry = sample_entry("A", xenium_section, protein_image)
    entry["transcriptomics"]["path"] = str(copy)
    config = write_config(tmp_path / "anzu.yaml", [entry])
    result = runner.invoke(app, ["qc", str(config)])
    assert result.exit_code == 1
    assert "FAIL" in result.output and "coordinates or IDs do not match" in result.output


def test_qc_flags_cells_outside_a_cropped_protein_image(tmp_path, xenium_section):
    # A protein image covering only the left 45% of the section (the cut runs through a column
    # of cells), placed with an affine matrix.
    from anzu.synthetic import write_ome_tiff

    h, w = xenium_section.image_shape
    ps = xenium_section.pixel_size_um
    path = tmp_path / "left.ome.tif"
    write_ome_tiff(path, np.zeros((1, h, int(w * 0.45)), np.uint16), ["DAPI"], ps)
    csv = tmp_path / "m.csv"
    csv.write_text(f"{ps},0,0\n0,{ps},0\n0,0,1\n")
    entry = {
        "id": "A",
        "transcriptomics": {"path": str(xenium_section.path)},
        "protein": {"image": str(path), "placement": "affine", "transform": str(csv)},
    }
    result = runner.invoke(app, ["qc", str(write_config(tmp_path / "anzu.yaml", [entry]))])
    assert result.exit_code == 0, result.output  # warnings only
    cells = pd.read_parquet(tmp_path / "out" / "tables" / "cells.parquet")
    counts = cells["protein_coverage"].value_counts()
    assert counts["inside"] > 0 and counts["outside"] > 0 and counts.get("partial", 0) > 0
    assert "WARN" in result.output and "outside the protein image" in result.output


def test_unusable_sample_is_reported_not_crashed(tmp_path, xenium_section):
    entry = {
        "id": "A",
        "transcriptomics": {"path": str(xenium_section.path)},
        "protein": {"image": str(tmp_path / "missing.ome.tif")},
    }
    result = runner.invoke(app, ["qc", str(write_config(tmp_path / "anzu.yaml", [entry]))])
    assert result.exit_code == 1
    assert "protein image not found" in result.output and "skipped" in result.output


def test_degenerate_outlines_are_reported_not_fatal(tmp_path, xenium_section, protein_image):
    # Xenium Ranger can write a cell outline with only two distinct vertices (a cell of one or
    # two pixels). spatialdata-io's reader stops on these; anzu must report them instead.
    copy = tmp_path / "xenium_copy"
    shutil.copytree(xenium_section.path, copy)
    for kind in ("cell", "nucleus"):
        table = pd.read_parquet(copy / f"{kind}_boundaries.parquet")
        first = table["label_id"].iloc[0]
        rows = table.index[table["label_id"] == first]
        keep = table.drop(rows[3:])  # three rows left: two points and the closure
        keep.loc[rows[2], ["vertex_x", "vertex_y"]] = keep.loc[rows[0], ["vertex_x", "vertex_y"]]
        keep.to_parquet(copy / f"{kind}_boundaries.parquet", index=False)
    entry = sample_entry("A", xenium_section, protein_image)
    entry["transcriptomics"]["path"] = str(copy)
    result = runner.invoke(app, ["qc", str(write_config(tmp_path / "anzu.yaml", [entry]))])
    assert result.exit_code == 0, result.output
    assert "1 cell outlines and 1 nucleus outlines are degenerate" in result.output
    cells = pd.read_parquet(tmp_path / "out" / "tables" / "cells.parquet")
    first_cell = cells.iloc[0]
    assert not first_cell["has_outline"]
    assert first_cell["protein_coverage"] == "degenerate outline"
    assert cells["has_outline"].sum() == len(cells) - 1
