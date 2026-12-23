"""End-to-end runs of `anzu run`, `anzu report` and `anzu export` on synthetic data."""

import json
import os
import shutil
import subprocess
from pathlib import Path

import mudata as md
import numpy as np
import pandas as pd
import pytest
from tests.conftest import sample_entry, write_config
from typer.testing import CliRunner

from anzu.cli import app

runner = CliRunner()
REPO = Path(__file__).resolve().parents[2]
HAVE_R = shutil.which("Rscript") is not None


def _r_packages_available() -> bool:
    """True when R has the packages the Seurat export needs."""
    if not HAVE_R:
        return False
    check = ("q(status = as.integer(!all(sapply(c('Seurat', 'anndataR', 'rhdf5', 'testthat'), "
             "requireNamespace, quietly = TRUE))))")  # fmt: skip
    return subprocess.run(["Rscript", "-e", check], capture_output=True).returncode == 0


@pytest.fixture(scope="module")
def run_config(tmp_path_factory, xenium_section, protein_image, large_section):
    from anzu import synthetic

    tmp = tmp_path_factory.mktemp("m7")
    large_protein = synthetic.write_protein_image(large_section, tmp / "p.ome.tif", seed=3)
    return write_config(
        tmp / "anzu.yaml",
        [sample_entry("A", xenium_section, protein_image),
         sample_entry("B", large_section, large_protein)],
        quantify={"n_workers": 1},
        qc={"channels": {"overview_um": 0.5, "n_sample_tiles": 5},
            "registration": {"n_workers": 1}},
        integration={"n_pcs_rna": 8, "n_pcs_protein": 4},
        channels={"exclude": ["Ki67"]},
        marker_pairs=[{"gene": "PTPRC", "protein": "CD45"}],
        export={"formats": ["seurat", "spatialdata"], "images": "lowres", "image_um": 1.0},
    )  # fmt: skip


def _last_run(out: Path) -> dict:
    run = json.loads((out / "run.json").read_text())
    return {r["step"]: r for r in run["last_run"]["steps"]}


def test_run_then_rerun_skips_unchanged_steps(run_config):
    result = runner.invoke(app, ["run", str(run_config)])
    assert result.exit_code == 0, result.output
    out = run_config.parent / "out"
    steps = _last_run(out)
    for step in ("structures", "proximity"):  # no sample has structures
        assert steps.pop(step)["action"] == "not needed", step
    assert all(r["action"] == "ran" for r in steps.values()), steps
    for name in ("report.html", "anzu.h5mu", "tables/boundaries.parquet",
                 "anzu_spatialdata.zarr", "export/seurat/rna.h5ad",
                 "export/seurat/protein.h5ad", "export/seurat/outlines.h5"):  # fmt: skip
        assert (out / name).exists(), name
    report = (out / "report.html").read_text()
    assert "Run summary" in report and "Exports" in report

    # Nothing changed: only inspect and the report run again.
    result = runner.invoke(app, ["run", str(run_config)])
    assert result.exit_code == 0, result.output
    steps = _last_run(out)
    ran = {s for s, r in steps.items() if r["action"] == "ran"}
    assert ran == {"inspect", "report"}, steps
    assert "skipped" in (out / "report.html").read_text()

    # A clustering setting changed: integrate and the exports rerun, the rest is skipped.
    import yaml

    data = yaml.safe_load(run_config.read_text())
    data["integration"]["leiden_resolution"] = {"rna": 0.8}
    run_config.write_text(yaml.safe_dump(data))
    result = runner.invoke(app, ["run", str(run_config)])
    assert result.exit_code == 0, result.output
    ran = {s for s, r in _last_run(out).items() if r["action"] == "ran"}
    assert ran == {"inspect", "integrate", "export-seurat", "export-spatialdata", "report"}

    # --from reruns that step and everything after it.
    result = runner.invoke(app, ["run", str(run_config), "--from", "agreement"])
    assert result.exit_code == 0, result.output
    ran = {s for s, r in _last_run(out).items() if r["action"] == "ran"}
    assert ran == {"inspect", "agreement", "integrate", "export-seurat", "export-spatialdata",
                   "report"}  # fmt: skip
    result = runner.invoke(app, ["run", str(run_config), "--from", "nonsense"])
    assert result.exit_code == 2


def test_outputs_of_the_run(run_config):
    out = run_config.parent / "out"
    if not (out / "anzu.h5mu").exists():
        runner.invoke(app, ["run", str(run_config)])
    mdata = md.read_h5mu(out / "anzu.h5mu")
    # The file keeps counts and normalized values, not the dense scaled matrix, and no
    # WNN-only graphs when WNN did not run.
    assert "counts" in mdata["rna"].layers and "log1p" not in mdata["rna"].layers
    from scipy import sparse

    assert sparse.issparse(mdata["rna"].X)
    assert "neighbors_l2_connectivities" not in mdata["rna"].obsp

    # Outlines: one cell outline per cell of the QC table, keyed by cell key, in µm.
    from anzu.outlines import read_outlines

    outlines = read_outlines(out / "tables" / "boundaries.parquet")
    qc = pd.read_parquet(out / "tables" / "cells_qc.parquet")
    cells = outlines[outlines["kind"] == "cell"]
    assert set(cells["cell_key"]) == set(qc["cell_key"])
    assert set(outlines["kind"]) == {"cell", "nucleus"}
    only_a = read_outlines(out / "tables" / "boundaries.parquet", sample_id="A", kind="cell")
    assert set(only_a["sample_id"]) == {"A"} and len(only_a) < len(cells)


def test_spatialdata_export_opens(run_config):
    import spatialdata as sd
    from spatialdata.transformations import get_transformation

    out = run_config.parent / "out"
    if not (out / "anzu_spatialdata.zarr").exists():
        runner.invoke(app, ["run", str(run_config)])
    sdata = sd.read_zarr(out / "anzu_spatialdata.zarr")
    assert set(sdata.tables) == {"rna", "protein"}
    assert {"A_cells", "A_nuclei", "B_cells", "B_nuclei"} <= set(sdata.shapes)
    assert {"A_dapi", "A_protein", "B_dapi", "B_protein"} <= set(sdata.images)
    mdata = md.read_h5mu(out / "anzu.h5mu")
    rna = sdata.tables["rna"]
    assert set(rna.obs_names) == set(mdata.obs_names)
    assert "joint_cluster" in rna.obs and "rna_leiden" in rna.obs
    # Every table row points to an outline of its own sample.
    for sample in ("A", "B"):
        rows = rna.obs[rna.obs["sample_id"] == sample]
        assert set(rows["region"]) == {f"{sample}_cells"}
        assert set(rows["instance_key"]) <= set(sdata.shapes[f"{sample}_cells"].index)
    # Images sit in the sample's µm frame: the DAPI covers the same extent as the outlines.
    image = sdata.images["A_dapi"]
    affine = get_transformation(image, to_coordinate_system="A").to_affine_matrix(
        input_axes=("x", "y"), output_axes=("x", "y")
    )
    h, w = image.shape[-2:]
    far_corner = affine @ np.array([w, h, 1.0])
    bounds = sdata.shapes["A_cells"].total_bounds
    assert far_corner[0] >= bounds[2] - 5 and far_corner[1] >= bounds[3] - 5
    assert list(sdata.images["A_protein"].coords["c"].values)[:2] == ["DAPI", "CD45"]


# Skipped without R, except in continuous integration (ANZU_REQUIRE_R), where it must run.
@pytest.mark.skipif(
    not _r_packages_available() and not os.environ.get("ANZU_REQUIRE_R"),
    reason="needs R with Seurat, anndataR, rhdf5 and testthat",
)
def test_seurat_export_builds_in_r(run_config):
    out = run_config.parent / "out"
    if not (out / "anzu_seurat.rds").exists():
        runner.invoke(app, ["run", str(run_config)])
    assert (out / "anzu_seurat.rds").is_file()
    # The R tests (r/tests/testthat) check the object against the h5mu file's numbers,
    # which this side writes to a small JSON file.
    mdata = md.read_h5mu(out / "anzu.h5mu")
    expected = {
        "n_cells": int(mdata.n_obs),
        "cells": list(map(str, mdata.obs_names[:5])),
        "samples": sorted(mdata.obs["sample_id"].astype(str).unique()),
        "genes": int(mdata["rna"].n_vars),
        "channels": list(map(str, mdata["protein"].var_names)),
        "joint_clusters": int(mdata.obs["joint_cluster"].nunique()),
        "first_cell_centroid": [float(mdata.obs["centroid_x_um"].iloc[0]),
                                float(mdata.obs["centroid_y_um"].iloc[0])],
    }  # fmt: skip
    (out / "expected.json").write_text(json.dumps(expected))
    env = {**os.environ, "ANZU_TEST_RDS": str(out / "anzu_seurat.rds"),
           "ANZU_TEST_EXPECTED": str(out / "expected.json")}  # fmt: skip
    done = subprocess.run(
        ["Rscript", "-e", "testthat::test_dir('r/tests/testthat', stop_on_failure = TRUE)"],
        cwd=REPO,
        env=env,
        capture_output=True,
        text=True,
    )
    assert done.returncode == 0, done.stdout + done.stderr
    assert "SKIP 0" in done.stdout and "FAIL 0" in done.stdout, done.stdout  # all R tests ran


def test_report_command_rebuilds_without_running(run_config):
    out = run_config.parent / "out"
    if not (out / "report.html").exists():
        runner.invoke(app, ["run", str(run_config)])
    (out / "report.html").unlink()
    result = runner.invoke(app, ["report", str(run_config)])
    assert result.exit_code == 0, result.output
    assert (out / "report.html").is_file()


def test_export_needs_integrate_first(tmp_path, xenium_section, protein_image):
    config = write_config(tmp_path / "anzu.yaml", [sample_entry("A", xenium_section,
                                                                 protein_image)])  # fmt: skip
    result = runner.invoke(app, ["export", str(config), "--to", "spatialdata"])
    assert result.exit_code == 1 and "run anzu qc" in result.output
    result = runner.invoke(app, ["export", str(config), "--to", "loom"])
    assert result.exit_code == 2


def test_spatialdata_export_with_full_resolution_images(run_config):
    import spatialdata as sd
    import yaml

    from anzu.io.images import TiledImage

    out = run_config.parent / "out"
    if not (out / "anzu.h5mu").exists():
        runner.invoke(app, ["run", str(run_config)])
    data = yaml.safe_load(run_config.read_text())
    data["export"]["images"] = "copy"
    run_config.write_text(yaml.safe_dump(data))
    result = runner.invoke(app, ["export", str(run_config), "--to", "spatialdata"])
    assert result.exit_code == 0, result.output
    sdata = sd.read_zarr(out / "anzu_spatialdata.zarr")
    image = sdata.images["A_protein"]
    scale0 = image["scale0"]["image"] if hasattr(image, "children") else image
    source = TiledImage(data["samples"][0]["protein"]["image"])
    assert scale0.shape[-2:] == source.level_shape(0)
    # The full-resolution copy holds the same pixels as the source image.
    np.testing.assert_array_equal(
        np.asarray(scale0[1, :20, :20]), source.read(0, 20, 0, 20, channel=1)
    )


def test_add_full_resolution_images_after_loading(run_config):
    import spatialdata as sd
    from spatialdata.transformations import get_transformation

    from anzu.export import add_images

    out = run_config.parent / "out"
    if not (out / "anzu_spatialdata.zarr").exists():
        runner.invoke(app, ["run", str(run_config)])
    sdata = sd.read_zarr(out / "anzu_spatialdata.zarr")
    for name in list(sdata.images):
        del sdata.images[name]
    assert add_images(sdata, run_config, samples=["B"]) == ["B_dapi", "B_protein"]
    image = sdata.images["B_protein"]
    full = image["scale0"]["image"] if hasattr(image, "children") else image
    affine = get_transformation(image, to_coordinate_system="B").to_affine_matrix(
        input_axes=("x", "y"), output_axes=("x", "y")
    )
    # On the reference grid, one protein pixel is one Xenium pixel (µm per pixel).
    assert affine[0, 0] == pytest.approx(0.2125, abs=1e-3)
    assert full.shape[0] == len(full.coords["c"]) and "CD45" in list(full.coords["c"].values)
