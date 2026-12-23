"""Runs on protein images without transcriptomics, with cells from outline files.

The reference for what the results should be is a run on the same sections with their Xenium
folder: the same cells on the same pixels must give the same protein values and clusters.
"""

import json
import os
import subprocess

import mudata as md
import numpy as np
import pandas as pd
import pytest
import spatialdata as sd
import tifffile
from tests.conftest import sample_entry, write_config
from tests.integration.test_m7_commands import _r_packages_available
from tests.integration.test_modalities import SMALL, _last_run, _rna_only
from typer.testing import CliRunner

from anzu import synthetic
from anzu.cli import app
from anzu.synthetic import write_cell_outlines, write_protein_image, write_structure_image

runner = CliRunner()

#: No RNA filters, so a run with transcriptomics keeps the same cells as one without.
NO_RNA_FILTERS = {"filters": {"min_counts": 0, "min_genes": 0, "max_control_fraction": None}}


def with_seurat() -> bool:
    """Whether the Seurat part runs: R is installed, or it is required (CI)."""
    return _r_packages_available() or bool(os.environ.get("ANZU_REQUIRE_R"))


def run(config, command="run", *options):
    """Run an anzu command that must succeed, and return the output folder."""
    result = runner.invoke(app, [command, str(config), *options])
    assert result.exit_code == 0, result.output
    return config.parent / "out"


def r_numbers(rds, code):
    """Run R code on the Seurat object ``obj`` and return what it prints, as text items."""
    script = f"suppressPackageStartupMessages(library(Seurat)); obj <- readRDS('{rds}'); {code}"
    done = subprocess.run(["Rscript", "-e", script], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    return done.stdout.split()


@pytest.fixture(scope="module")
def sections(tmp_path_factory):
    """Two sections with a Xenium folder, a protein image and their cells as GeoJSON."""
    folder = tmp_path_factory.mktemp("sections")
    out = {}
    for name, seed in (("A", 21), ("B", 22)):
        layout = synthetic.make_layout(20, 20, fraction_without_nucleus=0.1, seed=seed)
        xenium = synthetic.write_xenium(layout, folder / f"xenium_{name}", seed=seed)
        protein = write_protein_image(xenium, folder / f"{name}.ome.tif", noise_sd=20, seed=seed)
        outlines = write_cell_outlines(layout, folder / f"{name}.geojson")
        out[name] = (xenium, protein, outlines)
    return out


def protein_only(name, sections, **cells):
    """A sample entry without transcriptomics."""
    _, protein, outlines = sections[name]
    return {"id": name, "protein": {"image": str(protein.path)},
            "cells": cells or {"polygons": str(outlines)}}  # fmt: skip


@pytest.fixture(scope="module")
def protein_run(tmp_path_factory, sections):
    """A complete protein-only run of both sections."""
    formats = ["spatialdata", "seurat"] if with_seurat() else ["spatialdata"]
    config = write_config(
        tmp_path_factory.mktemp("protein_only") / "anzu.yaml",
        [protein_only("A", sections), protein_only("B", sections)],
        export={"formats": formats, "images": "lowres", "image_um": 1.0},
        **SMALL,
    )
    return config, run(config)


def test_same_results_as_with_transcriptomics(tmp_path, sections, protein_run):
    _, out = protein_run
    paired = run(write_config(
        tmp_path / "anzu.yaml",
        [sample_entry(name, *sections[name][:2]) for name in "AB"],
        rna=NO_RNA_FILTERS, **SMALL,
    ))  # fmt: skip
    # Intensities: the GeoJSON has two decimals of a pixel, so a pixel whose center lies on
    # an outline can change sides; most cells have exactly the same pixels.
    mean = pd.read_parquet(out / "tables" / "protein_mean.parquet")
    paired_mean = pd.read_parquet(paired / "tables" / "protein_mean.parquet")
    for column in ("cell_key", "compartment"):  # one row per cell and compartment
        assert list(mean[column]) == list(paired_mean[column])
    values = mean.select_dtypes("number").columns
    a, b = mean[values].to_numpy(float), paired_mean[values].to_numpy(float)
    np.testing.assert_array_equal(np.isnan(a), np.isnan(b))
    same = np.isclose(a, b, rtol=1e-6, equal_nan=True).all(axis=1)
    assert same.mean() > 0.7
    # One pixel can matter where a dark compartment of a small cell touches a bright one.
    assert np.nanquantile(np.abs(a / b - 1), 0.99) < 0.05
    # Filters and clusters: the same cells are kept, in the same protein clusters.
    qc, paired_qc = (pd.read_parquet(p / "tables" / "cells_qc.parquet").set_index("cell_key")
                     for p in (out, paired))  # fmt: skip
    assert (qc["keep"] == paired_qc["keep"]).mean() > 0.99
    from sklearn.metrics import adjusted_rand_score

    clusters, paired_clusters = (pd.read_parquet(p / "tables" / "clusters.parquet")
                                 for p in (out, paired))  # fmt: skip
    both = clusters.merge(paired_clusters, on="cell_key")
    ari = adjusted_rand_score(both["protein:leiden_x"], both["protein:leiden_y"])
    assert ari > 0.9


def test_steps_tables_and_report(protein_run):
    _, out = protein_run
    steps = _last_run(out)
    not_needed = {"qc-registration", "agreement", "structures", "proximity"}
    assert {s for s, r in steps.items() if r["action"] == "not needed"} == not_needed
    assert all(r["action"] == "ran" for s, r in steps.items() if s not in not_needed)

    qc = pd.read_parquet(out / "tables" / "cells_qc.parquet")
    assert not any("rna" in c for c in qc.columns) and (qc["cell_area_um2"] > 0).all()
    mdata = md.read_h5mu(out / "anzu.h5mu")
    assert list(mdata.mod) == ["protein"] and mdata.n_obs == int(qc["keep"].sum())
    assert "joint_cluster" not in mdata.obs
    assert mdata["protein"].obs["leiden"].nunique() > 2

    figures = {p.stem for p in (out / "figures").glob("*.png")}
    assert {"ids_coverage_map", "integration_spatial", "quantify_channel_distributions"} <= figures
    # Nothing to compare with: no centroids from the platform, no second DAPI image, no RNA.
    assert not figures & {"ids_centroid_offsets", "quantify_dapi_correlation", "qc_rna"}
    report = (out / "report.html").read_text()
    assert "Fit to the nuclear stain" in report and "A.geojson" in report
    for absent in ("Xenium version", "Median offset (µm)", "Median DAPI r per cell", "nan%"):
        assert absent not in report, absent
    assert ("Registration, RNA and protein agreement: no sample has both transcriptomics data "
            "and a protein image.") in report  # fmt: skip


def test_exports(protein_run):
    config, out = protein_run
    n_cells = md.read_h5mu(out / "anzu.h5mu").n_obs
    sdata = sd.read_zarr(out / "anzu_spatialdata.zarr")
    assert set(sdata.tables) == {"protein"} and sdata.tables["protein"].n_obs == n_cells
    assert {"A_cells", "A_nuclei", "B_cells", "B_nuclei"} == set(sdata.shapes)
    # The nuclear stain is a channel of the protein image, not an image of its own.
    assert set(sdata.images) == {"A_protein", "B_protein"}
    from anzu.export import add_images

    assert add_images(sdata, config, samples=["A"]) == ["A_protein"]
    if not with_seurat():
        pytest.skip("needs R with Seurat, anndataR, rhdf5 and testthat")
    code = ("cat(ncol(obj), Assays(obj), DefaultAssay(obj), Images(obj), "
            "identical(as.character(Idents(obj)), as.character(obj$protein_leiden)), "
            "ncol(subset(obj, subset = sample_id == 'B')))")  # fmt: skip
    n, assays, default, fov_a, fov_b, idents, n_b = r_numbers(out / "anzu_seurat.rds", code)
    assert (int(n), assays, default) == (n_cells, "protein", "protein")
    assert (fov_a, fov_b, idents) == ("fov_A", "fov_B", "TRUE")
    assert 0 < int(n_b) < n_cells


def test_rna_sections_and_protein_sections_in_one_run(tmp_path, sections):
    """No sample has both modalities, so no table has every cell."""
    formats = ["spatialdata", "seurat"] if with_seurat() else ["spatialdata"]
    out = run(write_config(
        tmp_path / "anzu.yaml", [_rna_only("A", sections["A"][0]), protein_only("B", sections)],
        export={"formats": formats}, **SMALL,
    ))  # fmt: skip
    mdata = md.read_h5mu(out / "anzu.h5mu")
    assert set(mdata["rna"].obs_names.str.split(":").str[0]) == {"A"}
    assert mdata["rna"].n_obs + mdata["protein"].n_obs == mdata.n_obs
    assert "joint_cluster" not in mdata.obs
    if "seurat" in formats:
        # A protein cell's outline must be that of the same cell in the outlines file.
        key = str(mdata["protein"].obs_names[0])
        code = (f"k <- '{key}'; o <- GetTissueCoordinates(obj[['fov_B']][['segmentation']]); "
                "o <- o[o$cell == k, ]; "
                "cat(ncol(obj), length(Cells(obj[['RNA']])), length(Cells(obj[['protein']])), "
                "mean(range(o$x)), mean(range(o$y)), obj$centroid_x_um[k], obj$centroid_y_um[k], "
                # Seurat wants the default assay to have cells in the subset.
                "{DefaultAssay(obj) <- 'protein'; "
                "ncol(suppressWarnings(subset(obj, subset = sample_id == 'B')))})")  # fmt: skip
        values = [float(v) for v in r_numbers(out / "anzu_seurat.rds", code)[-8:]]
        assert values[:3] == [mdata.n_obs, mdata["rna"].n_obs, mdata["protein"].n_obs]
        np.testing.assert_allclose(values[3:5], values[5:7], atol=1.0)  # µm
        assert values[7] == mdata["protein"].n_obs


def test_paired_and_protein_only_sections_in_one_run(tmp_path, sections):
    config = write_config(
        tmp_path / "anzu.yaml",
        [sample_entry("A", *sections["A"][:2]), protein_only("B", sections)],
        export={"formats": ["spatialdata"]}, **SMALL,
    )  # fmt: skip
    out = run(config)
    mdata = md.read_h5mu(out / "anzu.h5mu")
    in_a = (mdata.obs["sample_id"] == "A").to_numpy()
    assert mdata.obs["joint_cluster"].notna().to_numpy().tolist() == in_a.tolist()
    integrate = json.loads((out / "results" / "integrate.json").read_text())
    warned = [f["message"] for f in integrate["findings"] if f["level"] == "warn"]
    assert any("different segmentations: Xenium (A) and outline files (B)" in m for m in warned)
    assert (out / "figures" / "integration_spatial_protein.png").is_file()
    registration = json.loads((out / "results" / "qc_registration.json").read_text())
    assert set(registration["summaries"]) == {"A"}


def test_cells_from_label_images(tmp_path, sections):
    xenium, protein, _ = sections["A"]
    for name, labels in (("cells", xenium.cell_labels), ("nuclei", xenium.nucleus_labels)):
        tifffile.imwrite(tmp_path / f"{name}.tif", labels, tile=(256, 256))
    entry = protein_only("A", sections, mask=str(tmp_path / "cells.tif"),
                         nucleus_mask=str(tmp_path / "nuclei.tif"))  # fmt: skip
    out = run(write_config(tmp_path / "anzu.yaml", [entry], **SMALL), "quantify")
    mean = pd.read_parquet(out / "tables" / "protein_mean.parquet")
    # The label of cell k is k + 1, which becomes its ID.
    mean = mean[mean["compartment"] == "cell"]
    order = mean["cell_id"].astype(int).to_numpy() - 1
    assert sorted(order) == list(range(len(xenium.layout.cell_ids)))
    with tifffile.TiffFile(protein.path) as tif:
        cd68 = tif.series[0].levels[0].asarray()[protein.channel_names.index("CD68")]
    labels = xenium.cell_labels.ravel().astype(int)
    expected = np.bincount(labels, cd68.ravel().astype(float))[1:] / np.bincount(labels)[1:]
    values = mean["CD68"].to_numpy()
    np.testing.assert_allclose(values, expected[order], rtol=1e-5)
    # Without the nuclei, the quantify step measures whole cells only, and says so.
    (tmp_path / "no_nuclei").mkdir()
    entry = protein_only("A", sections, mask=str(tmp_path / "cells.tif"))
    out = run(write_config(tmp_path / "no_nuclei" / "anzu.yaml", [entry], **SMALL), "quantify")
    mean = pd.read_parquet(out / "tables" / "protein_mean.parquet")
    channels = protein.channel_names
    assert mean.loc[mean["compartment"] == "nucleus", channels].isna().all().all()
    cells = mean[mean["compartment"] == "cell"]
    assert cells[channels].notna().all().all()
    np.testing.assert_allclose(cells["CD68"].to_numpy(), expected[order], rtol=1e-5)
    findings = json.loads((out / "results" / "quantify.json").read_text())["findings"]
    assert any(f["level"] == "info" and "no nucleus outlines" in f["message"] for f in findings)


def test_outlines_that_do_not_fit_stop_the_run(tmp_path, sections):
    entry = protein_only("A", sections, polygons=str(sections["A"][2]), units="um")
    config = write_config(tmp_path / "anzu.yaml", [entry], **SMALL)
    result = runner.invoke(app, ["run", str(config)])
    assert result.exit_code != 0
    result = runner.invoke(app, ["inspect", str(config)])
    assert result.exit_code == 1 and "set cells.units to image_px" in result.output
    assert not (tmp_path / "out" / "tables" / "protein_mean.parquet").exists()


def test_structures_and_proximity_without_transcriptomics(tmp_path, sections):
    xenium = sections["A"][0]
    disks = [(80.0, 80.0, 12.0), (180.0, 150.0, 15.0)]
    stain = write_structure_image(xenium, tmp_path / "stain.ome.tif", disks_um=disks, seed=1)
    entry = protein_only("A", sections)
    entry["structures"] = [
        {"name": "plaques", "image": str(stain.path), "channel": "Abeta"},
        {"name": "panck", "channel": "PanCK"},  # a channel of the protein image itself
    ]
    config = write_config(tmp_path / "anzu.yaml", [entry], export={"formats": []}, **SMALL)
    out = run(config)
    distances = pd.read_parquet(out / "tables" / "structure_distances.parquet")
    assert set(distances["structure"]) == {"plaques", "panck"}
    assert np.isfinite(distances.filter(like="dist").to_numpy(float)).any()
    proximity = json.loads((out / "results" / "proximity.json").read_text())
    assert not any("transcripts" in f["message"] for f in proximity["findings"])
    report = (out / "report.html").read_text()
    assert '<section id="proximity">' in report and "each gene's transcripts" not in report
    # A second run of the same configuration reruns nothing (only inspect and the report).
    actions = {s: r["action"] for s, r in _last_run(run(config)).items()
               if s not in ("inspect", "report")}  # fmt: skip
    assert set(actions.values()) == {"skipped", "not needed"}, actions
    skipped = {s for s, a in actions.items() if a == "skipped"}
    assert skipped >= {"quantify", "qc", "structures", "integrate", "proximity"}, actions


def test_protein_only_example_and_overlay(tmp_path):
    folder = tmp_path / "example"
    result = runner.invoke(app, ["example", str(folder), "--protein-only"])
    assert result.exit_code == 0, result.output
    assert not list(folder.glob("xenium*")) and (folder / "cells_S1.geojson").is_file()
    config = str(folder / "anzu.yaml")
    assert runner.invoke(app, ["inspect", config]).exit_code == 0
    overlay = ["overlay", config, "--sample", "S1", "--center", "100", "100", "--size", "40"]
    result = runner.invoke(app, [*overlay, "--channel", "CD68"])
    assert result.exit_code == 0, result.output
    result = runner.invoke(app, [*overlay, "--gene", "CD68"])
    assert result.exit_code != 0 and "no transcriptomics" in result.output
