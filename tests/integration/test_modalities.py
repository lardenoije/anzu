"""Runs with different modalities: transcriptomics only, and samples with and without protein.

Every modality is optional, steps whose modalities no sample has are not
needed, and samples of one run may have different modalities. A cell is kept when it
passes the filters of every modality its own sample has.
"""

import json
import os
import subprocess

import mudata as md
import numpy as np
import pandas as pd
import pytest
import yaml
from tests.conftest import sample_entry, write_config
from tests.integration.test_m7_commands import _r_packages_available
from typer.testing import CliRunner

from anzu.cli import app

runner = CliRunner()

#: Settings for small synthetic sections (as in the other integration tests).
SMALL = {
    "quantify": {"n_workers": 1},
    "qc": {"channels": {"overview_um": 0.5, "n_sample_tiles": 5}},
    "integration": {"n_pcs_rna": 8, "n_pcs_protein": 4},
}


def _rna_only(sample_id, truth):
    """A sample entry with transcriptomics only."""
    return {"id": sample_id, "transcriptomics": {"type": "xenium", "path": str(truth.path)}}


def _last_run(out):
    """The step records of the last `anzu run`, by step."""
    records = json.loads((out / "run.json").read_text())["last_run"]["steps"]
    return {r["step"]: r for r in records}


@pytest.fixture(scope="module")
def large_protein(tmp_path_factory, large_section):
    from anzu import synthetic

    path = tmp_path_factory.mktemp("protein") / "large.ome.tif"
    return synthetic.write_protein_image(large_section, path, seed=3)


def test_transcriptomics_only(tmp_path, xenium_section, large_section):
    config = write_config(
        tmp_path / "anzu.yaml",
        [_rna_only("A", xenium_section), _rna_only("B", large_section)],
        export={"formats": ["spatialdata"], "images": "lowres", "image_um": 1.0},
        **SMALL,
    )
    result = runner.invoke(app, ["run", str(config)])
    assert result.exit_code == 0, result.output
    out = tmp_path / "out"

    # The protein steps are not needed, and the run and the report say why.
    steps = _last_run(out)
    for step in ("qc-registration", "quantify", "agreement"):
        assert steps[step]["action"] == "not needed", step
    assert steps["integrate"]["action"] == "ran"
    quantify = json.loads((out / "results" / "quantify.json").read_text())
    assert quantify["not_run"] == "no sample has a protein image"
    assert json.loads((out / "results" / "qc_channels.json").read_text())["not_run"]
    report = (out / "report.html").read_text()
    # The steps that do not apply are in one line of the summary, not in empty sections.
    assert "Protein quantification, Channels: no sample has a protein image." in report
    assert '<section id="quantify">' not in report and "Protein pixel size" not in report
    assert not (out / "tables" / "protein_mean.parquet").exists()

    # Cells: no protein coverage, and only the RNA filters decide which cells are kept.
    cells = pd.read_parquet(out / "tables" / "cells.parquet")
    assert set(cells["protein_coverage"]) == {"no protein image"}
    qc = pd.read_parquet(out / "tables" / "cells_qc.parquet")
    assert not any(c.startswith("pass_protein") for c in qc.columns)
    rna_pass = qc[["pass_rna_counts", "pass_rna_genes", "pass_rna_controls"]].all(axis=1)
    assert (qc["keep"] == rna_pass).all()

    # Clustering: RNA only, no joint clustering.
    mdata = md.read_h5mu(out / "anzu.h5mu")
    assert list(mdata.mod) == ["rna"] and mdata.n_obs == int(qc["keep"].sum())
    assert "joint_cluster" not in mdata.obs
    assert list(mdata.uns["anzu"]["modalities"]) == ["rna"]
    summary = json.loads((out / "results" / "integrate.json").read_text())["summary"]
    assert summary["joint_method"] is None and summary["n_channels"] is None
    clusters = pd.read_parquet(out / "tables" / "clusters.parquet")
    assert "rna:leiden" in clusters and "protein:leiden" not in clusters
    figures = out / "figures"
    assert (figures / "integration_spatial.png").is_file()
    assert (figures / "integration_markers.png").is_file()
    assert not (figures / "integration_contingency.png").exists()

    # SpatialData export: an RNA table and the cell outlines, no protein table.
    import spatialdata as sd

    sdata = sd.read_zarr(out / "anzu_spatialdata.zarr")
    assert set(sdata.tables) == {"rna"} and {"A_cells", "B_cells"} <= set(sdata.shapes)
    # Images: the DAPI only, also in the report's export table.
    assert set(sdata.images) == {"A_dapi", "B_dapi"}
    assert "DAPI at" in report and "protein at" not in report

    # The overlay shows the Xenium image and the transcripts; there are no protein channels.
    overlay = ["overlay", str(config), "--sample", "A", "--center", "50", "50", "--size", "40"]
    result = runner.invoke(app, overlay)
    assert result.exit_code == 0, result.output
    assert (out / "figures" / "overlay_A_50_50.png").is_file()
    result = runner.invoke(app, [*overlay, "--channel", "CD68"])
    assert result.exit_code != 0 and "no protein image" in result.output


def test_samples_with_and_without_protein(tmp_path, xenium_section, large_section, large_protein):
    # The Seurat part runs where R is installed, and always in continuous integration
    # (ANZU_REQUIRE_R), so the partial protein assay is checked on the current Seurat.
    with_r = _r_packages_available() or bool(os.environ.get("ANZU_REQUIRE_R"))
    formats = ["spatialdata", "seurat"] if with_r else ["spatialdata"]
    config = write_config(
        tmp_path / "anzu.yaml",
        [sample_entry("A", large_section, large_protein), _rna_only("B", xenium_section)],
        export={"formats": formats},
        marker_pairs=[{"gene": "PTPRC", "protein": "CD45"}],
        **SMALL,
    )
    result = runner.invoke(app, ["run", str(config)])
    assert result.exit_code == 0, result.output
    out = tmp_path / "out"
    steps = _last_run(out)
    none = ("structures", "proximity")  # no sample has structures
    assert all(steps[step]["action"] == "not needed" for step in none)
    assert all(r["action"] == "ran" for step, r in steps.items() if step not in none)

    # Per-modality steps use the samples that have the modality.
    quantified = pd.read_parquet(out / "tables" / "protein_mean.parquet")
    assert set(quantified["sample_id"]) == {"A"}
    channels = pd.read_csv(out / "tables" / "qc_channels.csv")
    assert set(channels["sample_id"]) == {"A"}

    # Filters: sample B has no protein filters, so only its RNA filters count.
    qc = pd.read_parquet(out / "tables" / "cells_qc.parquet")
    b = qc[qc["sample_id"] == "B"]
    assert b["pass_protein_intensity"].isna().all()
    assert (b["keep"] == b[["pass_rna_counts", "pass_rna_genes"]].all(axis=1)).all()
    a = qc[qc["sample_id"] == "A"]
    assert (~a["pass_protein_intensity"].astype(bool)).any()  # the top 1% is removed in A

    # Combined steps list the sample they leave out.
    agreement = json.loads((out / "results" / "agreement.json").read_text())
    assert {r["sample_id"] for r in agreement["rows"]} == {"A"}
    left_out = [f for f in agreement["findings"] if f["sample"] == "B"]
    assert left_out and "left out of the agreement" in left_out[0]["message"]
    integrate = json.loads((out / "results" / "integrate.json").read_text())
    assert any(f["sample"] == "B" and "left out of the joint clustering" in f["message"]
               for f in integrate["findings"])  # fmt: skip

    # Each modality holds its own cells; the joint clustering covers the cells of A.
    mdata = md.read_h5mu(out / "anzu.h5mu")
    kept = qc[qc["keep"]]
    assert mdata["rna"].n_obs == len(kept) == mdata.n_obs
    assert set(mdata["protein"].obs_names) == set(kept.loc[kept["sample_id"] == "A", "cell_key"])
    joint = mdata.obs["joint_cluster"]
    in_a = (mdata.obs["sample_id"] == "A").to_numpy()
    assert joint[in_a].notna().all() and joint[~in_a].isna().all()
    by_modality = integrate["summary"]["cells_by_modality"]
    assert by_modality == {"rna": len(kept), "protein": int(in_a.sum()), "joint": int(in_a.sum())}
    # Clusterings are compared on the cells they share.
    metrics = pd.read_csv(out / "tables" / "clustering_metrics.csv")
    rna_protein = metrics[(metrics["a"] == "rna:leiden") & (metrics["b"] == "protein:leiden")]
    assert int(rna_protein["n_cells"].iloc[0]) == int(in_a.sum())
    # Stability: each modality on its own cells, the joint clusters on the shared ones.
    stability = pd.read_csv(out / "tables" / "stability_clusters.csv")
    covered = stability.groupby("clustering")["n_cells"].sum().to_dict()
    assert covered == {"rna:leiden": len(kept), "protein:leiden": int(in_a.sum()),
                       "leiden_concat": int(in_a.sum())}  # fmt: skip
    assert (out / "figures" / "integration_spatial_rna.png").is_file()
    report = (out / "report.html").read_text()
    assert "the joint clustering the" in report

    # Exports: the protein table annotates only the sample with protein.
    import spatialdata as sd

    sdata = sd.read_zarr(out / "anzu_spatialdata.zarr")
    assert set(sdata.tables["protein"].obs["sample_id"].astype(str)) == {"A"}
    assert sdata.tables["rna"].n_obs == len(kept)
    if "seurat" in formats:
        check = (
            "suppressPackageStartupMessages(library(Seurat)); "
            f"obj <- readRDS('{out / 'anzu_seurat.rds'}'); "
            # subset() on the sample without protein stopped when graphs had no cells left.
            "b <- suppressWarnings(subset(obj, subset = sample_id == 'B')); "
            "cat(ncol(obj), length(Cells(obj[['protein']])), "
            "nrow(Embeddings(obj, 'protein_pca')), ncol(b))"
        )
        done = subprocess.run(["Rscript", "-e", check], capture_output=True, text=True)
        assert done.returncode == 0, done.stderr
        n_all, n_protein, n_pca, n_b = map(int, done.stdout.split()[-4:])
        assert n_b == int((~in_a).sum())
        assert (n_all, n_protein, n_pca) == (len(kept), int(in_a.sum()), int(in_a.sum()))

    # WNN on the shared cells: its graphs are rebuilt on those cells, and its results get
    # missing values for the cells of B.
    data = yaml.safe_load(config.read_text())
    data["integration"]["joint"] = "wnn"
    config.write_text(yaml.safe_dump(data))
    result = runner.invoke(app, ["integrate", str(config)])
    assert result.exit_code == 0, result.output
    mdata = md.read_h5mu(out / "anzu.h5mu")
    weight = mdata.obs["rna:mod_weight"].to_numpy(float)
    assert np.isfinite(weight[in_a]).all() and np.isnan(weight[~in_a]).all()
    umap = np.asarray(mdata.obsm["X_umap_wnn"])
    assert np.isfinite(umap[in_a]).all() and np.isnan(umap[~in_a]).all()
    graph = mdata.obsp["wnn_connectivities"]
    assert graph.shape == (mdata.n_obs, mdata.n_obs) and graph[~in_a].nnz == 0
