"""End-to-end run of `anzu integrate` on synthetic data."""

import json

import mudata as md
import pandas as pd
from tests.conftest import sample_entry, write_config
from typer.testing import CliRunner

from anzu.cli import app

runner = CliRunner()


def test_integrate(tmp_path, large_section, xenium_section, protein_image):
    from anzu import synthetic

    large_protein = synthetic.write_protein_image(large_section, tmp_path / "p.ome.tif", seed=3)
    config = write_config(
        tmp_path / "anzu.yaml",
        [sample_entry("A", xenium_section, protein_image),
         sample_entry("B", large_section, large_protein)],
        quantify={"n_workers": 1},
        qc={"channels": {"overview_um": 0.5, "n_sample_tiles": 5}},
        integration={"n_pcs_rna": 8, "n_pcs_protein": 4},
        channels={"exclude": ["Ki67"]},
    )  # fmt: skip
    for step in ("quantify", "qc", "integrate"):
        result = runner.invoke(app, [step, str(config)])
        assert result.exit_code == 0, result.output
    out = tmp_path / "out"
    mdata = md.read_h5mu(out / "anzu.h5mu")
    kept = pd.read_parquet(out / "tables" / "cells_qc.parquet").query("keep")["cell_key"]
    assert set(mdata.obs_names) == set(kept)
    assert list(mdata["protein"].var_names) == ["CD45", "CD68", "CD3", "PanCK", "Vimentin"]
    # Counts in a layer, normalized values in X (the dense scaled matrix is not stored).
    assert set(mdata["rna"].layers) - {None} == {"counts"} and mdata["rna"].uns["anzu_X"]
    assert {"mean_cell", "mean_nucleus", "mean_cytoplasm"} <= set(mdata["protein"].layers)
    assert "joint_cluster" in mdata.obs and "spatial" in mdata.obsm
    clusters = pd.read_parquet(out / "tables" / "clusters.parquet")
    assert len(clusters) == mdata.n_obs and clusters["cell_key"].is_unique
    results = json.loads((out / "results" / "integrate.json").read_text())
    assert results["summary"]["n_channels"] == 5
    # Default joint method: anchored refinement, RNA as anchor (more features), no WNN.
    assert results["summary"]["refine_anchor"] == "rna"
    assert mdata.uns["anzu"]["joint_method"] == "leiden_refined"
    refinement = pd.read_csv(out / "tables" / "refinement.csv", dtype={"anchor_cluster": str})
    assert set(refinement["anchor_cluster"]) == set(mdata["rna"].obs["leiden"].astype(str))
    assert "rna_weight" not in clusters and "leiden_wnn" not in clusters
    # Stability: every clustering made from a graph, each with the clusters it has.
    stability = pd.read_csv(out / "tables" / "stability_clusterings.csv").set_index("clustering")
    assert set(stability.index) == {"rna:leiden", "protein:leiden", "leiden_concat"}
    assert (stability["n_repeats"] == 5).all()
    by_cluster = pd.read_csv(out / "tables" / "stability_clusters.csv")
    for key in stability.index:
        own = by_cluster[by_cluster["clustering"] == key].set_index("cluster")["n_cells"]
        assert own.to_dict() == clusters[key].astype(int).value_counts().to_dict(), key
    assert len(results["stability"]) == 3
    assert "Stability of the clusters" in (out / "report.html").read_text()
    for name in (
        "integration_umaps",
        "integration_contingency",
        "integration_markers",
        "integration_spatial",
        "integration_counts_area",
    ):
        assert (out / "figures" / f"{name}.png").is_file(), name  # fmt: skip
    assert not (out / "figures" / "integration_weights.png").exists()
    # The spatial check and the subcluster maps exist only when a cluster was split.
    split = refinement["split"].any()
    assert (out / "tables" / "refinement_subclusters.csv").is_file() == split
    assert (out / "figures" / "integration_subclusters.png").is_file() == split
    assert "flags" in refinement
    report = (out / "report.html").read_text()
    assert "Clustering" in report and "Refinement" in report

    # WNN as the main joint method, and refinement in markers mode.
    for integration, check in (
        ({"joint": "wnn"}, "leiden_wnn"),
        (
            {"refine": {"mode": "markers", "min_cells": 10, "exclude_markers": ["CD3"]}},
            "leiden_refined",
        ),
    ):
        write_config(
            tmp_path / "anzu.yaml",
            [sample_entry("A", xenium_section, protein_image),
             sample_entry("B", large_section, large_protein)],
            quantify={"n_workers": 1},
            integration={"n_pcs_rna": 8, "n_pcs_protein": 4, "umap": False, **integration},
            channels={"exclude": ["Ki67"]},
        )  # fmt: skip
        result = runner.invoke(app, ["integrate", str(config)])
        assert result.exit_code == 0, result.output
        clusters = pd.read_parquet(out / "tables" / "clusters.parquet")
        assert check in clusters
        if check == "leiden_wnn":
            stability = pd.read_csv(out / "tables" / "stability_clusterings.csv")
            assert "leiden_wnn" in set(stability["clustering"])
    assert "rna_weight" not in clusters
    assert (out / "tables" / "marker_gating.csv").is_file()
    gating = pd.read_csv(out / "tables" / "marker_gating.csv")
    assert {"reference", "threshold", "best_cluster_high_fraction"} <= set(gating)
    report = (out / "report.html").read_text()
    assert "Marker calls against a negative reference" in report
    assert "Not allowed to split clusters" in report and "CD3" in report
    refinement = pd.read_csv(out / "tables" / "refinement.csv", dtype=str)
    assert not refinement["markers"].fillna("").str.contains("CD3").any()

    # Permissive refinement settings force a split, to run the spatial check, its table,
    # the subcluster maps and their part of the report.
    permissive = {"min_cells": 10, "min_fraction": 0.01, "resolution": 2.0, "min_stability": 0.0,
                  "min_samples": 1}  # fmt: skip
    write_config(
        tmp_path / "anzu.yaml",
        [sample_entry("A", xenium_section, protein_image),
         sample_entry("B", large_section, large_protein)],
        quantify={"n_workers": 1},
        integration={"n_pcs_rna": 8, "n_pcs_protein": 4, "umap": False, "refine": permissive,
                     "stability": {"n_repeats": 0}},
        channels={"exclude": ["Ki67"]},
    )  # fmt: skip
    result = runner.invoke(app, ["integrate", str(config)])
    assert result.exit_code == 0, result.output
    subclusters = pd.read_csv(out / "tables" / "refinement_subclusters.csv", dtype=str)
    assert len(subclusters) >= 2
    assert {"concentration", "suspected_tiling_artifact"} <= set(subclusters)
    assert (out / "tables" / "refinement_spatial.csv").is_file()
    assert (out / "figures" / "integration_subclusters.png").is_file()
    report = (out / "report.html").read_text()
    assert "Spatial check of the subclusters" in report
    # The stability check was off: no table of the earlier run is left.
    assert "Stability of the clusters" not in report
    assert not list((out / "tables").glob("stability_*.csv"))


def test_integrate_with_rna_harmony(tmp_path, large_section, xenium_section, protein_image):
    # Optional method (harmony extra); skipped when harmonypy is not installed.
    import pytest

    pytest.importorskip("harmonypy")
    from anzu import synthetic

    large_protein = synthetic.write_protein_image(large_section, tmp_path / "p.ome.tif", seed=3)
    config = write_config(
        tmp_path / "anzu.yaml",
        [sample_entry("A", xenium_section, protein_image),
         sample_entry("B", large_section, large_protein)],
        quantify={"n_workers": 1},
        qc={"channels": {"overview_um": 0.5, "n_sample_tiles": 5}},
        integration={"n_pcs_rna": 8, "n_pcs_protein": 4, "umap": False},
        rna={"batch_correction": "harmony"},
    )  # fmt: skip
    for step in ("quantify", "qc", "integrate"):
        result = runner.invoke(app, [step, str(config)])
        assert result.exit_code == 0, result.output
    out = tmp_path / "out"
    mdata = md.read_h5mu(out / "anzu.h5mu")
    # RNA is corrected (the uncorrected components are kept); protein is not.
    rna = mdata["rna"]
    assert rna.obsm["X_pca"].shape == rna.obsm["X_pca_uncorrected"].shape
    assert abs(rna.obsm["X_pca"] - rna.obsm["X_pca_uncorrected"]).max() > 0
    assert "X_pca_uncorrected" not in mdata["protein"].obsm
    summary = json.loads((out / "results" / "integrate.json").read_text())["summary"]
    assert summary["rna_batch_correction"] == "harmony"
    assert summary["batch_correction"] == "none"
    assert "log1p, scaling, Harmony." in (out / "report.html").read_text()


def test_integrate_needs_qc_first(tmp_path, xenium_section, protein_image):
    config = write_config(
        tmp_path / "anzu.yaml", [sample_entry("A", xenium_section, protein_image)]
    )
    result = runner.invoke(app, ["integrate", str(config)])
    assert result.exit_code == 1 and "run anzu" in result.output


def test_integrate_without_usable_inputs_says_so(tmp_path, xenium_section, protein_image):
    # For example, the Xenium folders sit on a drive that is not connected.
    config = write_config(
        tmp_path / "anzu.yaml", [sample_entry("A", xenium_section, protein_image)]
    )
    tables = tmp_path / "out" / "tables"
    tables.mkdir(parents=True)
    for name in ("cells_qc.parquet", "protein_mean.parquet", "cells.parquet"):
        pd.DataFrame({"x": [1]}).to_parquet(tables / name)
    (tables / "qc_channels.csv").write_text("x\n1\n")
    import yaml

    data = yaml.safe_load(config.read_text())
    data["samples"][0]["transcriptomics"]["path"] = str(tmp_path / "not_connected")
    config.write_text(yaml.safe_dump(data))
    result = runner.invoke(app, ["integrate", str(config)])
    assert result.exit_code == 1 and "no sample has usable inputs" in result.output
