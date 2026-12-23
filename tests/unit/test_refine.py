"""Tests of anchored refinement, MFA scaling of concatenated PCA and the WNN weight warning."""

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import adjusted_rand_score

from anzu.config import IntegrationConfig, RefineConfig
from anzu.integrate import concat_blocks, wnn_weight_findings
from anzu.labels import cluster_sort_key
from anzu.refine import (
    RefineResult,
    ashman_d,
    choose_anchor,
    concentration,
    gate_by_reference,
    gate_protein,
    merge_small,
    refine,
    rna_calls,
    spatial_check,
)


def test_choose_anchor():
    assert choose_anchor(266, 10, "auto") == "rna"
    assert choose_anchor(20, 40, "auto") == "protein"
    assert choose_anchor(30, 30, "auto") == "rna"  # a tie goes to RNA
    assert choose_anchor(266, 10, "protein") == "protein"


def test_merge_small_by_hand():
    rep = np.array([[0.0], [0.1], [0.2], [5.0], [5.1], [5.2], [5.3], [9.0]])
    labels = np.array([1, 1, 1, 0, 0, 0, 0, 2])
    # Cluster 2 (one cell at 9.0) is too small and joins the nearer cluster (around 5).
    merged = merge_small(rep, labels, min_cells=2, min_fraction=0.01)
    np.testing.assert_array_equal(merged, [1, 1, 1, 0, 0, 0, 0, 0])
    # Nothing is large enough: one group.
    assert (merge_small(rep, labels, min_cells=10, min_fraction=0.01) == 0).all()


def anchored_data(n: int = 400, seed: int = 0, one_sample_split: bool = False):
    """Three anchor clusters; the refining modality splits only anchor cluster 2.

    Anchor cluster 2 holds two refining groups (far apart in the refining space). Anchor
    clusters 0 and 1 are one Gaussian blob each in the refining space (nothing to find).
    Two samples, A and B; with ``one_sample_split`` the second group of cluster 2 is in
    sample B only, a split that a single section would show.
    """
    rng = np.random.default_rng(seed)
    anchor = np.repeat(["0", "1", "2"], 2 * n)
    group = np.zeros(6 * n, dtype=int)
    group[4 * n + n :] = 1  # second half of anchor cluster 2
    rep = rng.normal(0, 1, (6 * n, 6))
    rep[group == 1] += 8.0
    samples = np.tile(["A", "B"], 3 * n)
    if one_sample_split:
        samples[4 * n :] = np.where(group[4 * n :] == 1, "B", "A")
    index = pd.Index([f"c{i}" for i in range(6 * n)])
    values = pd.DataFrame(rep[:, :3], index=index, columns=["P", "Q", "R"])
    labels = pd.Series(pd.Categorical(anchor), index=index)
    return labels, rep, values, pd.Series(samples, index=index), group


SETTINGS = IntegrationConfig(refine=RefineConfig(min_cells=50))


def test_refinement_splits_only_where_the_refining_modality_has_groups():
    labels, rep, values, samples, group = anchored_data()
    result = refine(labels, rep, values, samples, SETTINGS, "rna")
    table = result.table.set_index("anchor_cluster")
    assert table.loc["2", "split"] and table.loc["2", "n_subclusters"] == 2
    assert table.loc["2", "stability"] > 0.9
    in_2 = (labels == "2").to_numpy()
    assert adjusted_rand_score(group[in_2], result.labels[in_2].astype(str)) == 1.0
    # Pure noise in the refining modality must not split clusters 0 and 1.
    assert not table.loc["0", "split"] and not table.loc["1", "split"]
    assert set(result.labels.astype(str)) == {"0", "1", "2.0", "2.1"}
    assert "P +" in table.loc["2", "subclusters"] or "P -" in table.loc["2", "subclusters"]


def test_split_seen_in_one_sample_only_is_rejected():
    labels, rep, values, samples, _ = anchored_data(one_sample_split=True)
    table = refine(labels, rep, values, samples, SETTINGS, "rna").table.set_index("anchor_cluster")
    assert not table.loc["2", "split"]
    assert "fewer than 2 samples" in table.loc["2", "reason"]
    # With one sample required, the same split is accepted.
    one = IntegrationConfig(refine=RefineConfig(min_cells=50, min_samples=1))
    table = refine(labels, rep, values, samples, one, "rna").table.set_index("anchor_cluster")
    assert table.loc["2", "split"]


def test_ashman_d_by_hand():
    assert ashman_d(0.0, 4.0, 1.0, 1.0) == pytest.approx(4.0)
    assert ashman_d(0.0, 1.0, 1.0, 1.0) == pytest.approx(1.0)


def test_gating_calls_bimodal_channels_only():
    rng = np.random.default_rng(1)
    n = 2000
    positive = rng.random(n) < 0.3
    values = pd.DataFrame({
        "bimodal": np.where(positive, 5.0, 0.0) + rng.normal(0, 0.5, n),
        "unimodal": rng.normal(0, 1, n),
    })  # fmt: skip
    calls, table = gate_protein(values, np.array(["A"] * n), 2.0, 0)
    table = table.set_index("channel")
    assert table.loc["bimodal", "callable"] and not table.loc["unimodal", "callable"]
    assert (calls["bimodal"].to_numpy() == positive).mean() > 0.99
    assert calls["unimodal"].isna().all()


def test_markers_mode_splits_by_the_balanced_marker():
    rng = np.random.default_rng(2)
    n = 1200
    anchor = pd.Series(pd.Categorical(np.repeat(["0", "1"], n)))
    samples = pd.Series(np.tile(["A", "B"], n))
    calls = pd.DataFrame({
        # Half of anchor cluster 1 is positive, in both samples; cluster 0 is all negative.
        "CD68": np.r_[np.zeros(n), (np.arange(n) % 4 < 2).astype(float)],
        # Rarely positive anywhere: no balanced split.
        "CD4": (rng.random(2 * n) < 0.02).astype(float),
    })  # fmt: skip
    values = calls.copy()
    settings = IntegrationConfig(refine=RefineConfig(mode="markers", min_cells=50))
    result = refine(anchor, np.zeros((2 * n, 2)), values, samples, settings, "rna", calls)
    table = result.table.set_index("anchor_cluster")
    assert not table.loc["0", "split"] and table.loc["1", "split"]
    assert table.loc["1", "markers"] == "CD68"
    # Reference gating (the default) names the parts high and low; mixture gating + and -.
    assert set(result.labels.astype(str)) == {"0", "1.CD68hi", "1.CD68lo"}
    assert "closest: CD4" in table.loc["0", "reason"]
    mixture = IntegrationConfig(refine=RefineConfig(mode="markers", min_cells=50, gating="mixture"))
    result = refine(anchor, np.zeros((2 * n, 2)), values, samples, mixture, "rna", calls)
    assert set(result.labels.astype(str)) == {"0", "1.CD68+", "1.CD68-"}


def test_rna_calls():
    calls = rna_calls(np.array([[0, 2], [1, 0]]), ["G", "H"], pd.Index(["a", "b"]), 1)
    assert calls.to_numpy().tolist() == [[0.0, 1.0], [1.0, 0.0]]


def test_mfa_scaling_by_hand():
    rng = np.random.default_rng(3)
    rna = rng.normal(0, 1, (5000, 2)) * [2.0, 1.0]  # first component SD 2
    protein = rng.normal(0, 1, (5000, 2)) * [3.0, 1.0]  # first component SD 3
    joint = concat_blocks(rna, protein, "mfa", 1.0)
    sd = joint.std(axis=0)
    # Each block's first component has SD 1 after scaling.
    assert sd[0] == pytest.approx(1.0, rel=1e-6) and sd[2] == pytest.approx(1.0, rel=1e-6)
    half = concat_blocks(rna, protein, "mfa", 0.5)
    np.testing.assert_allclose(half[:, 2:], joint[:, 2:] / 2)
    total = concat_blocks(rna, protein, "total_variance", 1.0)
    assert total[:, :2].var(axis=0).sum() == pytest.approx(1.0, rel=1e-6)


def test_wnn_weight_warning():
    rna_clusters = pd.Series(np.repeat(["0", "1", "2"], 100))
    protein_clusters = pd.Series(np.tile(["0", "1"], 150))
    low = pd.Series(np.full(300, 0.3))
    findings = wnn_weight_findings(low, rna_clusters, protein_clusters)
    assert len(findings) == 1 and "gives RNA" in findings[0].message
    balanced = pd.Series(np.full(300, 0.5))
    assert wnn_weight_findings(balanced, rna_clusters, protein_clusters) == []


def test_cluster_labels_sort_by_number_then_subcluster():
    labels = ["10", "2.1", "2", "2.CD68-", "2.0", "1", "2.CD68+", "other"]
    assert sorted(labels, key=cluster_sort_key) == [
        "1", "2", "2.0", "2.1", "2.CD68+", "2.CD68-", "10", "other"
    ]  # fmt: skip


def test_figures_accept_refined_labels(tmp_path):
    # Refined labels ("4.0", "4.CD68+") once made the figures fail, which sorted labels as
    # integers; the end-to-end test data does not split, so this checks the figures directly.
    from anzu.plots.integrate import plot_contingency, plot_counts_vs_area, plot_markers

    rng = np.random.default_rng(4)
    n = 300
    refined = pd.Series(np.tile(["0", "4.0", "4.1", "12.CD68+"], n // 4))
    rna = pd.Series(np.tile(["0", "4", "4", "12"], n // 4))
    genes = pd.DataFrame(rng.normal(size=(n, 3)), columns=["G1", "G2", "G3"])
    channels = pd.DataFrame(rng.normal(size=(n, 2)), columns=["P", "Q"])
    assert plot_contingency([("RNA", rna, "joint", refined)], tmp_path).is_file()
    assert plot_markers(refined, genes, channels, 2, tmp_path).is_file()
    counts, area = rng.integers(10, 200, n).astype(float), rng.uniform(20, 200, n)
    assert plot_counts_vs_area(refined, counts, area, tmp_path).is_file()


def test_concentration_separates_blocks_from_scattered_groups():
    rng = np.random.default_rng(5)
    xy = rng.uniform(0, 4000, (8000, 2))  # one cluster spread over a 4 × 4 mm section
    scattered = rng.random(8000) < 0.2  # a random fifth of the cluster
    block = (xy[:, 0] < 2000) & (xy[:, 1] < 2000)  # one quadrant, like a tile artifact
    assert concentration(scattered, xy, 500, rng) < 0.05
    # The quadrant holds a quarter of the cluster: 0.75 of the distance is the most it can
    # reach, because its own cells are part of the cluster it is compared with.
    assert concentration(block, xy, 500, rng) > 0.65
    # Small random groups look concentrated by chance; the permutation null removes that.
    small = np.zeros(8000, dtype=bool)
    small[rng.choice(8000, 40, replace=False)] = True
    assert concentration(small, xy, 500, rng) < 0.1


def test_spatial_check_flags_a_block_subcluster_and_names_tiled_drivers():
    rng = np.random.default_rng(6)
    n = 4000  # cells of one anchor cluster, half in each of two samples
    xy = rng.uniform(0, 3000, (n, 2))
    samples = pd.Series(np.tile(["A", "B"], n // 2))
    # 2.1 is a corner block (a tile artifact) in both samples; 2.0 is a random third of the
    # rest; 2.2 is everything else. Cluster 0 is not split.
    corner = (xy[:, 0] < 900) & (xy[:, 1] < 900)
    labels = np.where(corner, "2.1", np.where(rng.random(n) < 0.33, "2.0", "2.2")).astype(object)
    labels = np.r_[labels, ["0"] * 500]
    xy = np.r_[xy, rng.uniform(0, 3000, (500, 2))]
    samples = pd.concat([samples, pd.Series(np.tile(["A", "B"], 250))], ignore_index=True)
    subclusters = pd.DataFrame({
        "subcluster": ["2.0", "2.1", "2.2"], "anchor_cluster": "2",
        "n_cells": [int((labels == k).sum()) for k in ("2.0", "2.1", "2.2")],
        "drivers": ["P +1.0", "Q +2.0", "P -0.5"], "driver_features": [["P"], ["Q"], ["P"]],
    })  # fmt: skip
    table = pd.DataFrame({"anchor_cluster": ["0", "2"], "split": [False, True]})
    result = RefineResult(pd.Series(pd.Categorical(labels)), table, "rna", "clusters", subclusters)
    per_sample = spatial_check(result, xy, samples, {"A": {"Q"}}, RefineConfig(min_cells=50), 0)
    assert set(per_sample["sample_id"]) == {"A", "B"}
    subs = result.subclusters.set_index("subcluster")
    assert subs.loc["2.1", "suspected_tiling_artifact"] and subs.loc["2.1", "concentration"] > 0.6
    assert not subs.loc["2.0", "suspected_tiling_artifact"]
    assert subs.loc["2.0", "concentration"] < 0.1
    assert subs.loc["2.1", "tiled_drivers"] == "Q (1/2)" and subs.loc["2.0", "tiled_drivers"] == ""
    flags = result.table.set_index("anchor_cluster")["flags"]
    assert (
        "2.1: suspected tiling artifact" in flags["2"] and "suspected tiling: Q (1/2)" in flags["2"]
    )
    assert flags["0"] == ""


def reference_data(seed: int = 7):
    """Three anchor clusters in two samples, with raw 8-bit-like cell means.

    Channel P: a third of anchor cluster 2 is bright; everything else is background noise
    with many zeros (as in dim 8-bit channels). Channel N: background noise everywhere (a
    channel without signal). Channel C: a control channel, background noise, measured in
    sample A only.
    """
    rng = np.random.default_rng(seed)
    n = 3000
    anchor = pd.Series(np.repeat(["0", "1", "2"], n))
    samples = np.tile(["A", "B"], 3 * n // 2)
    noise = lambda: np.maximum(rng.normal(0.05, 0.1, 3 * n), 0).round(2)  # noqa: E731
    bright = (anchor == "2").to_numpy() & (rng.random(3 * n) < 1 / 3)
    raw = pd.DataFrame({"P": noise() + np.where(bright, 1.0, 0.0), "N": noise(), "C": noise()})
    raw.loc[samples == "B", "C"] = np.nan
    return raw, anchor, samples, bright


def test_reference_gating_calls_signal_and_declines_noise():
    raw, anchor, samples, bright = reference_data()
    r = RefineConfig(min_cells=50)
    calls, table = gate_by_reference(raw, ["P", "N"], anchor, samples, r)
    table = table.set_index(["sample_id", "channel"])
    for s in ("A", "B"):
        p, n_ = table.loc[(s, "P")], table.loc[(s, "N")]
        # The reference is the lowest-mean clusters; cluster 2 (bright) is never in it.
        assert "2" not in p["reference"].removeprefix("clusters ").split(", ")
        assert p["reference_high_fraction"] <= 0.011  # about 1% by construction
        assert p["best_cluster"] == "2" and p["best_cluster_high_fraction"] > 0.3
        assert n_["best_cluster_high_fraction"] < 0.05  # no signal: nothing stands out
    # Bright cells are called high; ties at the threshold (zeros) count as low.
    assert (calls.loc[bright, "P"] == 1).mean() > 0.99
    assert (calls.loc[raw["P"] == 0, "P"] == 0).all()


def test_reference_gating_with_a_control_channel():
    raw, anchor, samples, _ = reference_data()
    r = RefineConfig(min_cells=50, controls={"N": "C"})
    _, table = gate_by_reference(raw, ["N"], anchor, samples, r)
    table = table.set_index("sample_id")
    assert table.loc["A", "reference"] == "control C"
    assert table.loc["A", "high_fraction"] < 0.03
    # Sample B has no control values: the cluster reference is used, and the table says so.
    assert table.loc["B", "reference"].startswith("clusters ")
    assert "control C not measured here" in table.loc["B", "reference"]


def test_markers_mode_with_reference_gating_end_to_end():
    raw, anchor, samples, bright = reference_data()
    settings = IntegrationConfig(refine=RefineConfig(mode="markers", min_cells=50))
    calls, _ = gate_by_reference(raw, ["P", "N"], anchor, samples, settings.refine)
    result = refine(anchor, np.zeros((len(raw), 2)), raw[["P", "N"]], pd.Series(samples),
                    settings, "rna", calls)  # fmt: skip
    table = result.table.set_index("anchor_cluster")
    assert table.loc["2", "split"] and table.loc["2", "markers"] == "P"
    assert not table.loc["0", "split"] and not table.loc["1", "split"]
    in_high = (result.labels.astype(str) == "2.Phi").to_numpy()
    assert in_high.sum() == pytest.approx(bright.sum(), rel=0.05)


def test_excluded_markers_do_not_split():
    raw, anchor, samples, _ = reference_data()
    settings = IntegrationConfig(refine=RefineConfig(mode="markers", min_cells=50,
                                                     exclude_markers=["P"]))  # fmt: skip
    calls, gating = gate_by_reference(raw, ["P", "N"], anchor, samples, settings.refine)
    assert "P" in set(gating["channel"])  # still gated and reported
    result = refine(anchor, np.zeros((len(raw), 2)), raw[["P", "N"]], pd.Series(samples),
                    settings, "rna", calls)  # fmt: skip
    assert not result.table["split"].any()
