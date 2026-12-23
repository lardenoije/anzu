"""Tests of normalization, per-modality and joint clustering, and the MuData output."""

import importlib.util
from pathlib import Path

import anndata as ad
import mudata as md
import numpy as np
import pandas as pd
import pytest
from scipy import sparse
from sklearn.metrics import adjusted_rand_score

from anzu.config import IntegrationConfig
from anzu.integrate import (
    clustering_stability,
    compare_clusterings,
    embed_and_cluster,
    joint_additions,
    joint_concat,
    joint_wnn,
    leiden,
)
from anzu.normalize import auto_cofactor, normalize_protein, normalize_rna, rna_size_factors
from anzu.steps import _check_stability, write_mudata

# ---- Normalization ------------------------------------------------------------------------


def test_library_size_normalization_by_hand():
    counts = np.array([[1, 3, 0], [2, 2, 4]], dtype=float)
    factors = rna_size_factors(counts.sum(axis=1), None, "library_size", 100)
    np.testing.assert_allclose(factors, [4 / 100, 8 / 100])
    result = normalize_rna(sparse.csr_matrix(counts), factors).toarray()
    expected = np.log1p(np.array([[25, 75, 0], [25, 25, 50]], dtype=float))
    np.testing.assert_allclose(result, expected, rtol=1e-6)


def test_area_normalization_by_hand():
    counts = np.array([[4, 0], [4, 0], [4, 0]], dtype=float)
    area = np.array([50.0, 100.0, 200.0])  # median 100
    factors = rna_size_factors(counts.sum(axis=1), area, "area", 100)
    np.testing.assert_allclose(factors, [0.5, 1.0, 2.0])
    result = normalize_rna(sparse.csr_matrix(counts), factors).toarray()
    np.testing.assert_allclose(result[:, 0], np.log1p([8.0, 4.0, 2.0]), rtol=1e-6)


def test_cells_without_counts_stay_zero():
    factors = rna_size_factors(np.array([0.0, 10.0]), None, "library_size", 100)
    assert factors[0] == 1.0
    result = normalize_rna(sparse.csr_matrix(np.array([[0.0], [10.0]])), factors).toarray()
    assert result[0, 0] == 0


def test_auto_cofactor():
    assert auto_cofactor(4.0, integer_image=True) == 20.0
    assert auto_cofactor(0.0, integer_image=True) == 1.0  # one intensity step
    assert auto_cofactor(float("nan"), integer_image=False) == pytest.approx(1e-6)


def test_protein_normalization_by_hand():
    values = pd.DataFrame({"P": [10.0, 20.0, 30.0, 100.0, 300.0]})
    sample = np.array(["A", "A", "A", "B", "B"])
    background = pd.DataFrame(
        {"background": [10.0, 100.0], "background_spread": [2.0, 0.0]},
        index=pd.MultiIndex.from_tuples([("A", "P"), ("B", "P")], names=["sample_id", "channel"]),
    )
    x, used = normalize_protein(values, sample, background, "arcsinh", "auto", True)
    # Sample A: background 10, cofactor 5 * 2 = 10, so arcsinh([0, 1, 2]), then z-score.
    a = np.arcsinh(np.array([0.0, 1.0, 2.0]))
    np.testing.assert_allclose(x[:3, 0], (a - a.mean()) / a.std(), rtol=1e-6)
    # Sample B: background 100, cofactor 1 (no spread), arcsinh([0, 200]).
    b = np.arcsinh(np.array([0.0, 200.0]))
    np.testing.assert_allclose(x[3:, 0], (b - b.mean()) / b.std(), rtol=1e-6)
    assert list(used["cofactor"]) == [10.0, 1.0]


def test_z_score_only_and_fixed_cofactor():
    values = pd.DataFrame({"P": [1.0, 2.0, 3.0]})
    sample = np.array(["A"] * 3)
    empty = pd.DataFrame(
        columns=["background", "background_spread"],
        index=pd.MultiIndex.from_tuples([], names=["sample_id", "channel"]),
    )
    x, used = normalize_protein(values, sample, empty, "none", "auto", True)
    np.testing.assert_allclose(x[:, 0], [-np.sqrt(1.5), 0, np.sqrt(1.5)], rtol=1e-6)
    assert np.isnan(used["cofactor"]).all()
    _, used = normalize_protein(values, sample, empty, "arcsinh", 5.0, True)
    assert list(used["cofactor"]) == [5.0]


# ---- Clustering -------------------------------------------------------------------------


def two_modality_data(n: int = 600, seed: int = 0) -> tuple[ad.AnnData, ad.AnnData, np.ndarray]:
    """Four groups: RNA tells apart groups 0, 1 and {2, 3}; protein tells apart {0, 1}, 2, 3."""
    rng = np.random.default_rng(seed)
    groups = np.repeat(np.arange(4), n)
    rna_means = rng.normal(0, 3, (3, 40))
    protein_means = rng.normal(0, 3, (3, 12))
    rna = rna_means[np.array([0, 1, 2, 2])[groups]] + rng.normal(0, 1, (4 * n, 40))
    protein = protein_means[np.array([0, 0, 1, 2])[groups]] + rng.normal(0, 1, (4 * n, 12))
    obs = pd.DataFrame(index=[f"c{i}" for i in range(4 * n)])
    return (ad.AnnData(rna.astype(np.float32), obs=obs.copy()),
            ad.AnnData(protein.astype(np.float32), obs=obs.copy()), groups)  # fmt: skip


@pytest.fixture(scope="module")
def clustered():
    """The two-modality data, clustered per modality and jointly."""
    rna, protein, groups = two_modality_data()
    settings = IntegrationConfig(n_pcs_rna=10, n_pcs_protein=8, umap=False)
    embed_and_cluster(rna, 10, settings, 0.1)
    embed_and_cluster(protein, 8, settings, 0.1)
    mdata = md.MuData({"rna": rna, "protein": protein})
    joint_wnn(mdata, settings)
    joint_concat(mdata, settings)
    return mdata, groups


def test_joint_clustering_recovers_groups_that_one_modality_misses(clustered):
    mdata, groups = clustered
    rna = adjusted_rand_score(groups, mdata["rna"].obs["leiden"])
    protein = adjusted_rand_score(groups, mdata["protein"].obs["leiden"])
    wnn = adjusted_rand_score(groups, mdata.obs["leiden_wnn"])
    concat = adjusted_rand_score(groups, mdata.obs["leiden_concat"])
    assert mdata["rna"].obs["leiden"].nunique() == 3  # groups 2 and 3 look the same in RNA
    assert mdata["protein"].obs["leiden"].nunique() == 3  # groups 0 and 1 look the same
    assert rna < 0.8 and protein < 0.8
    assert wnn > 0.95 and concat > 0.95


def test_mofa_recovers_groups_that_one_modality_misses():
    # Optional method (mofa extra); skipped when mofapy2 is not installed.
    pytest.importorskip("mofapy2")
    from anzu.integrate import joint_mofa

    rna, protein, groups = two_modality_data(n=150)
    settings = IntegrationConfig(n_mofa_factors=4, umap=False)
    mdata = md.MuData({"rna": rna, "protein": protein})
    joint_mofa(mdata, settings)
    assert mdata.obsm["X_mofa"].shape == (600, 4)
    # About 0.87 here, against about 0.7 for either modality alone (see the WNN test).
    assert adjusted_rand_score(groups, mdata.obs["leiden_mofa"]) > 0.8


def test_harmony_removes_a_shift_between_sections():
    # Optional method (harmony extra); skipped when harmonypy is not installed.
    pytest.importorskip("harmonypy")
    _, protein, groups = two_modality_data(n=150)
    # Section B is section A shifted by a constant in every channel: a pure batch effect,
    # smaller than the differences between the groups. (When the shift is as large as those
    # differences, Harmony leaves it in place: it then cannot tell batch from biology.)
    section = np.where(np.arange(protein.n_obs) % 2 == 0, "A", "B")
    protein.X = protein.X + np.where(section == "B", 2.0, 0.0)[:, None].astype(np.float32)
    protein.obs["sample_id"] = section
    settings = IntegrationConfig(umap=False)
    embed_and_cluster(protein, 8, settings, 0.1, harmony_key="sample_id", wnn=False)

    def section_gap(pcs: np.ndarray) -> float:
        """Distance between the section means, relative to the spread within sections."""
        gap = np.linalg.norm(pcs[section == "A"].mean(0) - pcs[section == "B"].mean(0))
        return gap / pcs[section == "A"].std(0).mean()

    before = section_gap(protein.obsm["X_pca_uncorrected"])
    after = section_gap(protein.obsm["X_pca"])
    assert before > 1.0 and after < 0.2 * before
    # The groups (biology) are kept: three protein groups, as without a shift.
    assert adjusted_rand_score(np.array([0, 0, 1, 2])[groups], protein.obs["leiden"]) > 0.9


def test_harmony_runs_only_when_asked_possible_and_installed(monkeypatch):
    from anzu.steps import _harmony_key

    findings = []
    assert _harmony_key("rna", "none", 2, findings) is None and findings == []
    # One section: nothing to correct between; said as information.
    assert _harmony_key("rna", "harmony", 1, findings) is None
    assert findings[-1].level == "info" and "only one section" in findings[-1].message
    # Asked for but not installed: a failure that names the extra to install.
    monkeypatch.setattr("importlib.util.find_spec", lambda name: None)
    assert _harmony_key("protein", "harmony", 2, findings) is None
    assert findings[-1].level == "fail" and "anzu-spatial[harmony]" in findings[-1].message
    assert "protein clustered without correction" in findings[-1].message
    monkeypatch.undo()
    if importlib.util.find_spec("harmonypy") is not None:
        assert _harmony_key("rna", "harmony", 2, []) == "sample_id"


def test_wnn_weights_lean_on_the_informative_modality(clustered):
    mdata, groups = clustered
    weight = mdata.obs["rna:mod_weight"].to_numpy()
    # Groups 0 and 1 are told apart by RNA only, groups 2 and 3 by protein only.
    assert weight[groups < 2].mean() > weight[groups >= 2].mean()


def test_wnn_stops_on_identical_cells():
    # Cells identical in one modality give muon zero bandwidths; anzu must not go on silently.
    rna, protein, _ = two_modality_data(n=150)
    protein.X[:40] = 0.0
    settings = IntegrationConfig(umap=False)
    embed_and_cluster(rna, 10, settings, 0.1)
    embed_and_cluster(protein, 8, settings, 0.1)
    mdata = md.MuData({"rna": rna, "protein": protein})
    with pytest.raises(ValueError, match="WNN weights are undefined"):
        joint_wnn(mdata, settings)


def test_leiden_numbers_clusters_by_size():
    blocks = sparse.block_diag([np.ones((30, 30)), np.ones((10, 10)), np.ones((20, 20))])
    labels = leiden(sparse.csr_matrix(blocks), 1.0, 0)
    assert (
        (labels[:30] == "0").all() and (labels[30:40] == "2").all() and (labels[40:] == "1").all()
    )


# ---- Stability of the clusters ----------------------------------------------------------


def _graph(points: np.ndarray, settings: IntegrationConfig):
    """Neighbor graph and Leiden clusters (resolution 0.5) of points (cells × dimensions)."""
    from anzu.integrate import _neighbors

    shell = ad.AnnData(obs=pd.DataFrame(index=np.arange(len(points)).astype(str)),
                       obsm={"X_rep": points.astype(np.float32)})  # fmt: skip
    _neighbors(shell, "X_rep", "neighbors", settings)
    graph = shell.obsp["connectivities"]
    return graph, pd.Series(leiden(graph, 0.5, settings.seed))


def test_stability_by_hand(monkeypatch):
    """Overlap and ARI of a repeat that moves one cell, and of one that joins two clusters."""
    repeats = {8: "0 0 0 1 1 1", 9: "0 0 0 0 0 0"}
    monkeypatch.setattr(
        "anzu.integrate.leiden", lambda graph, resolution, seed: np.array(repeats[seed].split())
    )
    settings = IntegrationConfig(seed=7, stability={"n_repeats": 2})
    labels = pd.Series(["0", "0", "0", "0", "1", "1"])
    summary, table = clustering_stability(None, labels, 0.5, settings)
    # Cluster 0 (cells 1-4): 3 of 4 cells in the first repeat, 4 of 6 in the second.
    # Cluster 1 (cells 5-6): 2 of 3 cells, then 2 of 6.
    assert list(table["cluster"]) == ["0", "1"] and list(table["n_cells"]) == [4, 2]
    np.testing.assert_allclose(table["overlap_mean"], [(3 / 4 + 4 / 6) / 2, (2 / 3 + 2 / 6) / 2])
    np.testing.assert_allclose(table["overlap_min"], [4 / 6, 2 / 6])
    first = adjusted_rand_score(labels, repeats[8].split())
    assert summary["ari_max"] == pytest.approx(first) and summary["ari_min"] == 0
    assert summary["ari_mean"] == pytest.approx(first / 2)
    assert (summary["n_clusters"], summary["n_clusters_min"], summary["n_clusters_max"]) == (
        2,
        1,
        2,
    )


def test_stability_tells_clear_groups_from_none():
    """Separate groups come back with every seed; the parts of one even cloud do not."""
    rng = np.random.default_rng(1)
    settings = IntegrationConfig()
    groups = np.concatenate([rng.normal((20 * k, 0), 1, (800, 2)) for k in range(4)])
    cloud = rng.uniform(0, 1, (6000, 5))
    graphs = {"rna:leiden": (*_graph(groups, settings), 0.02),
              "protein:leiden": (*_graph(cloud, settings), 0.5)}  # fmt: skip
    graph = graphs["rna:leiden"][0]
    graphs["rna:leiden"] = (graph, pd.Series(leiden(graph, 0.02, settings.seed)), 0.02)
    findings = []
    clusterings, clusters = _check_stability(graphs, settings, findings)
    rna, protein = (clusterings.set_index("clustering").loc[k] for k in graphs)
    assert rna["ari_mean"] == 1 and rna["stable"] and rna["unstable_clusters"] == ""
    assert (
        protein["ari_mean"] < 0.6 and protein["cells_in_unstable"] > 0.5 and not protein["stable"]
    )
    assert clusters.query("clustering == 'rna:leiden'")["overlap_min"].eq(1).all()
    assert [f.level for f in findings] == ["info", "warn"]
    assert "protein clusters depend on the random seed" in findings[1].message


def test_stability_names_the_clusters_that_are_not_found_again():
    """Three clear groups, and an even cloud that Leiden divides differently every time."""
    rng = np.random.default_rng(2)
    groups = [rng.normal((20 * k, 30), 1, (1500, 2)) for k in range(3)]
    points = np.concatenate([*groups, rng.uniform(0, 12, (3000, 2))])
    settings = IntegrationConfig(stability={"min_ari": 0.0, "min_overlap": 0.95})
    graph, _ = _graph(points, settings)
    labels = pd.Series(leiden(graph, 0.05, settings.seed))
    findings = []
    clusterings, clusters = _check_stability({"rna:leiden": (graph, labels, 0.05)}, settings,
                                             findings)  # fmt: skip
    in_groups = set(labels[:4500])
    again = clusters.set_index("cluster")["found_again"]
    assert all(again[c] for c in in_groups) and not all(again)
    named = clusterings["unstable_clusters"].iloc[0].split(", ")
    assert set(named) == set(again.index[~again]) and named[0] in findings[0].message


def test_stability_check_can_be_turned_off():
    settings = IntegrationConfig(stability={"n_repeats": 0})
    findings = []
    clusterings, clusters = _check_stability({"rna:leiden": (None, None, 0.5)}, settings, findings)
    assert clusterings.empty and clusters.empty and not findings


def test_compare_clusterings():
    obs = pd.DataFrame({"a": list("xxyyzz"), "b": list("112233"), "c": list("123123")})
    metrics = compare_clusterings(obs, ["a", "b", "c"]).set_index(["a", "b"])
    assert metrics.loc[("a", "b"), "ari"] == pytest.approx(1.0)
    assert metrics.loc[("a", "c"), "ari"] < 0.1


def test_joint_additions_finds_a_split_and_its_driver():
    n = 300
    rna = pd.Series(["0"] * (2 * n) + ["1"] * n)
    protein = pd.Series(["0"] * n + ["1"] * (2 * n))
    joint = pd.Series(pd.Categorical(["0"] * n + ["1"] * n + ["2"] * n))
    # Joint clusters 0 and 1 split RNA cluster 0; protein channel Q tells them apart.
    protein_values = pd.DataFrame({"Q": [2.0] * n + [-2.0] * n + [0.0] * n, "R": 0.0})
    rna_values = pd.DataFrame({"G": [0.0] * (2 * n) + [3.0] * n})
    table = joint_additions(joint, rna, protein, rna_values, protein_values).set_index(
        "joint_cluster"
    )
    assert table.loc["0", "splits_rna_cluster"] and table.loc["1", "splits_rna_cluster"]
    assert table.loc["0", "rna_split_driven_by"].startswith("Q (+")
    assert not table.loc["2", "splits_rna_cluster"]


def test_mudata_round_trip(clustered, tmp_path):
    mdata, _ = clustered
    path = tmp_path / "anzu.h5mu"
    mdata.write(path)
    back = md.read_h5mu(path)
    assert list(back.obs_names) == list(mdata.obs_names)
    np.testing.assert_allclose(back["protein"].X, mdata["protein"].X)
    assert (back.obs["leiden_wnn"].astype(str) == mdata.obs["leiden_wnn"].astype(str)).all()
    np.testing.assert_allclose(back.obs["rna:mod_weight"], mdata.obs["rna:mod_weight"])


@pytest.mark.parametrize("error", [OSError(28, "No space left on device"), KeyboardInterrupt()])
def test_a_stop_while_writing_leaves_the_old_mudata_file(clustered, tmp_path, monkeypatch, error):
    mdata, _ = clustered
    path = tmp_path / "anzu.h5mu"
    write_mudata(mdata, path)
    before = path.read_bytes()

    def stop(self, filename, **kwargs):
        Path(filename).write_bytes(b"half a file")
        raise error

    with monkeypatch.context() as patch:
        patch.setattr(md.MuData, "write", stop)
        with pytest.raises(type(error)):
            write_mudata(mdata, path)
    assert path.read_bytes() == before
    assert list(tmp_path.iterdir()) == [path]  # no partial file is left


def test_a_partial_mudata_file_of_a_killed_run_is_replaced(clustered, tmp_path, monkeypatch):
    mdata, _ = clustered
    path = tmp_path / "anzu.h5mu"
    path.write_bytes(b"old")
    written = []
    write = md.MuData.write

    def watch(self, filename, **kwargs):
        written.append(Path(filename))
        Path(filename).write_bytes(b"left by a killed run")
        write(self, filename, **kwargs)
        assert path.read_bytes() == b"old"  # the old file stays until the new one is complete

    monkeypatch.setattr(md.MuData, "write", watch)
    for _ in range(2):
        write_mudata(mdata, path)
        assert md.read_h5mu(path).n_obs == mdata.n_obs
        assert list(tmp_path.iterdir()) == [path]
        path.write_bytes(b"old")
    assert len(set(written)) == 1 and written[0].parent == tmp_path  # one fixed name


def test_a_write_protected_mudata_file_is_not_replaced(clustered, tmp_path):
    path = tmp_path / "anzu.h5mu"
    path.write_bytes(b"protected")
    path.chmod(0o444)
    with pytest.raises(PermissionError, match=r"anzu\.h5mu"):
        write_mudata(clustered[0], path)
    assert path.read_bytes() == b"protected"
    assert list(tmp_path.iterdir()) == [path]


def test_a_linked_mudata_file_is_replaced_at_its_real_place(clustered, tmp_path):
    (tmp_path / "large_disk").mkdir()
    real, link = tmp_path / "large_disk" / "real.h5mu", tmp_path / "anzu.h5mu"
    real.write_bytes(b"old")
    real.chmod(0o660)
    link.symlink_to(real)
    write_mudata(clustered[0], link)
    assert link.is_symlink() and link.resolve() == real.resolve()
    assert md.read_h5mu(real).n_obs == clustered[0].n_obs
    assert real.stat().st_mode & 0o777 == 0o660  # a group that shares the file keeps access
    assert list(real.parent.iterdir()) == [real]


def test_scanpy_threads_stay_within_the_machine(monkeypatch):
    # scanpy asks for 4 threads by default; numba refuses more than the machine has, which
    # stopped the neighbor search on large data on a 2-core machine.
    import numba
    import scanpy as sc

    from anzu.integrate import _threads_within_machine

    monkeypatch.setattr(numba.config, "NUMBA_NUM_THREADS", 2)
    # Set and restored by hand: scanpy 1.12's settings cannot be patched by monkeypatch.
    original = sc.settings.n_jobs
    sc.settings.n_jobs = 4
    try:
        with _threads_within_machine():
            assert sc.settings.n_jobs == 2
        assert sc.settings.n_jobs == 4  # restored afterwards
    finally:
        sc.settings.n_jobs = original


def test_neighbor_graphs_are_sparse_matrices_for_large_data():
    # scanpy switches to sparse arrays for large datasets; muon's WNN needs 2-D row indexing.
    from anzu.integrate import _neighbors

    data = ad.AnnData(obsm={"X_rep": np.random.default_rng(0).normal(size=(60_000, 4))})
    _neighbors(data, "X_rep", "neighbors_l2", IntegrationConfig())
    graph = data.obsp["neighbors_l2_distances"]
    assert isinstance(graph, sparse.csr_matrix)
    assert len(graph[5, :].nonzero()) == 2


def test_spatial_panels_share_cluster_colors():
    # Cluster "b" is the largest in one sample and the smallest in the other; it must still
    # have one color in both panels.
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import to_hex

    from anzu.plots.integrate import _scatter_clusters, cluster_colors

    labels = pd.Series(["a"] * 50 + ["b"] * 10 + ["a"] * 5 + ["b"] * 30)
    xy = np.random.default_rng(0).normal(size=(len(labels), 2))
    colors = cluster_colors(labels)
    found = []
    for rows in (np.arange(60), np.arange(60, 95)):
        fig, ax = plt.subplots()
        _scatter_clusters(ax, xy[rows], labels.iloc[rows].reset_index(drop=True), 1.0, colors)
        drawn = {to_hex(c) for coll in ax.collections if len(coll.get_offsets())
                 for c in coll.get_facecolors()}  # fmt: skip
        found.append(drawn)
        plt.close(fig)
    assert found[0] == found[1] == {to_hex(colors["a"]), to_hex(colors["b"])}


def test_cluster_colors_follow_labels_and_scale_with_cluster_count():
    from anzu.plots.integrate import CATEGORICAL, MUTED, cluster_colors

    # Few clusters: the report's own categorical colors, in label order (not size order).
    few = pd.Series(["2"] * 5 + ["0"] * 1 + ["1"] * 9)
    assert cluster_colors(few) == {"0": CATEGORICAL[0], "1": CATEGORICAL[1], "2": CATEGORICAL[2]}
    # Many clusters, including subcluster labels: every cluster has its own color, no gray.
    for n in (9, 25, 60):
        labels = pd.Series([str(i) for i in range(n)] + ["3.0", "3.1"])
        colors = cluster_colors(labels)
        assert len(set(colors.values())) == n + 2
        assert MUTED not in colors.values()
        assert list(colors)[:4] == ["0", "1", "2", "3"]  # numeric, not text, order


def test_label_positions_are_spread_apart():
    from anzu.plots.integrate import spread_positions

    placed = spread_positions(np.array([1.0, 1.01, 1.02, 3.0]), 0.1)
    assert np.all(np.diff(np.sort(placed)) >= 0.1 - 1e-12)
    assert list(np.argsort(placed)) == [0, 1, 2, 3]  # order kept
    assert placed.mean() == pytest.approx(np.mean([1.0, 1.01, 1.02, 3.0]))
