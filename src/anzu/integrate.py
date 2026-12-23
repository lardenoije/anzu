"""Clustering of each modality, joint clustering, and how the clusterings compare.

Per modality (scanpy): normalized values (see :mod:`anzu.normalize`), principal component
analysis (PCA), a k-nearest-neighbor graph on the principal components, Leiden clustering
on that graph, and a UMAP (Uniform Manifold Approximation and Projection) embedding.

Joint (both modalities of the same cells); docs/methods.md explains the choice:

- **Anchored refinement (default; see :mod:`anzu.refine`).** One modality defines the
  clusters, the other may split them where the split is stable and seen in several samples.
- **Weighted nearest neighbors (WNN; Hao et al. 2021), through muon (optional).** For every
  cell, WNN learns how well each modality predicts the cell's neighbors and builds one graph
  that leans on the more informative modality. Designed for CITE-seq, where both modalities
  are of similar quality. As in Seurat, the principal components are scaled to unit length
  per cell (L2 norm) before the per-modality neighbor search that WNN starts from.
- **Concatenated PCA (always computed, as the baseline).** Both modalities' principal
  components side by side, each block scaled as in multiple factor analysis (MFA).
- **MOFA+ (optional).** Factors shared by both modalities and factors specific to one.

Leiden clustering runs on every graph through igraph (as scanpy's ``flavor="igraph"``), so
all clusterings use the same algorithm. Clusters are numbered by size, 0 being the largest.

Comparison: adjusted Rand index (ARI) and normalized mutual information (NMI) between every
pair of clusterings (and external labels when given), and a table of what the joint
clustering adds: joint clusters that split a cluster of one modality, with the marker of
the other modality that drives the split.
"""

from __future__ import annotations

import inspect
import random
import warnings
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
from mudata import MuData
from scipy import sparse
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

from anzu.config import IntegrationConfig, ProteinSettingsConfig, RnaNormalizationConfig
from anzu.findings import Finding
from anzu.labels import cluster_sort_key
from anzu.normalize import normalize_protein, normalize_rna, rna_size_factors

#: Names of the clusterings in ``obs`` of the MuData file (column: description).
CLUSTERINGS: dict[str, str] = {
    "rna:leiden": "RNA",
    "protein:leiden": "protein",
    "leiden_refined": "joint (refined)",
    "leiden_wnn": "joint (WNN)",
    "leiden_concat": "joint (concatenated PCA)",
    "leiden_mofa": "joint (MOFA+)",
}


def leiden(connectivities: sparse.spmatrix, resolution: float, seed: int) -> np.ndarray:
    """Leiden clustering (modularity) of a weighted, undirected neighbor graph with igraph.

    Parameters
    ----------
    connectivities
        Symmetric cells × cells matrix of edge weights.
    resolution
        Resolution parameter: higher gives more, smaller clusters.
    seed
        Random seed.

    Returns
    -------
    numpy.ndarray
        Cluster label per cell as strings, numbered by size ("0" is the largest).
    """
    import igraph as ig  # GPL-2.0-or-later; imported, not copied

    upper = sparse.triu(sparse.csr_matrix(connectivities), k=1).tocoo()
    graph = ig.Graph(n=connectivities.shape[0], edges=np.column_stack([upper.row, upper.col]),
                     directed=False)  # fmt: skip
    graph.es["weight"] = upper.data
    ig.set_random_number_generator(random.Random(seed))
    partition = graph.community_leiden(
        objective_function="modularity", weights="weight", resolution=resolution,
        n_iterations=2,
    )  # fmt: skip
    membership = np.asarray(partition.membership)
    order = np.argsort(-np.bincount(membership), kind="stable")
    rank = np.empty_like(order)
    rank[order] = np.arange(len(order))
    return rank[membership].astype(str)


def _categorical(labels: np.ndarray) -> pd.Categorical:
    """Cluster labels as a categorical with numeric order ("2" before "10").

    Parameters
    ----------
    labels
        Labels such as "0", "1", ... or refined labels such as "3.0" and "3.CD68+".

    Returns
    -------
    pandas.Categorical
        Ordered by number, subclusters after their anchor cluster.
    """
    categories = sorted(pd.unique(labels), key=cluster_sort_key)
    return pd.Categorical(labels, categories=categories)


def clustering_stability(connectivities: sparse.spmatrix, labels: pd.Series, resolution: float,
                         settings: IntegrationConfig) -> tuple[dict, pd.DataFrame]:  # fmt: skip
    """How much a clustering depends on the random seed, overall and per cluster.

    Leiden runs again on the same graph with other seeds (``seed + 1``, ``seed + 2``, ...),
    and every repeat is compared with ``labels``. The graph is not built again: that takes
    much longer than Leiden and adds little to the differences that Leiden's seed makes.

    A stable clustering is not necessarily a meaningful one (tile seams can form stable
    clusters), but the borders of an unstable one are arbitrary.

    Parameters
    ----------
    connectivities
        The cells × cells graph that ``labels`` was made from.
    labels
        Cluster per cell, from :func:`leiden` with ``settings.seed``, in the graph's order.
    resolution
        Leiden resolution that ``labels`` was made with.
    settings
        Integration settings (``seed`` and ``stability``).

    Returns
    -------
    tuple
        A summary of the clustering: ``n_repeats``, ``ari_mean``, ``ari_min`` and
        ``ari_max`` over the repeats, ``n_clusters`` and the range over the repeats
        (``n_clusters_min``, ``n_clusters_max``). And a table with one row per cluster:
        ``cluster``, ``n_cells``, ``overlap_mean`` and ``overlap_min``, the Jaccard index
        with the most similar cluster of each repeat (Hennig 2007).
    """
    own = pd.Categorical(labels.astype(str))
    own = own.reorder_categories(sorted(own.categories, key=cluster_sort_key))
    sizes = np.bincount(own.codes, minlength=len(own.categories))
    scores, counts, overlaps = [], [], []
    for repeat in range(1, settings.stability.n_repeats + 1):
        again = leiden(connectivities, resolution, settings.seed + repeat).astype(int)
        # Cells per pair of clusters: rows are this clustering, columns are the repeat.
        shared = np.zeros((len(sizes), again.max() + 1))
        np.add.at(shared, (own.codes, again), 1)
        either = sizes[:, None] + shared.sum(axis=0)[None, :] - shared
        overlaps.append((shared / either).max(axis=1))
        scores.append(adjusted_rand_score(own.codes, again))
        counts.append(shared.shape[1])
    summary = {"n_repeats": len(scores), "ari_mean": float(np.mean(scores)),
               "ari_min": float(min(scores)), "ari_max": float(max(scores)),
               "n_clusters": len(sizes), "n_clusters_min": min(counts),
               "n_clusters_max": max(counts)}  # fmt: skip
    table = pd.DataFrame({"cluster": own.categories, "n_cells": sizes,
                          "overlap_mean": np.mean(overlaps, axis=0),
                          "overlap_min": np.min(overlaps, axis=0)})  # fmt: skip
    return summary, table


def _l2(matrix: np.ndarray) -> np.ndarray:
    """Scale every row to unit length.

    Parameters
    ----------
    matrix
        Cells × components.

    Returns
    -------
    numpy.ndarray
        Rows divided by their Euclidean norm (zero rows stay zero).
    """
    norm = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.where(norm > 0, norm, 1.0)


#: scanpy 1.13 and later (Python 3.13 and later) name a representation as an accessor
#: (``obsm.X_pca``, argument ``use``); scanpy 1.12, the newest release for Python 3.12, takes
#: the bare name (argument ``use_rep``). anzu supports both.
_SCANPY_ACCESSORS = "use" in inspect.signature(sc.pp.neighbors).parameters


@contextmanager
def _threads_within_machine() -> Iterator[None]:
    """Limit scanpy's thread count to what the machine allows, for the duration of a call.

    scanpy asks for 4 threads by default (``scanpy.settings.n_jobs``). For large datasets
    the neighbor search runs through pynndescent and numba, and numba refuses more threads
    than the machine has, so on a computer or cluster job with fewer than 4 cores the step
    would stop with an error. The setting is restored afterwards.

    Yields
    ------
    None
    """
    import numba  # a scanpy dependency

    before = sc.settings.n_jobs
    available = numba.config.NUMBA_NUM_THREADS
    if before is not None and before > available:
        sc.settings.n_jobs = available
    try:
        yield
    finally:
        sc.settings.n_jobs = before


def _neighbors(adata: ad.AnnData, rep: str, key: str, settings: IntegrationConfig) -> None:
    """k-nearest-neighbor graph on a representation in ``obsm``, stored under ``key``.

    The graphs are stored as ``scipy.sparse.csr_matrix``.

    scanpy 1.13 records the bare name (``X_pca``) in the graph's settings. Its own UMAP
    reads that bare name, but muon's WNN passes it to scanpy's newer reader, which only
    accepts accessor names (``obsm.X_pca``). For the graphs that WNN starts from
    (``neighbors_l2``) the recorded name is therefore rewritten to the accessor form. With
    scanpy 1.12 the bare name is what every reader expects, so it is left as it is.

    Parameters
    ----------
    adata
        The data, with ``obsm[rep]``.
    rep
        Key in ``obsm``.
    key
        Name of the graph: ``uns[key]`` and ``obsp`` keys (``connectivities`` and
        ``distances`` for ``"neighbors"``, else ``<key>_connectivities`` and so on).
    settings
        Integration settings (number of neighbors, seed).
    """
    representation = {"use": f"obsm.{rep}"} if _SCANPY_ACCESSORS else {"use_rep": rep}
    with warnings.catch_warnings(), _threads_within_machine():
        warnings.simplefilter("ignore", FutureWarning)  # scanpy's argument renames
        sc.pp.neighbors(adata, n_neighbors=settings.n_neighbors, **representation,
                        key_added=None if key == "neighbors" else key,
                        random_state=settings.seed)  # fmt: skip
    if key == "neighbors_l2" and _SCANPY_ACCESSORS:
        adata.uns[key]["params"]["use_rep"] = f"obsm.{rep}"
    # For large datasets scanpy stores the graphs as sparse arrays, whose rows index as 1-D;
    # muon's WNN expects the 2-D sparse matrix type.
    for suffix in ("connectivities", "distances"):
        name = suffix if key == "neighbors" else f"{key}_{suffix}"
        adata.obsp[name] = sparse.csr_matrix(adata.obsp[name])


def harmony(pcs: np.ndarray, batches: pd.Series, seed: int) -> np.ndarray:
    """Harmony correction of principal components across batches (Korsunsky et al. 2019).

    Calls harmonypy directly (the harmony extra) rather than scanpy's wrapper: scanpy 1.12's
    wrapper does not work with harmonypy 2, and scanpy 1.13's uses its own implementation
    instead of harmonypy. Calling harmonypy gives the same method on every Python version.

    Parameters
    ----------
    pcs
        Principal components, cells × components.
    batches
        Batch (section) of each cell, in the same order.
    seed
        Random seed of Harmony's clustering.

    Returns
    -------
    numpy.ndarray
        Corrected components, cells × components.

    Raises
    ------
    ImportError
        If harmonypy is not installed (``pip install anzu-spatial[harmony]``).
    """
    import harmonypy

    meta = pd.DataFrame({"batch": batches.astype(str).to_numpy()})
    result = harmonypy.run_harmony(np.asarray(pcs, dtype=np.float64), meta, "batch",
                                   random_state=seed, verbose=False)  # fmt: skip
    corrected = np.asarray(result.Z_corr)
    # harmonypy 2 returns cells × components; earlier versions components × cells.
    return corrected if corrected.shape[0] == pcs.shape[0] else corrected.T


def embed_and_cluster(adata: ad.AnnData, n_pcs: int, settings: IntegrationConfig,
                      resolution: float, harmony_key: str | None = None,
                      wnn: bool = True) -> None:  # fmt: skip
    """PCA, neighbor graphs, Leiden and UMAP for one modality (results stored in ``adata``).

    Stores ``obsm["X_pca"]`` (Harmony-corrected when ``harmony_key`` is given; the
    uncorrected components are then kept in ``obsm["X_pca_uncorrected"]``),
    ``uns["neighbors"]`` with its graphs in ``obsp``, ``obs["leiden"]`` and, if enabled,
    ``obsm["X_umap"]``. With ``wnn``, also ``obsm["X_pca_l2"]`` (unit-length rows) and
    ``uns["neighbors_l2"]`` with its graphs, which only WNN uses.

    Parameters
    ----------
    adata
        One modality, with normalized values in ``X``.
    n_pcs
        Principal components wanted (capped at the number of variables minus one).
    settings
        Integration settings.
    resolution
        Leiden resolution.
    harmony_key
        Column of ``obs`` with the batches to correct with Harmony, or None.
    wnn
        Also build the unit-length graph that WNN starts from. Leave it out when WNN is not
        run: the two extra graphs are about a quarter of the output file.
    """
    n_comps = max(1, min(n_pcs, adata.n_vars - 1, adata.n_obs - 1))
    sc.pp.pca(adata, n_comps=n_comps, random_state=settings.seed)
    if harmony_key is not None:
        adata.obsm["X_pca_uncorrected"] = adata.obsm["X_pca"]
        adata.obsm["X_pca"] = harmony(adata.obsm["X_pca"], adata.obs[harmony_key], settings.seed)
    _neighbors(adata, "X_pca", "neighbors", settings)
    if wnn:
        adata.obsm["X_pca_l2"] = _l2(adata.obsm["X_pca"])
        _neighbors(adata, "X_pca_l2", "neighbors_l2", settings)
    adata.obs["leiden"] = _categorical(
        leiden(adata.obsp["connectivities"], resolution, settings.seed)
    )
    if settings.umap:
        sc.tl.umap(adata, random_state=settings.seed)


def build_rna(
    table: ad.AnnData, cells: pd.DataFrame, settings: RnaNormalizationConfig
) -> ad.AnnData:
    """Build the RNA modality: raw counts, normalized values and scaled values.

    Parameters
    ----------
    table
        Concatenated Xenium cell tables (genes in ``X``, raw counts), indexed by cell key.
    cells
        Per-cell table indexed by cell key with ``rna_counts`` and ``cell_area_um2``.
    settings
        RNA normalization settings.

    Returns
    -------
    anndata.AnnData
        ``layers["counts"]`` (raw), ``layers["log1p"]`` (normalized), ``X`` (scaled per gene,
        clipped at 10), and ``obs["size_factor"]``. The scaled matrix is for PCA and the
        marker figures; :func:`store_normalized` replaces it before the file is written.
    """
    rna = ad.AnnData(X=sparse.csr_matrix(table.X), obs=cells.loc[table.obs_names].copy(),
                     var=pd.DataFrame(index=table.var_names))  # fmt: skip
    rna.layers["counts"] = rna.X.copy()
    factors = rna_size_factors(
        rna.obs["rna_counts"].to_numpy(),
        rna.obs["cell_area_um2"].to_numpy(),
        settings.size_factor,
        settings.target_sum,
    )
    rna.obs["size_factor"] = factors
    rna.layers["log1p"] = normalize_rna(rna.layers["counts"], factors)
    rna.X = rna.layers["log1p"].copy()
    sc.pp.scale(rna, max_value=10)
    return rna


def store_normalized(rna: ad.AnnData) -> None:
    """Put the normalized values in ``X`` instead of the scaled ones, before writing.

    Scaling centers every gene, which turns the sparse matrix into a dense one: for a whole
    section this is most of the output file (8 bytes per cell and gene). The scaled values
    are recomputed in seconds from ``X`` with ``scanpy.pp.scale(adata, max_value=10)``, so
    the file keeps the raw counts (``layers["counts"]``) and the normalized values (``X``,
    ``log1p`` of counts divided by the size factor) only.

    Parameters
    ----------
    rna
        RNA modality from :func:`build_rna`; changed in place (``layers["log1p"]`` moves
        to ``X``).
    """
    rna.X = rna.layers.pop("log1p")
    rna.uns["anzu_X"] = (
        "log1p(counts / size_factor); scaled values: scanpy.pp.scale(adata, max_value=10)"
    )


def build_protein(
    means: dict[str, pd.DataFrame],
    channels: list[str],
    analysis_compartment: dict[str, str],
    cells: pd.DataFrame,
    background: pd.DataFrame,
    settings: ProteinSettingsConfig,
    integer_image: bool,
) -> tuple[ad.AnnData, pd.DataFrame]:
    """Build the protein modality: raw means per compartment and normalized values.

    Parameters
    ----------
    means
        Per compartment ("cell", "nucleus", "cytoplasm"): cells (cell keys) by channels.
    channels
        Channels used for clustering (present in every sample, not excluded, not nuclear).
    analysis_compartment
        ``{"default": compartment, channel: compartment, ...}``.
    cells
        Per-cell table indexed by cell key (with ``sample_id``).
    background
        Background per (sample_id, channel), from the channel checks.
    settings
        Protein settings (transform, cofactor, batch correction).
    integer_image
        Whether the protein images are integer (for the automatic cofactor).

    Returns
    -------
    tuple
        The AnnData (``X`` normalized, ``layers["mean_<compartment>"]`` raw means,
        ``var["compartment"]``) and the background and cofactor used per sample and channel.
    """
    index = cells.index
    default = analysis_compartment.get("default", "cell")
    compartment = {c: analysis_compartment.get(c, default) for c in channels}
    analysis = pd.DataFrame({c: means[compartment[c]].loc[index, c] for c in channels}, index=index)
    x, used = normalize_protein(
        analysis,
        cells["sample_id"].to_numpy(),
        background,
        settings.transform,
        settings.arcsinh_cofactor,
        integer_image,
    )
    protein = ad.AnnData(X=x, obs=cells.copy(),
                         var=pd.DataFrame({"compartment": [compartment[c] for c in channels]},
                                          index=channels))  # fmt: skip
    for comp, frame in means.items():
        protein.layers[f"mean_{comp}"] = frame.loc[index, channels].to_numpy(np.float32)
    return protein, used


def joint_wnn(mdata: MuData, settings: IntegrationConfig) -> None:
    """Weighted nearest neighbors graph, Leiden clusters and UMAP (stored in ``mdata``).

    Parameters
    ----------
    mdata
        RNA and protein modalities, each with ``neighbors_l2`` computed.
    settings
        Integration settings.
    """
    import muon as mu

    with warnings.catch_warnings(), _threads_within_machine():
        warnings.simplefilter("ignore", FutureWarning)
        mu.pp.neighbors(mdata, n_neighbors=settings.n_neighbors,
                        neighbor_keys={"rna": "neighbors_l2", "protein": "neighbors_l2"},
                        n_multineighbors=settings.n_multineighbors, key_added="wnn",
                        random_state=settings.seed)  # fmt: skip
    # muon divides by each cell's neighbor bandwidth. Groups of identical cells (for example,
    # cells that are zero in every protein channel) give a zero bandwidth and undefined
    # weights, which silently spoil the joint graph and make the UMAP very slow. Stop here
    # with a clear message instead.
    weights = mdata.obs[[f"{m}:mod_weight" for m in mdata.mod]].to_numpy(float)
    bad = ~np.isfinite(weights).all(axis=1)
    if bad.any() or not np.isfinite(mdata.obsp["wnn_connectivities"].data).all():
        raise ValueError(
            f"WNN weights are undefined for {int(bad.sum())} cells. This happens when many "
            "cells have identical values in one modality (for example, zero in every protein "
            "channel). Check the protein filters in the qc step."
        )
    mdata.obs["leiden_wnn"] = _categorical(
        leiden(mdata.obsp["wnn_connectivities"], settings.leiden_resolution.joint, settings.seed)
    )
    if settings.umap:
        mu.tl.umap(mdata, neighbors_key="wnn", random_state=settings.seed)
        mdata.obsm["X_umap_wnn"] = mdata.obsm.pop("X_umap")


def wnn_weight_findings(rna_weight: pd.Series, rna_clusters: pd.Series,
                        protein_clusters: pd.Series, low: float = 0.4,
                        coverage: float = 0.9) -> list[Finding]:  # fmt: skip
    """Warn when WNN gives one modality a low weight almost everywhere.

    The check is per cluster of that modality's own clustering: if RNA's median weight is
    below ``low`` in RNA clusters that together hold at least ``coverage`` of the cells,
    WNN hardly uses RNA even where RNA defines clear clusters (and likewise for protein,
    whose weight is one minus RNA's). This happens when one modality is low-dimensional and
    smooth (a few continuous channels) and the other is sparse (counts of a few hundred
    genes), whatever their reliability.

    Parameters
    ----------
    rna_weight
        WNN weight of RNA per cell.
    rna_clusters, protein_clusters
        Each modality's own clusters per cell.
    low
        Weight below which a modality counts as hardly used.
    coverage
        Share of cells that must be in such clusters for a warning.

    Returns
    -------
    list of Finding
        Zero or one warning per modality.
    """
    findings = []
    for name, weight, clusters in (("RNA", rna_weight, rna_clusters),
                                   ("protein", 1 - rna_weight, protein_clusters)):  # fmt: skip
        medians = weight.groupby(clusters.to_numpy(), observed=True).median()
        sizes = clusters.value_counts()
        share = sizes[medians.index[medians < low]].sum() / sizes.sum()
        if share >= coverage:
            findings.append(Finding("warn", "integrate", (
                f"WNN gives {name} a median weight below {low} in clusters holding "
                f"{share:.0%} of the cells, so the joint clusters mostly follow the other "
                "modality. Check the spatial map for technical patterns; joint: refine keeps "
                "one modality in charge.")))  # fmt: skip
    return findings


def _graph_clusters(rep: np.ndarray, settings: IntegrationConfig, name: str,
                    mdata: MuData) -> sparse.csr_matrix:  # fmt: skip
    """Neighbors, Leiden and UMAP on a joint representation (stored in ``mdata``).

    Parameters
    ----------
    rep
        Cells × components.
    settings
        Integration settings.
    name
        Short name, for example ``"concat"`` (keys ``leiden_<name>``, ``X_umap_<name>``).
    mdata
        Where the results go.

    Returns
    -------
    scipy.sparse.csr_matrix
        The neighbor graph (cells × cells), which is not stored.
    """
    shell = ad.AnnData(obs=pd.DataFrame(index=mdata.obs_names), obsm={"X_rep": rep})
    _neighbors(shell, "X_rep", "neighbors", settings)
    mdata.obs[f"leiden_{name}"] = _categorical(
        leiden(shell.obsp["connectivities"], settings.leiden_resolution.joint, settings.seed)
    )
    if settings.umap:
        sc.tl.umap(shell, random_state=settings.seed)
        mdata.obsm[f"X_umap_{name}"] = shell.obsm["X_umap"]
    return shell.obsp["connectivities"]


def concat_blocks(rna_pcs: np.ndarray, protein_pcs: np.ndarray, scaling: str,
                  protein_weight: float) -> np.ndarray:  # fmt: skip
    """Put both modalities' principal components side by side, each block scaled.

    ``"mfa"`` (multiple factor analysis; Escofier and Pagès 1994, Abdi et al. 2013) divides
    each block by the standard deviation of its first component, so each block's largest
    axis has variance 1. A modality with one dominant axis (for example a regional
    intensity gradient in a few protein channels) then cannot outweigh the other.
    ``"total_variance"`` divides each block by the square root of its total variance
    instead, so both blocks have the same total variance.

    Parameters
    ----------
    rna_pcs, protein_pcs
        Cells × components of each modality (centered, as from PCA).
    scaling
        ``"mfa"`` or ``"total_variance"``.
    protein_weight
        Factor for the protein block after scaling. Distances in the joint space grow with
        the block's scale, so 0.5 halves protein's share of every distance.

    Returns
    -------
    numpy.ndarray
        Cells × (RNA components + protein components).
    """
    blocks = []
    for pcs, weight in ((rna_pcs, 1.0), (protein_pcs, protein_weight)):
        if scaling == "mfa":
            scale = np.sqrt(pcs.var(axis=0).max())  # PCA sorts by variance; max is robust
        else:
            scale = np.sqrt(pcs.var(axis=0).sum())
        blocks.append(weight * pcs / (scale if scale > 0 else 1.0))
    return np.hstack(blocks)


def joint_concat(mdata: MuData, settings: IntegrationConfig) -> sparse.csr_matrix:
    """Concatenated PCA: clusters and UMAP (in ``mdata``).

    See :func:`concat_blocks` for how the blocks are scaled and weighted.

    Parameters
    ----------
    mdata
        RNA and protein modalities with ``X_pca``.
    settings
        Integration settings.

    Returns
    -------
    scipy.sparse.csr_matrix
        The neighbor graph the clusters were made from (cells × cells).
    """
    mdata.obsm["X_concat_pca"] = concat_blocks(
        mdata["rna"].obsm["X_pca"],
        mdata["protein"].obsm["X_pca"],
        settings.concat.scaling,
        settings.concat.protein_weight,
    )
    return _graph_clusters(mdata.obsm["X_concat_pca"], settings, "concat", mdata)


def joint_mofa(mdata: MuData, settings: IntegrationConfig) -> sparse.csr_matrix:
    """MOFA+ factors, then clusters and UMAP on them (in ``mdata``).

    Parameters
    ----------
    mdata
        RNA and protein modalities.
    settings
        Integration settings.

    Returns
    -------
    scipy.sparse.csr_matrix
        The neighbor graph the clusters were made from (cells × cells).

    Raises
    ------
    ImportError
        If mofapy2 is not installed (``pip install anzu-spatial[mofa]``).
    """
    import muon as mu

    mu.tl.mofa(mdata, n_factors=settings.n_mofa_factors, seed=settings.seed, quiet=True,
               outfile=None, use_obs="union")  # fmt: skip
    return _graph_clusters(mdata.obsm["X_mofa"], settings, "mofa", mdata)


def joint_subset(rna: ad.AnnData, protein: ad.AnnData, cells: pd.Index,
                 settings: IntegrationConfig, wnn: bool) -> MuData:  # fmt: skip
    """Both modalities restricted to the cells they share, for the joint methods.

    Used when some samples have only one modality: each modality is clustered on
    all of its own cells, and the joint methods run on the cells that have both. The
    per-modality results (principal components, clusters, UMAP) are kept as they are. The
    unit-length neighbor graphs that weighted nearest neighbors (WNN) starts from are built
    again on the shared cells, because a k-nearest-neighbor graph cut down to fewer cells
    leaves some cells with fewer than k neighbors.

    Parameters
    ----------
    rna, protein
        Each modality after :func:`embed_and_cluster`.
    cells
        Cell keys present in both, in the order wanted.
    settings
        Integration settings.
    wnn
        Rebuild the graphs that WNN needs.

    Returns
    -------
    MuData
        ``rna`` and ``protein`` with the same cells.
    """
    parts = {"rna": rna[cells].copy(), "protein": protein[cells].copy()}
    if wnn:
        for part in parts.values():
            _neighbors(part, "X_pca_l2", "neighbors_l2", settings)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="var_names are not unique")
        return MuData(parts)


def merge_joint(mdata: MuData, joint: MuData) -> None:
    """Copy the results of the joint methods from a subset of cells into the whole data.

    Clusterings (``leiden_*``) and WNN weights become ``obs`` columns that are missing for
    cells outside the subset; joint embeddings (``obsm`` keys starting with ``X_``) get rows
    of NaN there; joint graphs (``obsp``) get empty rows and columns.

    Parameters
    ----------
    mdata
        All cells (changed in place).
    joint
        The subset from :func:`joint_subset`, after the joint methods ran.
    """
    rows = mdata.obs_names.get_indexer(joint.obs_names)
    n = mdata.n_obs
    for column in joint.obs.columns:
        if column.startswith("leiden_") or column.endswith(":mod_weight"):
            mdata.obs[column] = joint.obs[column].reindex(mdata.obs_names)
    for key in list(joint.obsm.keys()):
        if not key.startswith("X_"):
            continue  # MuData's own masks of which cells each modality has
        values = np.asarray(joint.obsm[key], dtype=float)
        full = np.full((n, values.shape[1]), np.nan)
        full[rows] = values
        mdata.obsm[key] = full
    for key in list(joint.obsp.keys()):
        graph = sparse.coo_matrix(joint.obsp[key])
        mdata.obsp[key] = sparse.csr_matrix((graph.data, (rows[graph.row], rows[graph.col])),
                                            shape=(n, n))  # fmt: skip
    if "mofa" in joint.uns:
        mdata.uns["mofa"] = joint.uns["mofa"]
    if "LFs" in joint.varm and list(joint.var_names) == list(mdata.var_names):
        mdata.varm["LFs"] = joint.varm["LFs"]


def compare_clusterings(obs: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """ARI and NMI between every pair of clusterings (or labels).

    Parameters
    ----------
    obs
        Per-cell table with the clustering columns.
    columns
        Columns to compare (cells missing a value in either are left out of that pair).

    Returns
    -------
    pandas.DataFrame
        One row per pair: ``a``, ``b``, ``n_cells``, ``ari``, ``nmi``.
    """
    rows = []
    for i, a in enumerate(columns):
        for b in columns[i + 1 :]:
            ok = obs[a].notna() & obs[b].notna()
            x, y = obs.loc[ok, a].astype(str), obs.loc[ok, b].astype(str)
            rows.append(
                {
                    "a": a,
                    "b": b,
                    "n_cells": int(ok.sum()),
                    "ari": adjusted_rand_score(x, y) if ok.any() else np.nan,
                    "nmi": normalized_mutual_info_score(x, y) if ok.any() else np.nan,
                }
            )
    return pd.DataFrame(rows)


def joint_additions(
    joint: pd.Series,
    rna: pd.Series,
    protein: pd.Series,
    rna_values: pd.DataFrame,
    protein_values: pd.DataFrame,
    min_share: float = 0.1,
) -> pd.DataFrame:
    """Describe what the joint clustering adds over each single modality.

    For every joint cluster: its best-matching RNA and protein clusters (most of its
    cells), and whether it splits one of them, that is, the single-modality cluster is
    divided over two or more joint clusters that each hold at least ``min_share`` of it.
    For a joint cluster that splits an RNA cluster, the protein channel that differs most
    between it and the rest of that RNA cluster is reported (the protein side drives the
    split), and the other way around for gene markers.

    Parameters
    ----------
    joint, rna, protein
        Cluster labels per cell (same index).
    rna_values
        Scaled RNA values (cells by genes), for the marker that drives a split.
    protein_values
        Normalized protein values (cells by channels).
    min_share
        Smallest share of a single-modality cluster for a joint cluster to count as a part.

    Returns
    -------
    pandas.DataFrame
        One row per joint cluster.
    """
    rows = []
    for j in joint.cat.categories if hasattr(joint, "cat") else sorted(joint.unique()):
        inside = joint == j
        row: dict = {"joint_cluster": str(j), "n_cells": int(inside.sum())}
        for name, labels, other_values in (
            ("rna", rna, protein_values),
            ("protein", protein, rna_values),
        ):
            counts = labels[inside].value_counts()
            best = counts.index[0]
            share_of_joint = counts.iloc[0] / inside.sum()
            in_best = labels == best
            parts = joint[in_best].value_counts(normalize=True)
            splits = (parts >= min_share).sum() >= 2 and parts.get(j, 0) >= min_share
            row[f"best_{name}_cluster"] = str(best)
            row[f"share_of_best_{name}_cluster"] = float(parts.get(j, 0.0))
            row[f"best_{name}_cluster_share_of_joint"] = float(share_of_joint)
            row[f"splits_{name}_cluster"] = bool(splits)
            if splits:
                rest = in_best & ~inside
                diff = other_values[inside].mean() - other_values[rest].mean()
                top = diff.abs().sort_values(ascending=False).index[:2]
                row[f"{name}_split_driven_by"] = ", ".join(
                    f"{m} ({'+' if diff[m] > 0 else '-'}{abs(diff[m]):.2f})" for m in top
                )
            else:
                row[f"{name}_split_driven_by"] = ""
        rows.append(row)
    return pd.DataFrame(rows)


@dataclass
class IntegrationResult:
    """Everything the integration step produces.

    Parameters
    ----------
    mdata
        The MuData object written to ``anzu.h5mu``.
    metrics
        ARI and NMI between clusterings.
    additions
        What the joint clustering adds.
    normalization
        Background and arcsinh cofactor per sample and channel.
    findings
        Findings of the step.
    """

    mdata: MuData
    metrics: pd.DataFrame
    additions: pd.DataFrame
    normalization: pd.DataFrame
    findings: list[Finding] = field(default_factory=list)
