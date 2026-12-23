"""Anchored refinement: cluster one modality, then let the other modality split its clusters.

Why this exists
---------------
Graph-based joint methods such as weighted nearest neighbors (WNN; Hao et al. 2021) weigh
each modality per cell by how well it predicts the cell's neighbors. They were designed for
CITE-seq, where both modalities are counts from the same droplet and of similar quality.
In same-section spatial data the two modalities can differ a lot: sparse RNA counts from a
few hundred genes next to a handful of continuous, smooth protein intensities that also
carry technical structure (tile seams, regional staining gradients). A low-dimensional,
smooth modality predicts its own neighbors easily, so WNN then leans on it for nearly every
cell, and the technical structure ends up in the joint clusters.

Anchored refinement keeps one modality (the anchor) in charge of the cluster structure. The
other modality (the refining modality) may only split an anchor cluster, and only when:

- the split leaves subclusters of a useful size (``min_cells``, ``min_fraction``);
- the split is stable: clustering random subsamples of the anchor cluster gives the same
  split (mean adjusted Rand index at least ``min_stability``; the subsampling idea follows
  Ben-Hur et al. 2002);
- every subcluster appears in several samples (``min_samples``), so a split that exists in
  one section only (often a technical difference) is rejected.

This is the familiar sub-clustering step of single-cell analysis (cluster, then cluster
again within a cluster), with the second step done on the other modality and guarded by
the checks above.

Two ways to split
-----------------
- ``clusters``: Leiden clustering of the anchor cluster's cells on the refining modality's
  principal components.
- ``markers``: high and low calls per feature, then a split by the most balanced
  marker(s). Genes are high from ``rna_min_count`` counts. Protein channels are called per
  sample in one of two ways (``gating``):

  - ``reference`` (default): a cell is high when it is brighter than ``reference_quantile``
    (0.99) of a negative reference in its own sample. The reference is the anchor clusters
    with the lowest mean in that channel, together holding ``reference_share`` of the
    sample's cells, or a control channel (``controls``): one imaged with the same dye whose
    target is (nearly) absent. This follows the limit of blank of clinical chemistry (a
    high quantile of blank measurements; Armbruster and Pry 2008) and positivity against
    controls in flow cytometry (Maecker and Trotter 2006); using cells that should be
    negative as the reference follows RESTORE (Chang et al. 2020). It needs no bimodal
    histogram, which dim tissue channels rarely give, and it calls few cells high when a
    channel has no signal above its reference. Subclusters are named "CD68hi"/"CD68lo".
  - ``mixture``: a two-component Gaussian mixture, used only where the two components are
    clearly apart (Ashman's D at least ``min_separation``; Ashman et al. 1994).
    Subclusters are named "CD68+"/"CD68-".

  Calls are robust to smooth intensity gradients within the high or low range, and the
  result is easy to read ("microglia, CD68hi"). Gating per sample does not remove tile
  seams that cross the threshold.

The anchor is the modality with more features unless set (``refine.anchor``).

Spatial check: suspected tiling artifacts (a flag, not a filter)
-----------------------------------------------------------------
Tile seams and regional staining differences recur in every section, so the sample check
above does not catch them. After refinement, each subcluster is compared with its anchor
cluster on a grid of square blocks (``block_um``) in each section: how differently are the
two spread over the blocks? The measure is the total variation distance between the two
block distributions (half the sum of absolute differences of the fractions per block),
minus the distance that random labels of the same size would give (a permutation null,
because small groups look concentrated by chance), scaled so that 0 means "spread like its
cluster" and 1 means "in entirely different blocks". Subclusters above
``flag_concentration`` (median over the samples where they appear) are flagged as a
suspected tiling artifact, to be confirmed on their map. A high value does not prove an
artifact: a real cell state can be regional
(for example cells of one type in white matter and in gray matter). This check is anzu's
own heuristic. The table also lists the subcluster's driving channels that channel quality
control (QC) flagged for suspected tiling.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import anndata as ad
import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score
from sklearn.mixture import GaussianMixture

from anzu.config import IntegrationConfig, RefineConfig
from anzu.labels import cluster_sort_key

#: Columns of the refinement table, one row per anchor cluster.
REFINE_COLUMNS = (
    "anchor_cluster", "n_cells", "split", "n_subclusters", "reason", "stability", "markers",
    "subclusters", "flags",
)  # fmt: skip

#: Columns of the subcluster table, one row per subcluster of a split anchor cluster.
SUBCLUSTER_COLUMNS = (
    "subcluster", "anchor_cluster", "n_cells", "drivers", "concentration",
    "concentration_max", "n_samples_checked", "tiled_drivers", "suspected_tiling_artifact",
)  # fmt: skip

#: Largest number of cells per sample used to fit a gating mixture (all cells are called).
GATE_FIT_CELLS = 50_000

#: Random relabelings per sample and subcluster for the spatial check's null distance.
N_PERMUTATIONS = 20


def choose_anchor(n_rna_features: int, n_protein_features: int, setting: str) -> str:
    """Pick the anchor modality.

    Parameters
    ----------
    n_rna_features, n_protein_features
        Genes and protein channels used for clustering.
    setting
        ``"auto"``, ``"rna"`` or ``"protein"``.

    Returns
    -------
    str
        ``"rna"`` or ``"protein"``. ``"auto"`` gives the modality with more features, and
        RNA when they are equal.
    """
    if setting != "auto":
        return setting
    return "protein" if n_protein_features > n_rna_features else "rna"


# ---- clusters mode --------------------------------------------------------------------------


def _subcluster(rep: np.ndarray, settings: IntegrationConfig, resolution: float) -> np.ndarray:
    """Leiden clusters of a set of cells on a representation.

    Parameters
    ----------
    rep
        Cells × components.
    settings
        Integration settings (neighbors, seed).
    resolution
        Leiden resolution.

    Returns
    -------
    numpy.ndarray
        Integer label per cell, 0 being the largest cluster.
    """
    from anzu.integrate import _neighbors, leiden  # here to avoid a circular import

    shell = ad.AnnData(obs=pd.DataFrame(index=np.arange(len(rep)).astype(str)),
                       obsm={"X_rep": np.ascontiguousarray(rep)})  # fmt: skip
    _neighbors(shell, "X_rep", "neighbors", settings)
    return leiden(shell.obsp["connectivities"], resolution, settings.seed).astype(int)


def merge_small(rep: np.ndarray, labels: np.ndarray, min_cells: int,
                min_fraction: float) -> np.ndarray:  # fmt: skip
    """Merge subclusters that are too small into the nearest large one.

    A subcluster is too small when it has fewer than ``min_cells`` cells or less than
    ``min_fraction`` of all cells. Each small subcluster joins the large subcluster whose
    centroid (mean of ``rep``) is closest to its own.

    Parameters
    ----------
    rep
        Cells × components.
    labels
        Integer subcluster per cell.
    min_cells
        Smallest size in cells.
    min_fraction
        Smallest size as a fraction of all cells.

    Returns
    -------
    numpy.ndarray
        Integer labels renumbered by size (0 the largest). All zeros when no subcluster is
        large enough.
    """
    limit = max(min_cells, min_fraction * len(labels))
    ids, sizes = np.unique(labels, return_counts=True)
    large = ids[sizes >= limit]
    if len(large) == 0:
        return np.zeros(len(labels), dtype=int)
    centroids = {i: rep[labels == i].mean(axis=0) for i in ids}
    out = labels.copy()
    for i in ids[sizes < limit]:
        nearest = min(large, key=lambda j: np.linalg.norm(centroids[i] - centroids[j]))
        out[labels == i] = nearest
    _, inverse, counts = np.unique(out, return_inverse=True, return_counts=True)
    rank = np.empty(len(counts), dtype=int)
    rank[np.argsort(-counts, kind="stable")] = np.arange(len(counts))
    return rank[inverse]


def _samples_with(samples: np.ndarray, min_cells: int) -> list[str]:
    """List the samples that hold at least ``min_cells`` of a set of cells.

    Parameters
    ----------
    samples
        Sample ID per cell of the set.
    min_cells
        Smallest number of cells.

    Returns
    -------
    list of str
        Sample IDs.
    """
    names, counts = np.unique(samples, return_counts=True)
    return [str(n) for n, c in zip(names, counts, strict=True) if c >= min_cells]


def present_in_samples(labels: np.ndarray, samples: np.ndarray, settings: RefineConfig) -> bool:
    """Whether every subcluster appears in enough samples.

    A subcluster appears in a sample when it holds at least ``min_sample_share`` of that
    sample's cells of the anchor cluster. Only samples with at least ``min_cells`` cells of
    the anchor cluster count, and the number needed is ``min_samples`` or the number of
    such samples, whichever is smaller.

    Parameters
    ----------
    labels
        Subcluster per cell of one anchor cluster.
    samples
        Sample ID per cell.
    settings
        Refinement settings.

    Returns
    -------
    bool
        True when every subcluster appears in enough samples.
    """
    counted = _samples_with(samples, settings.min_cells)
    needed = max(1, min(settings.min_samples, len(counted)))
    for k in np.unique(labels):
        seen = sum(np.mean(labels[samples == s] == k) >= settings.min_sample_share for s in counted)
        if seen < needed:
            return False
    return True


def stability(rep: np.ndarray, labels: np.ndarray, settings: IntegrationConfig) -> float:
    """Mean ARI between the split of random subsamples and the split of all cells.

    Each repeat clusters a random ``subsample`` fraction of the cells again (same
    resolution, same merging of small subclusters) and compares the result with ``labels``
    on those cells.

    Parameters
    ----------
    rep
        Cells × components of the refining modality, for one anchor cluster.
    labels
        Split of all cells (after merging).
    settings
        Integration settings (``refine`` holds the repeats and subsample fraction).

    Returns
    -------
    float
        Mean ARI over the repeats (1.0 when ``n_repeats`` is 0).
    """
    r = settings.refine
    if r.n_repeats == 0:
        return 1.0
    rng = np.random.default_rng(settings.seed)
    scores = []
    for _ in range(r.n_repeats):
        pick = np.sort(rng.choice(len(rep), int(r.subsample * len(rep)), replace=False))
        again = merge_small(rep[pick], _subcluster(rep[pick], settings, r.resolution),
                            r.min_cells, r.min_fraction)  # fmt: skip
        scores.append(adjusted_rand_score(labels[pick], again))
    return float(np.mean(scores))


def _split_by_clusters(
    rep: np.ndarray, samples: np.ndarray, settings: IntegrationConfig
) -> tuple[np.ndarray | None, str, float]:
    """Try to split one anchor cluster by clustering the refining modality.

    Parameters
    ----------
    rep
        Cells × components of the refining modality, for the anchor cluster's cells.
    samples
        Sample ID per cell.
    settings
        Integration settings.

    Returns
    -------
    tuple
        Subcluster per cell (or None when there is no accepted split), the reason when
        there is none, and the stability (NaN when not tested).
    """
    r = settings.refine
    if len(rep) < 2 * r.min_cells:
        return None, "too small to split", np.nan
    labels = merge_small(rep, _subcluster(rep, settings, r.resolution), r.min_cells,
                         r.min_fraction)  # fmt: skip
    if labels.max() == 0:
        return None, "no separate groups", np.nan
    if not present_in_samples(labels, samples, r):
        return None, f"a subcluster appears in fewer than {r.min_samples} samples", np.nan
    score = stability(rep, labels, settings)
    if score < r.min_stability:
        return None, f"unstable (mean ARI {score:.2f})", score
    return labels, "", score


# ---- markers mode ---------------------------------------------------------------------------


def ashman_d(mean1: float, mean2: float, var1: float, var2: float) -> float:
    """Ashman's D: how far apart two normal components are (above 2: clearly bimodal).

    Parameters
    ----------
    mean1, mean2
        Component means.
    var1, var2
        Component variances.

    Returns
    -------
    float
        ``sqrt(2) * |mean1 - mean2| / sqrt(var1 + var2)``.
    """
    return float(np.sqrt(2) * abs(mean1 - mean2) / np.sqrt(var1 + var2))


def gate_protein(values: pd.DataFrame, samples: np.ndarray, min_separation: float,
                 seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:  # fmt: skip
    """Positive and negative calls per protein channel and sample.

    Per sample and channel, a two-component Gaussian mixture is fitted to the normalized
    values (at most ``GATE_FIT_CELLS`` cells, chosen at random). When the components are
    clearly apart (Ashman's D at least ``min_separation``), a cell is positive if the
    component with the higher mean is the more likely one. Otherwise the channel cannot be
    called in that sample and its calls are missing.

    Parameters
    ----------
    values
        Normalized protein values, cells by channels.
    samples
        Sample ID per cell.
    min_separation
        Smallest Ashman's D.
    seed
        Random seed for the subsample and the mixture fit.

    Returns
    -------
    tuple
        Calls (cells by channels: 1.0 positive, 0.0 negative, NaN not callable) and a table
        per sample and channel: ``separation``, ``callable``, ``positive_fraction``.
    """
    rng = np.random.default_rng(seed)
    calls = pd.DataFrame(np.nan, index=values.index, columns=values.columns)
    rows = []
    for s in pd.unique(samples):
        rows_s = np.flatnonzero(samples == s)
        fit_rows = rows_s
        if len(rows_s) > GATE_FIT_CELLS:
            fit_rows = np.sort(rng.choice(rows_s, GATE_FIT_CELLS, replace=False))
        for channel in values.columns:
            x = values[channel].to_numpy(float)
            fit = x[fit_rows][np.isfinite(x[fit_rows])].reshape(-1, 1)
            separation, ok, positive = np.nan, False, np.nan
            if len(fit) >= 20 and np.ptp(fit) > 0:
                gmm = GaussianMixture(2, random_state=seed).fit(fit)
                means, variances = gmm.means_.ravel(), gmm.covariances_.ravel()
                separation = ashman_d(means[0], means[1], variances[0], variances[1])
                ok = separation >= min_separation and gmm.weights_.min() >= 0.01
                if ok:
                    high = int(np.argmax(means))
                    xs = x[rows_s]
                    good = np.isfinite(xs)
                    called = np.full(len(xs), np.nan)
                    called[good] = gmm.predict(xs[good].reshape(-1, 1)) == high
                    calls.iloc[rows_s, calls.columns.get_loc(channel)] = called
                    positive = float(np.nanmean(called))
            rows.append({"sample_id": str(s), "channel": channel, "separation": separation,
                         "callable": bool(ok), "positive_fraction": positive})  # fmt: skip
    return calls, pd.DataFrame(rows)


def gate_by_reference(raw: pd.DataFrame, channels: list[str], anchor_labels: pd.Series,
                      samples: np.ndarray,
                      r: RefineConfig) -> tuple[pd.DataFrame, pd.DataFrame]:  # fmt: skip
    """High and low calls per protein channel and sample, against a negative reference.

    Per sample and channel, the reference is either the control channel named in
    ``r.controls`` (all cells of the sample) or the anchor clusters with the lowest mean in
    the channel, taken in order until they hold ``r.reference_share`` of the sample's cells.
    A cell is high when its value is above the ``r.reference_quantile`` quantile of the
    reference (strictly above, so tied values at the threshold, common in 8-bit images,
    count as low).

    The comparison uses raw cell means. Within one sample and channel, background
    subtraction, arcsinh and the z-score are monotonic, so a cluster reference gives the
    same calls on raw or normalized values; a control channel must be compared on the same
    raw scale.

    Parameters
    ----------
    raw
        Raw cell means, cells by channels (including control channels), same cell order.
    channels
        Channels to call.
    anchor_labels
        Anchor cluster per cell, same order.
    samples
        Sample ID per cell.
    r
        Refinement settings.

    Returns
    -------
    tuple
        Calls (cells by channels: 1.0 high, 0.0 low, NaN not measured) and a table per
        sample and channel: ``reference`` (the clusters or control used), ``threshold``
        (raw intensity), ``reference_high_fraction``, ``high_fraction`` (all cells),
        ``best_cluster`` and ``best_cluster_high_fraction`` (the anchor cluster with the
        most high cells, among those with at least ``min_cells`` cells in the sample).
    """
    labels = anchor_labels.astype(str).to_numpy()
    calls = pd.DataFrame(np.nan, index=raw.index, columns=channels)
    rows = []
    for s in pd.unique(samples):
        in_s = samples == s
        lab = labels[in_s]
        sizes = pd.Series(lab).value_counts()
        for channel in channels:
            x = raw.loc[in_s, channel].to_numpy(float)
            control = r.controls.get(channel)
            ref, note = None, ""
            if control is not None and control in raw.columns:
                ref = raw.loc[in_s, control].to_numpy(float)
                ref = ref[np.isfinite(ref)]
                if ref.size:
                    note = f"control {control}"
                else:
                    ref, note = None, f" (control {control} not measured here)"
            if ref is None:
                # Lowest-mean clusters first (means, not medians: in 8-bit data most cell
                # medians of a dim channel are 0), until they hold reference_share.
                means = pd.Series(x).groupby(lab).mean().sort_values()
                share = (sizes.reindex(means.index) / in_s.sum()).cumsum()
                taken = list(means.index[: int((share < r.reference_share).sum()) + 1])
                ref = x[np.isin(lab, taken) & np.isfinite(x)]
                taken = sorted(taken, key=cluster_sort_key)
                note = "clusters " + ", ".join(taken) + note
            if ref.size == 0 or not np.isfinite(x).any():
                rows.append({"sample_id": str(s), "channel": channel, "reference": note,
                             "threshold": np.nan, "reference_high_fraction": np.nan,
                             "high_fraction": np.nan, "best_cluster": "",
                             "best_cluster_high_fraction": np.nan})  # fmt: skip
                continue
            threshold = float(np.quantile(ref, r.reference_quantile))
            called = np.where(np.isfinite(x), (x > threshold).astype(float), np.nan)
            calls.loc[in_s, channel] = called
            per_cluster = pd.Series(called).groupby(lab).mean()
            per_cluster = per_cluster[sizes.reindex(per_cluster.index) >= r.min_cells]
            best = per_cluster.idxmax() if len(per_cluster) else ""
            rows.append({
                "sample_id": str(s), "channel": channel, "reference": note,
                "threshold": threshold,
                "reference_high_fraction": float(np.mean(ref > threshold)),
                "high_fraction": float(np.nanmean(called)),
                "best_cluster": best,
                "best_cluster_high_fraction": float(per_cluster.max()) if len(per_cluster)
                else np.nan,
            })  # fmt: skip
    return calls, pd.DataFrame(rows)


def _split_by_markers(calls: pd.DataFrame, samples: np.ndarray, r: RefineConfig,
                      suffixes: tuple[str, str] = ("+", "-"),
                      ) -> tuple[np.ndarray | None, str, list[str]]:  # fmt: skip
    """Try to split one anchor cluster by its most balanced marker(s).

    A marker is a candidate when, in each sample that has at least ``min_cells`` cells of
    the anchor cluster and in which the marker can be called, between ``min_positive`` and
    ``1 - min_positive`` of those cells are positive, and there are at least
    ``min_samples`` such samples (capped as in :func:`present_in_samples`). Candidates are
    ranked by their least balanced sample (the smallest ``min(p, 1 - p)``); the best
    ``max_markers`` define the subclusters. Cells whose sample cannot call a chosen marker
    keep the anchor label.

    Parameters
    ----------
    calls
        Calls for the anchor cluster's cells (1.0, 0.0 or NaN), cells by features.
    samples
        Sample ID per cell.
    r
        Refinement settings.
    suffixes
        Name parts for high and low calls: ("+", "-") for mixture gating and genes,
        ("hi", "lo") for reference gating.

    Returns
    -------
    tuple
        Subcluster name per cell ("CD68+" and "CD68-", or "CD68hi" and "CD68lo"; "" for
        cells without a call), or None when there is no accepted split; the reason when
        there is none (with the best marker's share of high cells in its least balanced
        sample); the markers.
    """
    if len(calls) < 2 * r.min_cells:
        return None, "too small to split", []
    counted = _samples_with(samples, r.min_cells)
    needed = max(1, min(r.min_samples, len(counted)))
    scores, best = {}, {}
    for feature in calls.columns:
        balance = []
        for s in counted:
            # A channel can be uncallable in one sample (all calls missing there); that
            # sample then gives no balance for it rather than an empty-mean warning.
            values = calls.loc[samples == s, feature].to_numpy(float)
            values = values[np.isfinite(values)]
            if values.size:
                p = values.mean()
                balance.append(min(p, 1 - p))
        if len(balance) >= needed:
            # The least balanced sample decides, for the split and for the "closest" note.
            best[feature] = min(balance)
            if min(balance) >= r.min_positive:
                scores[feature] = min(balance)
    if not scores:
        reason = "no marker splits it in enough samples"
        if best:
            top = max(best, key=best.get)
            reason += (f" (closest: {top}, minority share {best[top]:.0%} in its least "
                       "balanced sample)")  # fmt: skip
        return None, reason, []
    chosen = sorted(scores, key=lambda f: -scores[f])[: r.max_markers]
    while chosen:
        sub = calls[chosen].to_numpy(float)
        known = np.isfinite(sub).all(axis=1)
        names = np.array([""] * len(calls), dtype=object)
        high, low = suffixes
        names[known] = ["".join(f"{f}{high if v else low}"
                                for f, v in zip(chosen, row, strict=True))
                        for row in sub[known]]  # fmt: skip
        sizes = pd.Series(names[known]).value_counts()
        limit = max(r.min_cells, r.min_fraction * known.sum())
        if len(sizes) >= 2 and sizes.min() >= limit:
            return names, "", chosen
        chosen = chosen[:-1]  # fewer markers, larger groups
    return None, "marker groups too small", []


# ---- both modes ------------------------------------------------------------------------------


def _drivers(values: pd.DataFrame, inside: np.ndarray, rest: np.ndarray,
             n: int = 2) -> tuple[str, list[str]]:  # fmt: skip
    """Name the features that differ most between a subcluster and the rest of its cluster.

    Parameters
    ----------
    values
        Normalized values of the refining modality for the anchor cluster's cells.
    inside, rest
        Boolean masks of the subcluster and the other cells of the anchor cluster.
    n
        Number of features to report.

    Returns
    -------
    tuple
        Text such as ``"CD68 +1.20, CD45 +0.40"`` (difference of means), and the features.
    """
    diff = values[inside].mean() - values[rest].mean()
    top = list(diff.abs().sort_values(ascending=False).index[:n])
    return ", ".join(f"{f} {diff[f]:+.2f}" for f in top), top


@dataclass
class RefineResult:
    """What anchored refinement produces.

    Parameters
    ----------
    labels
        Refined cluster per cell: the anchor cluster ("3") or a subcluster ("3.0", "3.1"
        in clusters mode, "3.CD68+" in markers mode).
    table
        One row per anchor cluster (see ``REFINE_COLUMNS``).
    anchor
        ``"rna"`` or ``"protein"``.
    mode
        ``"clusters"`` or ``"markers"``.
    subclusters
        One row per subcluster of a split anchor cluster (see ``SUBCLUSTER_COLUMNS``); the
        spatial check columns are filled by :func:`spatial_check`.
    gating
        Markers mode with protein refining: the gating table per sample and channel.
    """

    labels: pd.Series
    table: pd.DataFrame
    anchor: str
    mode: str
    subclusters: pd.DataFrame = field(
        default_factory=lambda: pd.DataFrame(columns=list(SUBCLUSTER_COLUMNS))
    )
    gating: pd.DataFrame = field(default_factory=pd.DataFrame)


def refine(anchor_labels: pd.Series, refining_rep: np.ndarray, refining_values: pd.DataFrame,
           samples: pd.Series, settings: IntegrationConfig, anchor: str,
           calls: pd.DataFrame | None = None) -> RefineResult:  # fmt: skip
    """Split anchor clusters by the refining modality where the split holds up.

    Parameters
    ----------
    anchor_labels
        Anchor cluster per cell (categorical of "0", "1", ...), indexed by cell key.
    refining_rep
        Principal components of the refining modality, same cell order (clusters mode).
    refining_values
        Normalized values of the refining modality, cells by features, same order (for the
        table of what drives each split).
    samples
        Sample ID per cell, same order.
    settings
        Integration settings.
    anchor
        ``"rna"`` or ``"protein"`` (recorded only).
    calls
        Positive and negative calls of the refining modality, cells by features
        (markers mode; required there).

    Returns
    -------
    RefineResult
        Refined labels and the refinement table.
    """
    r = settings.refine
    if r.mode == "markers" and calls is None:
        raise ValueError("markers mode needs the refining modality's calls")
    labels = anchor_labels.astype(str).to_numpy().astype(object)
    sample_ids = samples.astype(str).to_numpy()
    order = sorted(pd.unique(labels), key=cluster_sort_key)
    # Reference-gated protein calls are "brighter than the reference", not proof of a
    # positive population, so they are named high and low ("CD68hi").
    protein_reference = anchor == "rna" and r.gating == "reference"
    suffixes = ("hi", "lo") if protein_reference else ("+", "-")
    if calls is not None:
        # Features the user does not want to split clusters by (for example extracellular
        # matrix channels) are left out of the split only; they were still gated.
        calls = calls[[c for c in calls.columns if c not in set(r.exclude_markers)]]
    rows, sub_rows = [], []
    for a in order:
        idx = np.flatnonzero(labels == a)
        row = dict.fromkeys(REFINE_COLUMNS, "")
        row.update({"anchor_cluster": a, "n_cells": len(idx), "split": False,
                    "n_subclusters": 1, "stability": np.nan})  # fmt: skip
        if r.mode == "clusters":
            sub, reason, score = _split_by_clusters(refining_rep[idx], sample_ids[idx], settings)
            row["stability"] = score
            names = None if sub is None else sub.astype(str)
        else:
            names, reason, markers = _split_by_markers(calls.iloc[idx], sample_ids[idx], r,
                                                       suffixes)  # fmt: skip
            row["markers"] = ", ".join(markers)
        row["reason"] = reason
        if names is not None:
            row["split"] = True
            values = refining_values.iloc[idx]
            parts = []
            groups = [g for g in pd.Series(names).value_counts().index if g != ""]
            for g in groups:
                inside = names == g
                rest = (names != g) & (names != "")
                text, features = _drivers(values, inside, rest)
                parts.append(f"{a}.{g} ({int(inside.sum()):,}): {text}")
                sub_rows.append({"subcluster": f"{a}.{g}", "anchor_cluster": a,
                                 "n_cells": int(inside.sum()), "drivers": text,
                                 "driver_features": features})  # fmt: skip
                labels[idx[inside]] = f"{a}.{g}"
            row["n_subclusters"] = len(groups)
            row["subclusters"] = "; ".join(parts)
        rows.append(row)
    categories = sorted(pd.unique(labels), key=cluster_sort_key)
    result = pd.Series(pd.Categorical(labels, categories=categories), index=anchor_labels.index)
    subclusters = pd.DataFrame(sub_rows, columns=[*SUBCLUSTER_COLUMNS, "driver_features"])
    subclusters = subclusters.sort_values("subcluster", key=lambda c: c.map(cluster_sort_key),
                                          ignore_index=True)  # fmt: skip
    return RefineResult(result, pd.DataFrame(rows, columns=list(REFINE_COLUMNS)), anchor, r.mode,
                        subclusters)  # fmt: skip


# ---- spatial check ---------------------------------------------------------------------------


def _block_distance(inside: np.ndarray, blocks: np.ndarray, n_blocks: int) -> float:
    """Total variation distance between the block distribution of a group and of all cells.

    Parameters
    ----------
    inside
        Boolean mask of the group among the cells.
    blocks
        Block index per cell (0 to ``n_blocks`` - 1).
    n_blocks
        Number of blocks.

    Returns
    -------
    float
        Half the sum over blocks of the absolute difference between the group's fraction
        and all cells' fraction in that block: 0 for the same spread, 1 for no shared block.
    """
    everyone = np.bincount(blocks, minlength=n_blocks) / len(blocks)
    group = np.bincount(blocks[inside], minlength=n_blocks) / inside.sum()
    return 0.5 * float(np.abs(group - everyone).sum())


def concentration(inside: np.ndarray, xy: np.ndarray, block_um: float,
                  rng: np.random.Generator) -> float:  # fmt: skip
    """How much more a group is concentrated in some blocks than random cells of its cluster.

    Parameters
    ----------
    inside
        Boolean mask of the group (a subcluster) among the cells of its cluster, one sample.
    xy
        Cell centroids in µm (n, 2), same order.
    block_um
        Side of the square blocks in µm.
    rng
        Random generator for the permutation null.

    Returns
    -------
    float
        (observed distance - null distance) / (1 - null distance), at least 0: 0 when the
        group is spread like its cluster, 1 when it shares no block with the rest. The null
        distance is the mean over ``N_PERMUTATIONS`` random groups of the same size, which
        removes the apparent concentration of small groups.
    """
    cells = np.floor(xy / block_um).astype(np.int64)
    blocks = np.unique(cells, axis=0, return_inverse=True)[1].ravel()
    n_blocks = int(blocks.max()) + 1
    observed = _block_distance(inside, blocks, n_blocks)
    null = np.mean([_block_distance(rng.permutation(inside), blocks, n_blocks)
                    for _ in range(N_PERMUTATIONS)])  # fmt: skip
    if null >= 1:
        return 0.0
    return max(0.0, (observed - null) / (1 - null))


def spatial_check(result: RefineResult, xy: np.ndarray, samples: pd.Series,
                  tiled: dict[str, set[str]], settings: RefineConfig,
                  seed: int) -> pd.DataFrame:  # fmt: skip
    """Flag suspected tiling artifacts: subclusters in other blocks of tissue than their cluster.

    Fills the spatial columns of ``result.subclusters`` and returns the values per sample.

    Parameters
    ----------
    result
        Refinement result.
    xy
        Cell centroids in µm (n, 2), same order as ``result.labels``.
    samples
        Sample ID per cell, same order.
    tiled
        Sample ID to the channels that channel QC flagged for suspected tiling there. The
        table lists a subcluster's driving channels among them, with the number of samples
        flagged.
    settings
        Refinement settings (``block_um``, ``flag_concentration``, ``min_cells``,
        ``min_sample_share``).
    seed
        Random seed.

    Returns
    -------
    pandas.DataFrame
        One row per subcluster and sample where it was checked: ``subcluster``,
        ``sample_id``, ``n_cells``, ``concentration``.
    """
    rng = np.random.default_rng(seed)
    labels = result.labels.astype(str).to_numpy()
    anchors = np.array([lab.split(".", 1)[0] for lab in labels], dtype=object)
    sample_ids = samples.astype(str).to_numpy()
    subs = result.subclusters
    rows = []
    for _, sub in subs.iterrows():
        for s in pd.unique(sample_ids):
            parent = (anchors == sub["anchor_cluster"]) & (sample_ids == s)
            inside = labels[parent] == sub["subcluster"]
            # Checked only where the cluster is large enough and the subcluster appears
            # (the same rule as the sample check of the split).
            if parent.sum() < settings.min_cells:
                continue
            if inside.sum() < max(2, settings.min_sample_share * parent.sum()):
                continue
            rows.append({"subcluster": sub["subcluster"], "sample_id": s,
                         "n_cells": int(inside.sum()),
                         "concentration": concentration(inside, xy[parent], settings.block_um,
                                                        rng)})  # fmt: skip
    per_sample = pd.DataFrame(rows, columns=["subcluster", "sample_id", "n_cells", "concentration"])
    grouped = per_sample.groupby("subcluster")["concentration"]
    subs["concentration"] = subs["subcluster"].map(grouped.median())
    subs["concentration_max"] = subs["subcluster"].map(grouped.max())
    subs["n_samples_checked"] = subs["subcluster"].map(grouped.size()).fillna(0).astype(int)
    # Driving channels with suspected tiling, with the number of sections where they were flagged
    # ("Laminin (2/4)"): in weak data most channels are tiled somewhere, so the count tells
    # a channel tiled everywhere from one tiled in a single section.
    n_samples = len(pd.unique(sample_ids))
    times = {}
    for channels in tiled.values():
        for c in channels:
            times[c] = times.get(c, 0) + 1
    subs["tiled_drivers"] = [", ".join(f"{f} ({times[f]}/{n_samples})" for f in features
                                       if f in times)
                             for features in subs["driver_features"]]  # fmt: skip
    # The flag means "suspected tiling artifact": the subcluster occupies other blocks of
    # tissue than its own cluster, which tile seams and regional staining produce. It is
    # not proof; a regional cell state does the same, so the subcluster is kept.
    subs["suspected_tiling_artifact"] = (subs["concentration"].fillna(0)
                                         >= settings.flag_concentration)  # fmt: skip
    # One line per anchor cluster in the refinement table.
    notes = {}
    for _, sub in subs[subs["suspected_tiling_artifact"]].iterrows():
        text = (f"{sub['subcluster']}: suspected tiling artifact (concentrated in blocks of "
                f"tissue, {sub['concentration']:.2f})")  # fmt: skip
        if sub["tiled_drivers"]:
            text += f", driven by channels with suspected tiling: {sub['tiled_drivers']}"
        notes.setdefault(sub["anchor_cluster"], []).append(text)
    result.table["flags"] = result.table["anchor_cluster"].map(
        lambda a: "; ".join(notes.get(a, []))
    )
    return per_sample


def rna_calls(counts: np.ndarray | object, genes: list[str], index: pd.Index,
              min_count: int) -> pd.DataFrame:  # fmt: skip
    """Positive and negative calls per gene: positive from ``min_count`` counts.

    Parameters
    ----------
    counts
        Raw counts, cells by genes (dense or sparse).
    genes
        Gene names.
    index
        Cell keys.
    min_count
        Counts needed for a positive call.

    Returns
    -------
    pandas.DataFrame
        1.0 positive, 0.0 negative; cells by genes.
    """
    dense = counts.toarray() if hasattr(counts, "toarray") else np.asarray(counts)
    return pd.DataFrame((dense >= min_count).astype(float), index=index, columns=genes)
