"""Figures for the clustering and integration step.

Up to eight clusters take the report's categorical colors. Clusterings usually have more
groups than that: up to 20 clusters then take scanpy's default 20 colors (so a cluster has
the same color here as in a scanpy plot of the same clustering), and more clusters take
further colors chosen from scanpy's 102-color palette (see :func:`cluster_palette`). With
many clusters some colors are hard to tell apart, especially with color-vision deficiency,
so clusters are also named: by their number at their median position on UMAPs, and in a
legend on the tissue maps, where most clusters are spread over the whole section.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from scanpy.plotting import palettes

from anzu.labels import cluster_sort_key
from anzu.plots.scalebar import ON_DARK, add_scale_bar
from anzu.plots.style import (
    CATEGORICAL,
    MUTED,
    SURFACE,
    TEXT_PRIMARY,
    TEXT_SECONDARY,
    apply_style,
    plt,
    save,
)

#: Most points drawn per scatter panel (a random subset beyond that, for file size).
MAX_POINTS: int = 150_000

#: Sequential map for fractions (one hue, light to dark).
SEQUENTIAL = LinearSegmentedColormap.from_list("anzu_seq", ["#f3f2ef", CATEGORICAL[0]])

#: Diverging map for z-scores: blue, neutral gray at zero, orange.
DIVERGING = LinearSegmentedColormap.from_list(
    "anzu_div", [CATEGORICAL[0], "#e6e5e0", CATEGORICAL[1]]
)


def _oklab(colors: list[str]) -> np.ndarray:
    """Convert hex colors to OKLab, a color space where distances follow perceived differences.

    Parameters
    ----------
    colors
        Hex colors ("#rrggbb").

    Returns
    -------
    numpy.ndarray
        Shape (n, 3): lightness L (0 to 1) and the two color axes a and b.
    """
    rgb = np.array([to_rgb(c) for c in colors])
    # sRGB to linear light, then to OKLab (Ottosson 2020, https://bottosson.github.io/posts/oklab/).
    linear = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    lms = linear @ np.array([[0.4122214708, 0.2119034982, 0.0883024619],
                             [0.5363325363, 0.6806995451, 0.2817188376],
                             [0.0514459929, 0.1073969566, 0.6299787005]])  # fmt: skip
    return np.cbrt(lms) @ np.array([[0.2104542553, 1.9779984951, 0.0259040371],
                                    [0.7936177850, -2.4285922050, 0.7827717662],
                                    [-0.0040720468, 0.4505937099, -0.8086757660]])  # fmt: skip


@lru_cache
def _extended_palette() -> tuple[str, ...]:
    """Colors for more than 20 clusters: scanpy's 20, then the most distinct of the rest.

    The candidates are scanpy's 102-color palette, without colors too light to see on the
    report's light background or too dark to tell from black (OKLab lightness outside 0.35 to
    0.85). Each next color is the candidate farthest (in OKLab) from every color chosen so
    far, so the colors added first differ most from the ones already used.

    Returns
    -------
    tuple of str
        Hex colors, the first 20 equal to scanpy's ``default_20``.
    """
    chosen = list(palettes.default_20)
    candidates = [c for c in dict.fromkeys(palettes.default_102) if c.lower() not in
                  {x.lower() for x in chosen}]  # fmt: skip
    lightness = _oklab(candidates)[:, 0]
    candidates = [
        c for c, light in zip(candidates, lightness, strict=True) if 0.35 <= light <= 0.85
    ]
    while candidates:
        distance = np.linalg.norm(
            _oklab(candidates)[:, None, :] - _oklab(chosen)[None, :, :], axis=2
        ).min(axis=1)
        chosen.append(candidates.pop(int(np.argmax(distance))))
    return tuple(chosen)


def cluster_palette(n: int) -> list[str]:
    """Colors for ``n`` clusters.

    Up to eight clusters use the report's categorical colors (checked for color-vision
    deficiency). Up to 20 use scanpy's default 20 colors, so the figures match a scanpy plot
    of the same clustering. Beyond 20, more colors are added from scanpy's 102-color palette
    in the order of :func:`_extended_palette`. With this many clusters some colors are close,
    which is why figures also name the clusters (labels or a legend).

    Parameters
    ----------
    n
        Number of clusters.

    Returns
    -------
    list of str
        Hex colors. Clusters beyond the palette's length are drawn in gray by the caller.
    """
    if n <= len(CATEGORICAL):
        return list(CATEGORICAL)
    if n <= len(palettes.default_20):
        return list(palettes.default_20)
    return list(_extended_palette())


def cluster_colors(labels: pd.Series) -> dict[str, str]:
    """Give every cluster a color, assigned in label order (0, 1, 2, ...).

    Colors follow the label, not the cluster size, so cluster 3 has the same color in every
    figure of one clustering (and, up to 20 clusters, in scanpy plots of it).

    Parameters
    ----------
    labels
        Cluster label per cell.

    Returns
    -------
    dict
        Label to color. Only clusters beyond the palette's length get gray.
    """
    order = sorted(labels.astype(str).unique(), key=cluster_sort_key)
    palette = cluster_palette(len(order))
    return {c: palette[i] if i < len(palette) else MUTED for i, c in enumerate(order)}


def _subset(n: int, seed: int = 0) -> np.ndarray:
    """Choose at most ``MAX_POINTS`` cells at random.

    Parameters
    ----------
    n
        Number of cells.
    seed
        Random seed.

    Returns
    -------
    numpy.ndarray
        Sorted indices.
    """
    if n <= MAX_POINTS:
        return np.arange(n)
    return np.sort(np.random.default_rng(seed).choice(n, MAX_POINTS, replace=False))


def _scatter_clusters(ax: plt.Axes, xy: np.ndarray, labels: pd.Series, size: float,
                      colors: dict[str, str] | None = None,
                      label: bool = True) -> None:  # fmt: skip
    """Draw cells colored by cluster, gray clusters underneath, with numbered labels.

    Parameters
    ----------
    ax
        Axes.
    xy
        Coordinates (n, 2).
    labels
        Cluster label per cell.
    size
        Marker size.
    colors
        Label to color. Pass the colors of all cells when one clustering is drawn over several
        panels, so a cluster keeps its color in every panel. By default the colors come from
        ``labels`` itself.
    label
        Write each cluster's number at its median position. Useful on a UMAP, where clusters
        are compact; on tissue maps most clusters are spread out, so a legend is used instead.
    """
    labels = labels.astype(str).to_numpy()
    colors = cluster_colors(pd.Series(labels)) if colors is None else colors
    pick = _subset(len(labels))
    gray = np.array([colors[c] == MUTED for c in labels[pick]])
    for mask in (gray, ~gray):
        idx = pick[mask]
        ax.scatter(xy[idx, 0], xy[idx, 1], s=size, c=[colors[c] for c in labels[idx]],
                   linewidths=0, rasterized=True)  # fmt: skip
    for c in colors if label else ():
        if not (labels == c).any():
            continue  # a cluster absent from this panel
        center = np.median(xy[labels == c], axis=0)
        ax.text(center[0], center[1], c, fontsize=7, ha="center", va="center", color=TEXT_PRIMARY,
                bbox={"boxstyle": "round,pad=0.15", "facecolor": SURFACE, "edgecolor": "none",
                      "alpha": 0.75})  # fmt: skip


def plot_umaps(panels: list[tuple[str, np.ndarray, pd.Series, pd.Series]], folder: Path) -> Path:
    """UMAP of each graph, colored by its clusters and by sample.

    Parameters
    ----------
    panels
        Per embedding: (title, UMAP coordinates, cluster labels, sample IDs).
    folder
        Figure folder.

    Returns
    -------
    Path
        The PNG file.
    """
    apply_style()
    fig, axes = plt.subplots(len(panels), 2, figsize=(9, 4.3 * len(panels)), squeeze=False,
                             layout="constrained")  # fmt: skip
    for row, (title, xy, clusters, samples) in zip(axes, panels, strict=True):
        _scatter_clusters(row[0], xy, clusters, 0.6)
        row[0].set_title(f"{title}: clusters")
        sample_values = samples.astype(str).to_numpy()
        names = list(dict.fromkeys(sample_values))
        palette = {
            s: CATEGORICAL[i] if i < len(CATEGORICAL) else MUTED for i, s in enumerate(names)
        }
        pick = _subset(len(sample_values), seed=1)
        row[1].scatter(xy[pick, 0], xy[pick, 1], s=0.6, linewidths=0, rasterized=True,
                       c=[palette[s] for s in sample_values[pick]])  # fmt: skip
        row[1].set_title(f"{title}: sample")
        handles = [plt.Line2D([], [], color=palette[s], marker="o", linestyle="", label=s)
                   for s in names]  # fmt: skip
        row[1].legend(handles=handles, loc="upper right", fontsize=7, markerscale=1.2)
        for ax in row:
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
            ax.set_xlabel("UMAP 1")
            ax.set_ylabel("UMAP 2")
    return save(fig, folder, "integration_umaps")


def plot_contingency(pairs: list[tuple[str, pd.Series, str, pd.Series]], folder: Path) -> Path:
    """Contingency heatmaps between clusterings: fraction of each row cluster per column.

    Parameters
    ----------
    pairs
        Per panel: (row name, row labels, column name, column labels).
    folder
        Figure folder.

    Returns
    -------
    Path
        The PNG file.
    """
    apply_style()
    fig, axes = plt.subplots(1, len(pairs), figsize=(5.2 * len(pairs), 5.0), squeeze=False,
                             layout="constrained")  # fmt: skip
    image = None
    for ax, (rname, rows, cname, cols) in zip(axes.ravel(), pairs, strict=True):
        table = pd.crosstab(rows.astype(str).to_numpy(), cols.astype(str).to_numpy(),
                            normalize="index")  # fmt: skip
        table = table.reindex(
            index=sorted(table.index, key=cluster_sort_key),
            columns=sorted(table.columns, key=cluster_sort_key),
        )
        image = ax.imshow(table.to_numpy(), cmap=SEQUENTIAL, vmin=0, vmax=1, aspect="auto")
        ax.set_xticks(range(table.shape[1]), table.columns, fontsize=6)
        ax.set_yticks(range(table.shape[0]), table.index, fontsize=6)
        ax.set_xlabel(f"{cname} cluster")
        ax.set_ylabel(f"{rname} cluster")
        ax.set_title(f"{rname} against {cname}")
        ax.grid(False)
    fig.colorbar(image, ax=axes.ravel().tolist(), shrink=0.6, label="fraction of the row cluster")
    return save(fig, folder, "integration_contingency")


def plot_markers(
    clusters: pd.Series,
    rna: pd.DataFrame | None,
    protein: pd.DataFrame | None,
    n_genes: int,
    folder: Path,
    cluster_name: str = "joint cluster",
) -> Path:
    """Mean scaled RNA and protein values per cluster.

    Parameters
    ----------
    clusters
        Cluster per cell (the main clustering of the run).
    rna
        Scaled RNA (cells by genes, same cells as ``clusters``), or None without RNA.
    protein
        Normalized protein (cells by channels, same cells), or None without protein.
    n_genes
        Top genes per cluster (by mean scaled value) shown.
    folder
        Figure folder.
    cluster_name
        Label of the cluster axis.

    Returns
    -------
    Path
        The PNG file.
    """
    apply_style()
    labels = clusters.astype(str).to_numpy()
    order = sorted(pd.unique(labels), key=cluster_sort_key)
    blocks = []  # (mean values, title), one heatmap per modality
    if rna is not None:
        rna_means = rna.groupby(labels).mean().reindex(order)
        genes = list(dict.fromkeys(g for c in order
                                   for g in rna_means.loc[c].nlargest(n_genes).index))  # fmt: skip
        blocks.append((rna_means[genes], "RNA (top genes per cluster)"))
    if protein is not None:
        blocks.append((protein.groupby(labels).mean().reindex(order), "protein"))
    widths = [table.shape[1] for table, _ in blocks]
    fig, axes = plt.subplots(1, len(blocks), figsize=(0.22 * sum(widths) + 3,
                                                      0.28 * len(order) + 2),
                             gridspec_kw={"width_ratios": widths}, squeeze=False,
                             layout="constrained")  # fmt: skip
    axes = axes.ravel()
    image = None
    for ax, (table, title) in zip(axes, blocks, strict=True):
        image = ax.imshow(table.to_numpy(), cmap=DIVERGING, vmin=-2, vmax=2, aspect="auto")
        ax.set_xticks(range(table.shape[1]), table.columns, rotation=90, fontsize=6)
        ax.set_yticks(range(len(order)), order, fontsize=7)
        ax.set_title(title)
        ax.grid(False)
    axes[0].set_ylabel(cluster_name)
    fig.colorbar(image, ax=axes, shrink=0.6, label="mean scaled value")
    return save(fig, folder, "integration_markers")


def plot_weights(clusters: pd.Series, rna_weight: np.ndarray, folder: Path,
                 labels: pd.Series | None = None) -> Path:  # fmt: skip
    """WNN RNA modality weight per joint cluster (and per external label).

    Parameters
    ----------
    clusters
        Joint cluster per cell.
    rna_weight
        RNA weight per cell (the protein weight is one minus it).
    folder
        Figure folder.
    labels
        External labels per cell, or None.

    Returns
    -------
    Path
        The PNG file.
    """
    apply_style()
    groups = [("joint cluster", clusters.astype(str))]
    if labels is not None and labels.notna().any():
        groups.append(("label", labels))
    fig, axes = plt.subplots(len(groups), 1, figsize=(10, 3.2 * len(groups)), squeeze=False,
                             layout="constrained")  # fmt: skip
    for ax, (name, values) in zip(axes.ravel(), groups, strict=True):
        values = values.astype(str).to_numpy()
        ok = values != "nan"
        cats = pd.unique(values[ok])
        cats = sorted(cats, key=cluster_sort_key) if name == "joint cluster" else sorted(cats)
        data = [rna_weight[(values == c)] for c in cats]
        ax.boxplot(data, widths=0.6, showfliers=False, patch_artist=True,
                   boxprops={"facecolor": CATEGORICAL[0], "edgecolor": CATEGORICAL[0]},
                   medianprops={"color": "white"}, whiskerprops={"color": CATEGORICAL[0]},
                   capprops={"color": CATEGORICAL[0]})  # fmt: skip
        ax.axhline(0.5, color=TEXT_SECONDARY, linewidth=1, linestyle="--")
        ax.set_xticks(range(1, len(cats) + 1), cats, rotation=90 if name == "label" else 0,
                      fontsize=7)  # fmt: skip
        ax.set_ylim(0, 1)
        ax.set_ylabel("RNA weight")
        ax.set_xlabel(name)
        ax.grid(axis="x", visible=False)
    return save(fig, folder, "integration_weights")


def plot_spatial(
    clusters: pd.Series,
    xy: np.ndarray,
    samples: pd.Series,
    folder: Path,
    scale_bar: bool = True,
    file_name: str = "integration_spatial",
) -> Path:
    """Clusters at the cells' positions, one panel per sample.

    Parameters
    ----------
    clusters
        Cluster per cell (the run's main clustering, joint when there is one).
    xy
        Centroids in µm (n, 2).
    samples
        Sample ID per cell.
    folder
        Figure folder.
    scale_bar
        Draw a scale bar on each map (``figures.scale_bar``).

    file_name
        File name of the figure (without extension).

    Returns
    -------
    Path
        The PNG file.
    """
    apply_style()
    names = list(dict.fromkeys(samples.astype(str)))
    fig, axes = plt.subplots(1, len(names), figsize=(4.6 * len(names), 5), squeeze=False,
                             layout="constrained")  # fmt: skip
    values = samples.astype(str).to_numpy()
    # Colors from all samples together, so each cluster has the same color in every panel.
    colors = cluster_colors(clusters)
    for ax, name in zip(axes.ravel(), names, strict=True):
        rows = values == name
        _scatter_clusters(ax, xy[rows], clusters[rows], 0.4, colors, label=False)
        ax.set_aspect("equal")
        ax.invert_yaxis()
        ax.grid(False)
        ax.set_title(name)
        ax.set_xlabel("x (µm)")
        ax.set_ylabel("y (µm)")
        if scale_bar:
            add_scale_bar(ax)
    # One legend for all panels, in label order, to the right of the maps.
    handles = [plt.Line2D([], [], color=color, marker="o", linestyle="", label=c)
               for c, color in colors.items()]  # fmt: skip
    fig.legend(handles=handles, loc="outside right center", ncols=1 + len(handles) // 26,
               title="cluster", markerscale=1.2, handletextpad=0.2)  # fmt: skip
    return save(fig, folder, file_name)


def spread_positions(values: np.ndarray, gap: float) -> np.ndarray:
    """Move label positions apart so neighbors are at least ``gap`` apart, keeping order.

    Positions are sorted, pushed up where they are too close to the one below, and the
    whole set is then shifted so its mean stays where it was.

    Parameters
    ----------
    values
        Wanted positions (one axis, in the units used for ``gap``).
    gap
        Smallest distance between neighboring positions.

    Returns
    -------
    numpy.ndarray
        New positions, in the input order.
    """
    order = np.argsort(values, kind="stable")
    placed = values[order].astype(float)
    for i in range(1, len(placed)):
        placed[i] = max(placed[i], placed[i - 1] + gap)
    placed += values.mean() - placed.mean()
    out = np.empty_like(placed)
    out[order] = placed
    return out


def plot_counts_vs_area(clusters: pd.Series, counts: np.ndarray, area: np.ndarray,
                        folder: Path) -> Path:  # fmt: skip
    """Gene counts against cell area per RNA cluster (medians), to judge area normalization.

    When clusters differ in counts per µm², library-size normalization removes that
    difference while area normalization keeps it.

    Parameters
    ----------
    clusters
        RNA cluster per cell.
    counts
        Gene counts per cell.
    area
        Cell area in µm².
    folder
        Figure folder.

    Returns
    -------
    Path
        The PNG file.
    """
    apply_style()
    labels = clusters.astype(str).to_numpy()
    fig, ax = plt.subplots(figsize=(6, 4.6), layout="constrained")
    pick = _subset(len(labels), seed=2)
    ax.scatter(area[pick], counts[pick], s=0.3, color=MUTED, linewidths=0, rasterized=True)
    names = sorted(pd.unique(labels), key=cluster_sort_key)
    med_x = np.array([np.median(area[labels == c]) for c in names])
    med_y = np.array([np.median(counts[labels == c]) for c in names])
    ax.scatter(med_x, med_y, s=30, color=CATEGORICAL[0], edgecolors="white", linewidths=1,
               zorder=3)  # fmt: skip
    # Cluster medians often sit close together, so the labels go in a column to the right of
    # the rightmost median, spread apart vertically (on the log scale), with a thin line to
    # their point.
    label_x = med_x.max() * 1.6
    label_y = 10 ** spread_positions(np.log10(np.maximum(med_y, 1e-3)), 0.06)
    for c, x, y, ly in zip(names, med_x, med_y, label_y, strict=True):
        ax.annotate(c, (x, y), xytext=(label_x, ly), textcoords="data", fontsize=7,
                    color=TEXT_SECONDARY, va="center",
                    arrowprops={"arrowstyle": "-", "color": MUTED, "linewidth": 0.6,
                                "shrinkA": 1, "shrinkB": 3})  # fmt: skip
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("cell area (µm²)")
    ax.set_ylabel("gene counts per cell")
    ax.set_title("RNA clusters: median counts and area (gray: cells)")
    return save(fig, folder, "integration_counts_area")


#: Panel background of the subcluster maps. Dark, so that colored cells stand out against
#: the gray ones more than on a light background.
MAP_BACKGROUND = "#0b0b0b"

#: Cells outside the cluster in the subcluster maps: just visible, to show the tissue.
OTHER_CELLS = "#3d3c39"

#: The rest of the subcluster's own cluster: lighter than the other cells, duller than color.
PARENT_GRAY = "#9a9994"

#: Most subclusters drawn in the subcluster maps (one row each), to keep the figure readable.
MAX_SUBCLUSTER_ROWS = 24


def plot_subclusters(refined: pd.Series, xy: np.ndarray, samples: pd.Series,
                     subclusters: pd.DataFrame, folder: Path,
                     scale_bar: bool = True) -> Path:  # fmt: skip
    """Where each subcluster of a split cluster lies, next to the rest of its cluster.

    One row per subcluster (at most ``MAX_SUBCLUSTER_ROWS``), one column per sample. The
    subcluster is in color, the other cells of its anchor cluster in light gray and all
    other cells in dark gray on a black background, so a subcluster that sits in its own
    blocks of tissue (a tile artifact, or a regional state) stands out against its cluster.

    Parameters
    ----------
    refined
        Refined cluster per cell ("3", "3.0", "3.CD68+").
    xy
        Centroids in µm (n, 2).
    samples
        Sample ID per cell.
    subclusters
        Subcluster table (``subcluster``, ``anchor_cluster``, ``drivers``, ``concentration``,
        ``suspected_tiling_artifact``).
    folder
        Figure folder.
    scale_bar
        Draw a scale bar on each map (``figures.scale_bar``).

    Returns
    -------
    Path
        The PNG file.
    """
    apply_style()
    labels = refined.astype(str).to_numpy()
    anchors = np.array([lab.split(".", 1)[0] for lab in labels], dtype=object)
    values = samples.astype(str).to_numpy()
    names = list(dict.fromkeys(values))
    rows = subclusters.head(MAX_SUBCLUSTER_ROWS)
    fig, axes = plt.subplots(len(rows), len(names), figsize=(2.8 * len(names), 2.9 * len(rows)),
                             squeeze=False, layout="constrained")  # fmt: skip
    pick = _subset(len(labels), seed=3)
    for i, (_, sub) in enumerate(rows.iterrows()):
        # Subclusters of the same anchor cluster take the categorical hues in order.
        siblings = list(rows.loc[rows["anchor_cluster"] == sub["anchor_cluster"], "subcluster"])
        color = CATEGORICAL[siblings.index(sub["subcluster"]) % len(CATEGORICAL)]
        for j, name in enumerate(names):
            ax = axes[i, j]
            here = pick[values[pick] == name]
            parent = here[anchors[here] == sub["anchor_cluster"]]
            inside = parent[labels[parent] == sub["subcluster"]]
            # Three layers, back to front: all cells (the tissue), the rest of the cluster,
            # the subcluster. Marker sizes grow in the same order, so the subcluster's cells
            # stay visible where the cluster is dense.
            ax.set_facecolor(MAP_BACKGROUND)
            ax.scatter(xy[here, 0], xy[here, 1], s=0.1, color=OTHER_CELLS, linewidths=0,
                       rasterized=True)  # fmt: skip
            ax.scatter(xy[parent, 0], xy[parent, 1], s=0.6, color=PARENT_GRAY, linewidths=0,
                       rasterized=True)  # fmt: skip
            ax.scatter(xy[inside, 0], xy[inside, 1], s=2.5, color=color, linewidths=0,
                       rasterized=True)  # fmt: skip
            ax.set_aspect("equal")
            ax.invert_yaxis()
            ax.grid(False)
            ax.set_xticks([])
            ax.set_yticks([])
            if i == 0:
                ax.set_title(name, fontsize=9)
            if scale_bar:
                add_scale_bar(ax, color=ON_DARK, fontsize=7)
        score = sub["concentration"]
        flag = ", suspected tiling artifact" if sub["suspected_tiling_artifact"] else ""
        text = "" if pd.isna(score) else f"\nconcentration {score:.2f}{flag}"
        axes[i, 0].set_ylabel(f"{sub['subcluster']}: {sub['drivers']}{text}", fontsize=7,
                              color=TEXT_PRIMARY)  # fmt: skip
    return save(fig, folder, "integration_subclusters")
