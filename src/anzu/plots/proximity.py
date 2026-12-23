"""Figures of the proximity step: clusters and transcripts by distance to structures.

All curves are on a log2 scale, labeled as ratios (0.5, 1, 2), so a rise and a fall of the
same size look the same size. Each donor is a thin line in its own color (in the fixed
order of the palette), all donors together a thick dark line, so the spread between donors
is visible next to the average. A value inside the structures is a diamond left of 0.
"""

from __future__ import annotations

import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from anzu.plots.integrate import DIVERGING
from anzu.plots.style import CATEGORICAL, MUTED, TEXT_PRIMARY, TEXT_SECONDARY, apply_style, save
from anzu.proximity import Combined, align_features, log2_ratio, mean_curves

#: Panels per row in the small-multiple figures.
COLUMNS: int = 6

#: The y axis of the curves runs from 1/8 to 8 (log2 -3 to 3); values beyond are clipped
#: to the edge, so one extreme cluster does not flatten all others.
LOG2_LIMIT: float = 3.0

#: Where the value inside the structures is drawn, µm left of 0.
INSIDE_X_UM: float = -6.0


def figure_name(name: str, kind: str) -> str:
    """File name (without extension) of a proximity figure.

    Parameters
    ----------
    name
        Structure name.
    kind
        Figure kind, for example ``clusters_rna_leiden`` or ``genes``.

    Returns
    -------
    str
        For example ``proximity_plaques_genes``.
    """
    return f"proximity_{name}_{re.sub(r'[^A-Za-z0-9_]+', '_', kind)}"


def _donor_color(k: int, n_donors: int) -> str:
    """Give the k-th donor its color: the palette in order, or gray beyond eight donors."""
    return CATEGORICAL[k] if n_donors <= len(CATEGORICAL) else MUTED


def _ratio_axis(ax: plt.Axes) -> None:
    """Label a log2 axis with ratios and draw the line at 1 (as over the whole region)."""
    ticks = np.arange(-LOG2_LIMIT, LOG2_LIMIT + 1)
    ax.set_yticks(ticks, [f"{2.0**t:g}" for t in ticks])
    ax.set_ylim(-LOG2_LIMIT - 0.2, LOG2_LIMIT + 0.2)
    ax.axhline(0, color=TEXT_SECONDARY, linewidth=0.8)


def _clip(values: np.ndarray) -> np.ndarray:
    return np.clip(values, -LOG2_LIMIT, LOG2_LIMIT)


def _small_multiples(
    combined: Combined,
    features: list[str],
    measure: str,
    max_um: float,
    titles: dict[str, str],
    reference: bool,
    xlabel: str,
) -> plt.Figure:
    """One panel per feature: donors (thin) and all donors together (thick).

    Parameters
    ----------
    combined
        The combined curves.
    features
        Features to draw, in panel order.
    measure
        ``"density"`` or ``"share"``.
    max_um
        Largest distance shown.
    titles
        Panel title per feature.
    reference
        Draw all features together (all cells or all transcripts) as a dashed gray line.
    xlabel
        Label of the distance axis, under the lowest panel of each column.

    Returns
    -------
    matplotlib.figure.Figure
        The figure.
    """
    n = len(features)
    ncols = min(COLUMNS, n)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(2.3 * ncols, 1.9 * nrows + 0.6),
                             sharex=True, sharey=True, layout="constrained",
                             squeeze=False)  # fmt: skip
    x = combined.distance_um
    shown = x <= max_um
    n_donors = len(combined.donors)
    index = {f: k for k, f in enumerate(combined.features)}
    all_ref = None
    if reference:
        stack = np.stack([c.density_all[None, :] for c in combined.donors])
        all_ref = mean_curves(stack, stack)[0][0]
    for ax, feature in zip(axes.flat, features, strict=False):
        n_curves = 0
        for k, c in enumerate(combined.donors):
            values = c.density if measure == "density" else c.share
            row = align_features(values, c.profiles.features, [feature])[0]
            n_curves += bool(np.isfinite(row[shown]).any())
            ax.plot(x[shown], _clip(log2_ratio(row[shown])), color=_donor_color(k, n_donors),
                    linewidth=1, alpha=0.85)  # fmt: skip
            inside = c.density_inside if measure == "density" else c.share_inside
            value = align_features(inside[:, None], c.profiles.features, [feature])[0, 0]
            ax.plot([INSIDE_X_UM], _clip(log2_ratio(np.array([value]))), marker="D", markersize=3,
                    color=_donor_color(k, n_donors), linestyle="")  # fmt: skip
        if all_ref is not None:
            ax.plot(x[shown], _clip(all_ref[shown]), color=MUTED, linewidth=1.2,
                    linestyle="--")  # fmt: skip
        mean = combined.log2_density if measure == "density" else combined.log2_share
        ax.plot(x[shown], _clip(mean[index[feature], shown]), color=TEXT_PRIMARY, linewidth=2)
        if not np.isfinite(mean[index[feature], shown]).any():
            why = "too few donors with a value" if n_curves else "too few for a curve"
            ax.text(0.5, 0.85, why, transform=ax.transAxes, ha="center",
                    fontsize=7, color=TEXT_SECONDARY)  # fmt: skip
        ax.set_title(titles.get(feature, feature), fontsize=9, loc="left")
        _ratio_axis(ax)
        ax.set_xlim(INSIDE_X_UM - 4, max_um)
    for ax in list(axes.flat)[n:]:
        ax.set_visible(False)
    # The distance label under the lowest panel of each column.
    for col in range(ncols):
        lowest = max(r for r in range(nrows) if r * ncols + col < n)
        axes[lowest, col].set_xlabel(xlabel)
    handles = [Line2D([], [], color=_donor_color(k, n_donors), linewidth=1,
                      label=c.profiles.unit)
               for k, c in enumerate(combined.donors)][: len(CATEGORICAL)]  # fmt: skip
    handles.append(Line2D([], [], color=TEXT_PRIMARY, linewidth=2, label="all donors"))
    if reference:
        label = "all cells" if combined.group != "transcripts" else "all transcripts"
        handles.append(Line2D([], [], color=MUTED, linewidth=1.2, linestyle="--", label=label))
    handles.append(Line2D([], [], color=TEXT_SECONDARY, marker="D", markersize=3,
                          linestyle="", label="inside structures"))  # fmt: skip
    fig.legend(handles=handles, loc="outside lower center", ncols=min(len(handles), 6))
    return fig


def plot_cluster_profiles(combined: Combined, title: str, max_um: float, folder: Path,
                          counts: dict[str, int]) -> Path:  # fmt: skip
    """Cell density of each cluster by distance, relative to its density over the region.

    Parameters
    ----------
    combined
        The combined curves of one structure name and clustering.
    title
        The clustering's display name.
    max_um
        Largest distance shown.
    folder
        Figure folder.
    counts
        Counted cells per cluster (all donors), shown in the panel titles.

    Returns
    -------
    Path
        The PNG file.
    """
    apply_style()
    # A cluster can lie wholly outside the tissue the curves cover; "0 cells" would read as
    # an empty cluster.
    titles = {f: f"{f} ({counts[f]:,} cells)" if counts.get(f, 0) else f"{f} (no cells counted)"
              for f in combined.features}  # fmt: skip
    fig = _small_multiples(combined, combined.features, "density", max_um, titles, True,
                           "centroid to nearest structure, µm")  # fmt: skip
    fig.supylabel("cells per mm², relative to the region", fontsize=9, color=TEXT_SECONDARY)
    fig.suptitle(f"Clusters by distance to {combined.structure}: {title}", fontsize=11,
                 fontweight="bold")  # fmt: skip
    return save(fig, folder, figure_name(combined.structure, f"clusters_{combined.group}"))


def plot_gene_profiles(combined: Combined, higher: list[str], lower: list[str], max_um: float,
                       folder: Path) -> Path | None:  # fmt: skip
    """Each top gene's share of the transcripts by distance, relative to the region.

    Parameters
    ----------
    combined
        The combined transcript curves of one structure name.
    higher, lower
        Genes most raised and most lowered at the edge.
    max_um
        Largest distance shown.
    folder
        Figure folder.

    Returns
    -------
    Path or None
        The PNG file, or None without genes to show.
    """
    genes = [*higher, *lower]
    if not genes:
        return None
    apply_style()
    titles = {g: f"{g} (higher near)" for g in higher} | {g: f"{g} (lower near)" for g in lower}
    fig = _small_multiples(combined, genes, "share", max_um, titles, False,
                           "distance to nearest structure, µm")  # fmt: skip
    fig.supylabel("share of transcripts, relative to the region", fontsize=9,
                  color=TEXT_SECONDARY)  # fmt: skip
    fig.suptitle(f"Genes by distance to {combined.structure}: share of all transcripts",
                 fontsize=11, fontweight="bold")  # fmt: skip
    return save(fig, folder, figure_name(combined.structure, "genes"))


def plot_gene_heatmap(combined: Combined, higher: list[str], lower: list[str], max_um: float,
                      folder: Path) -> Path | None:  # fmt: skip
    """Heatmap of the top genes' share of transcripts by distance, all donors together.

    Rows are the genes most raised at the edge (top) and most lowered (bottom); columns are
    distances, with the value inside the structures in a separate column on the left. Cells
    without an average are hatched: the middle color of the scale means no difference.

    Parameters
    ----------
    combined
        The combined transcript curves of one structure name.
    higher, lower
        Genes most raised and most lowered at the edge.
    max_um
        Largest distance shown.
    folder
        Figure folder.

    Returns
    -------
    Path or None
        The PNG file, or None without genes to show.
    """
    genes = [*higher, *lower]
    if not genes:
        return None
    apply_style()
    index = {f: k for k, f in enumerate(combined.features)}
    shown = combined.distance_um <= max_um
    values = np.stack([combined.log2_share[index[g], shown] for g in genes])
    inside = np.array([combined.log2_share_inside[index[g]] for g in genes])
    limit = LOG2_LIMIT
    height = 0.22 * len(genes) + 1.4
    fig, (ax_in, ax) = plt.subplots(1, 2, figsize=(8.0, height), layout="constrained",
                                    gridspec_kw={"width_ratios": [1, 18]}, sharey=True)  # fmt: skip
    ax_in.imshow(np.clip(inside[:, None], -limit, limit), cmap=DIVERGING, vmin=-limit,
                 vmax=limit, aspect="auto", interpolation="nearest")  # fmt: skip
    ax_in.set_xticks([0], ["inside"])
    ax_in.set_yticks(range(len(genes)), genes)
    ax_in.grid(False)
    image = ax.imshow(np.clip(values, -limit, limit), cmap=DIVERGING, vmin=-limit, vmax=limit,
                      aspect="auto", interpolation="nearest",
                      extent=(0, float(combined.distance_um[shown][-1]), len(genes) - 0.5,
                              -0.5))  # fmt: skip
    ax.grid(False)
    blank = {"facecolor": "white", "edgecolor": MUTED, "hatch": "/////", "linewidth": 0}
    for a in (ax_in, ax):
        a.patch.set(**blank)  # missing values are transparent, so the background shows there
    if np.isnan(inside).any() or np.isnan(values).any():
        fig.legend(handles=[Patch(**blank, label="no average over donors")],
                   loc="outside lower left")  # fmt: skip
    if higher and lower:
        for a in (ax_in, ax):
            a.axhline(len(higher) - 0.5, color=TEXT_PRIMARY, linewidth=1)
    ax.set_xlabel(f"distance to the nearest structure ({combined.structure}), µm")
    ticks = np.arange(-limit, limit + 1)
    bar = fig.colorbar(image, ax=ax, ticks=ticks, shrink=0.8)
    bar.ax.set_yticklabels([f"{2.0**t:g}" for t in ticks])
    bar.set_label("share of transcripts, relative to the region")
    fig.suptitle(f"Genes most raised and lowered next to {combined.structure} (all donors)",
                 fontsize=11, fontweight="bold")  # fmt: skip
    return save(fig, folder, figure_name(combined.structure, "genes_heatmap"))
