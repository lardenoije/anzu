"""Figures for the channel checks and the cell filters."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, NullFormatter

from anzu.plots.scalebar import ON_DARK, add_scale_bar
from anzu.plots.style import (
    CATEGORICAL,
    MUTED,
    STATUS,
    TEXT_PRIMARY,
    TEXT_SECONDARY,
    apply_style,
    plt,
    save,
    signed_log10,
)
from anzu.qc.channels import ChannelQcResult
from anzu.qc.filters import FilterResult


def plot_channel_maps(result: ChannelQcResult, folder: Path, scale_bar: bool = True) -> Path:
    """Low-resolution view of every channel of one sample, contrast stretched.

    Each channel is scaled from its background to the 99.5th percentile of its tissue
    pixels, so that dim channels show their structure, including any tile pattern, as in a
    manual inspection with raised brightness. The flags are written under each title. The
    edge of the tissue mask is drawn on the first channel (usually the nuclear stain), to
    judge whether the tissue was found.

    Parameters
    ----------
    result
        Channel check result of one sample.
    folder
        Figure folder.
    scale_bar
        Draw a scale bar on each channel (``figures.scale_bar``).

    Returns
    -------
    Path
        The PNG file.
    """
    apply_style()
    names = list(result.maps)
    n_cols = min(4, len(names))
    n_rows = int(np.ceil(len(names) / n_cols))
    first = result.maps[names[0]]
    aspect = first.shape[0] / first.shape[1]
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(3.3 * n_cols, 3.3 * aspect * n_rows + 0.6),
                             squeeze=False, layout="constrained")  # fmt: skip
    table = result.table.set_index("channel")
    for ax in axes.ravel()[len(names) :]:
        ax.axis("off")
    for ax, name in zip(axes.ravel(), names, strict=False):
        image = result.maps[name]
        tissue_values = image[result.tissue] if result.tissue.any() else image.ravel()
        low = table.loc[name, "background"]
        low = float(low) if np.isfinite(low) else float(np.percentile(tissue_values, 1))
        high = float(np.percentile(tissue_values, 99.5))
        high = high if high > low else low + 1
        ax.imshow(np.clip((image - low) / (high - low), 0, 1), cmap="gray",
                  interpolation="antialiased")  # fmt: skip
        if name == names[0] and result.tissue.any() and not result.tissue.all():
            ax.contour(result.tissue.astype(float), levels=[0.5], colors=[CATEGORICAL[1]],
                       linewidths=0.8)  # fmt: skip
        flags = table.loc[name, "flags"]
        ax.set_title(name, fontsize=10, color=TEXT_PRIMARY)
        ax.text(0.5, -0.02, flags, transform=ax.transAxes, ha="center", va="top", fontsize=8,
                color=TEXT_SECONDARY if flags == "fine" else STATUS["critical"])  # fmt: skip
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        if scale_bar:
            # The maps are drawn in map pixels, so the bar converts with their pixel size.
            add_scale_bar(ax, um_per_unit=result.map_um, color=ON_DARK, fontsize=7)
    fig.suptitle(f"{result.sample_id}: channels scaled from background to 99.5th percentile",
                 fontsize=10, color=TEXT_SECONDARY)  # fmt: skip
    return save(fig, folder, f"qc_channel_maps_{result.sample_id}")


def plot_channel_scores(results: list[ChannelQcResult], tiling_ratio: float, folder: Path) -> Path:
    """Cell signal against seam ratio for every channel, one panel per sample.

    Channels in the upper part have seams that are large compared with their signal
    (suspected tiling); channels on the left have little signal for the data type (low-signal). The
    low-signal line is each sample's own threshold, which depends on the image's bit depth
    (``summary["low_signal_fraction"]``).

    Parameters
    ----------
    results
        Channel check results.
    tiling_ratio
        Tiling threshold (seam size over cell signal).
    folder
        Figure folder.

    Returns
    -------
    Path
        The PNG file.
    """
    apply_style()
    n = len(results)
    fig, axes = plt.subplots(1, n, figsize=(4.6 * n, 4.2), squeeze=False, layout="constrained")
    for ax, r in zip(axes.ravel(), results, strict=True):
        t = r.table.dropna(subset=["signal_fraction_of_range", "seam_ratio"])
        x = t["signal_fraction_of_range"].clip(lower=1e-5).to_numpy(float)
        y = t["seam_ratio"].clip(lower=1e-3, upper=1e3).to_numpy(float)
        # Only the two flags this plot shows; saturation is reported in the table.
        fine = ~t["flags"].str.contains("low-signal|suspected tiling").to_numpy()
        ax.scatter(x[fine], y[fine], s=36, color=STATUS["good"], edgecolors="white",
                   linewidths=1.5, zorder=3)  # fmt: skip
        ax.scatter(x[~fine], y[~fine], s=36, color=STATUS["critical"], marker="^",
                   edgecolors="white", linewidths=1.5, zorder=3)  # fmt: skip
        for xi, yi, name in zip(x, y, t["channel"], strict=True):
            ax.annotate(name, (xi, yi), xytext=(4, 3), textcoords="offset points", fontsize=7,
                        color=TEXT_SECONDARY)  # fmt: skip
        ax.axvline(r.summary["low_signal_fraction"], color=TEXT_SECONDARY, linewidth=1,
                   linestyle="--")  # fmt: skip
        ax.axhline(tiling_ratio, color=TEXT_SECONDARY, linewidth=1, linestyle="--")
        ax.set_xscale("log")
        ax.set_yscale("log")
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
            axis.set_minor_formatter(NullFormatter())
        ax.set_title(r.sample_id)
        ax.set_xlabel("cell signal (fraction of the data range)")
        ax.set_ylabel("seam size / cell signal")
    handles = [
        Line2D([], [], color=STATUS["good"], marker="o", linestyle="",
               label="neither low-signal nor suspected tiling"),
        Line2D([], [], color=STATUS["critical"], marker="^", linestyle="",
               label="low-signal or suspected tiling"),
        Line2D([], [], color=TEXT_SECONDARY, linestyle="--", label="thresholds"),
    ]  # fmt: skip
    fig.legend(handles=handles, loc="outside lower center", ncols=3)
    return save(fig, folder, "qc_channel_scores")


def _removed_map(ax: plt.Axes, cells: pd.DataFrame, position: pd.DataFrame,
                 removed: np.ndarray, scale_bar: bool = True) -> None:  # fmt: skip
    """Draw every cell in gray and the removed cells on top in orange, at their centroids.

    Parameters
    ----------
    ax
        Axes.
    cells
        Filter table of one sample (``cell_key`` column).
    position
        Centroids in µm (``centroid_x_um``, ``centroid_y_um``), indexed by cell key.
    removed
        True for each cell (row of ``cells``) that a filter removed.
    scale_bar
        Draw a scale bar.
    """
    xy = position.reindex(cells["cell_key"]).to_numpy(float)
    ax.scatter(xy[:, 0], xy[:, 1], s=0.3, color=MUTED, linewidths=0, rasterized=True)
    # Removed cells are drawn larger, so that a few scattered cells and a dense region of
    # removed cells look different.
    ax.scatter(xy[removed, 0], xy[removed, 1], s=2, color=CATEGORICAL[1], linewidths=0,
               rasterized=True)  # fmt: skip
    ax.set_aspect("equal")
    ax.invert_yaxis()  # y points down in the reference frame
    ax.grid(False)
    ax.set_xlabel("x (µm)")
    ax.set_ylabel("y (µm)")
    if scale_bar:
        add_scale_bar(ax)


def _kept_removed_legend(fig: plt.Figure, what: str) -> None:
    """Add the legend shared by the filter figures: kept cells and removed cells.

    Parameters
    ----------
    fig
        The figure.
    what
        Which filters removed the cells, for the label ("an RNA filter").
    """
    handles = [
        Line2D([], [], color=CATEGORICAL[0], marker="s", linestyle="", label="kept"),
        Line2D([], [], color=CATEGORICAL[1], marker="s", linestyle="", label=f"removed by {what}"),
    ]
    fig.legend(handles=handles, loc="outside lower center", ncols=2)


def plot_rna_qc(results: list[FilterResult], min_counts: int, min_genes: int, folder: Path,
                centroids: pd.DataFrame | None = None, scale_bar: bool = True) -> Path:  # fmt: skip
    """Show what the RNA filters remove: histograms with thresholds and a map per sample.

    The histograms of gene counts and genes per cell stack the cells removed by any RNA
    filter (counts, genes or control probes) in orange on top of the kept cells. The map
    shows where the removed cells are: removed cells gathered in one region point to a
    problem there (damaged or detached tissue, a fold, an edge) rather than to single
    small cells.

    Parameters
    ----------
    results
        Filter results of the samples.
    min_counts, min_genes
        Filter thresholds (drawn as dashed lines).
    folder
        Figure folder.
    centroids
        Cell table with ``cell_key``, ``centroid_x_um`` and ``centroid_y_um``. Without it,
        the map row is left out.
    scale_bar
        Draw a scale bar on each map (``figures.scale_bar``).

    Returns
    -------
    Path
        The PNG file.
    """
    apply_style()
    n = len(results)
    n_rows = 2 if centroids is None else 3
    fig, axes = plt.subplots(n_rows, n, figsize=(3.8 * n, 2.7 * 2 + 3.7 * (n_rows - 2) + 0.3),
                             squeeze=False, layout="constrained",
                             height_ratios=[1, 1, 1.6][:n_rows])  # fmt: skip
    position = (
        None if centroids is None
        else centroids.set_index("cell_key")[["centroid_x_um", "centroid_y_um"]]
    )  # fmt: skip
    for col, r in enumerate(results):
        cells = r.cells
        # A cell is removed by the RNA filters if it fails any of them.
        passed = np.ones(len(cells), dtype=bool)
        for column in ("pass_rna_counts", "pass_rna_genes", "pass_rna_controls"):
            if column in cells:
                passed &= cells[column].to_numpy(bool)
        removed = ~passed
        for row, (column, threshold, label) in enumerate(
            (
                ("rna_counts", min_counts, "gene counts per cell"),
                ("rna_genes", min_genes, "genes per cell"),
            )
        ):
            ax = axes[row, col]
            values = np.log10(cells[column].to_numpy(float) + 1)
            low, high = np.nanmin(values), np.nanmax(values)
            bins = np.linspace(low, high if high > low else low + 1, 60)
            ax.hist([values[passed], values[removed]], bins=bins, stacked=True,
                    color=[CATEGORICAL[0], CATEGORICAL[1]], rwidth=0.9)  # fmt: skip
            ax.axvline(np.log10(threshold + 1), color=TEXT_SECONDARY, linewidth=1, linestyle="--")
            ax.set_xlabel(f"log10({label} + 1)")
            ax.set_ylabel("cells")
            if row == 0:
                ax.set_title(r.sample_id)
        if position is not None:
            _removed_map(axes[2, col], cells, position, removed, scale_bar)
    _kept_removed_legend(fig, "an RNA filter")
    return save(fig, folder, "qc_rna")


def plot_protein_filters(
    results: list[FilterResult], centroids: pd.DataFrame, folder: Path, scale_bar: bool = True
) -> Path:
    """Show what the protein filters remove: an intensity histogram and a map per sample.

    Parameters
    ----------
    results
        Filter results of the samples.
    centroids
        Cell table with ``cell_key``, ``centroid_x_um`` and ``centroid_y_um``.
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
    n = len(results)
    fig, axes = plt.subplots(2, n, figsize=(3.8 * n, 7.4), squeeze=False, layout="constrained")
    position = centroids.set_index("cell_key")[["centroid_x_um", "centroid_y_um"]]
    for col, r in enumerate(results):
        cells = r.cells
        if "pass_protein_intensity" not in cells:
            axes[0, col].axis("off")
            axes[1, col].axis("off")
            continue
        measured = cells["pass_protein_measured"]
        removed = measured & ~(cells["pass_protein_intensity"] & cells["pass_protein_zscore"])
        # Signed: background-subtracted channels (Xenium Protein) can sum to below zero.
        values = signed_log10(cells["protein_total_intensity"].to_numpy(float))
        ax = axes[0, col]
        bins = np.linspace(np.nanmin(values[measured]), np.nanmax(values[measured]), 60)
        ax.hist([values[measured & ~removed], values[removed]], bins=bins, stacked=True,
                color=[CATEGORICAL[0], CATEGORICAL[1]], rwidth=0.9)  # fmt: skip
        ax.set_yscale("log")
        ax.set_title(r.sample_id)
        ax.set_xlabel("log10(total intensity + 1)" if np.nanmin(values) >= 0
                      else "sign × log10(|total intensity| + 1)")  # fmt: skip
        ax.set_ylabel("cells")
        _removed_map(axes[1, col], cells, position, removed.to_numpy(bool), scale_bar)
    _kept_removed_legend(fig, "a protein filter")
    return save(fig, folder, "qc_protein_filters")
