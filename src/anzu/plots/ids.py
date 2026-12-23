"""Figures for the cell identity and coordinate checks.

One panel per sample (small multiples), so samples can be compared side by side.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

from anzu.geometry import image_footprint
from anzu.plots.scalebar import add_scale_bar
from anzu.plots.style import CATEGORICAL, MUTED, STATUS, TEXT_SECONDARY, apply_style, plt, save
from anzu.qc.ids import NO_PROTEIN

#: Coverage classes and their colors: problems in status colors, the normal case muted.
COVERAGE_COLORS: dict[str, str] = {
    "inside": MUTED,
    "partial": STATUS["warning"],
    "outside": STATUS["critical"],
}


def _panels(n: int, width: float = 3.6, height: float = 3.0) -> tuple[plt.Figure, np.ndarray]:
    """Create one row of panels.

    Parameters
    ----------
    n
        Number of panels.
    width, height
        Size of one panel in inches.

    Returns
    -------
    tuple
        The figure and a flat array of axes.
    """
    fig, axes = plt.subplots(1, n, figsize=(width * n, height), squeeze=False, layout="constrained")
    return fig, axes.ravel()


def plot_centroid_offsets(cells: pd.DataFrame, warn_um: float, folder: Path) -> Path:
    """Histogram of the distance between platform and polygon centroids, per sample.

    Parameters
    ----------
    cells
        Cell table of all samples.
    warn_um
        Warning threshold for the median distance (drawn as a reference line).
    folder
        Figure folder.

    Returns
    -------
    Path
        The PNG file.
    """
    apply_style()
    samples = list(dict.fromkeys(cells["sample_id"]))
    fig, axes = _panels(len(samples))
    for ax, sample in zip(axes, samples, strict=True):
        offset = cells.loc[
            (cells["sample_id"] == sample) & cells["has_outline"], "centroid_offset_um"
        ]
        upper = max(float(np.percentile(offset, 99.5)) if len(offset) else 0, warn_um) * 1.1
        ax.hist(
            offset.clip(upper=upper), bins=60, range=(0, upper), color=CATEGORICAL[0], rwidth=0.9
        )
        ax.axvline(warn_um, color=TEXT_SECONDARY, linewidth=1, linestyle="--")
        ax.text(
            warn_um, ax.get_ylim()[1] * 0.95, " warn", color=TEXT_SECONDARY, va="top", fontsize=8
        )
        ax.set_title(sample)
        ax.set_xlabel("platform centroid to polygon centroid (µm)")
        ax.set_ylabel("cells")
    return save(fig, folder, "ids_centroid_offsets")


def plot_offset_vectors(cells: pd.DataFrame, folder: Path, max_points: int = 20_000) -> Path:
    """Scatter of the centroid offsets (dx, dy), per sample, to show systematic shifts.

    A cloud centered on (0, 0) means no systematic offset; a cloud shifted away from it
    means one coordinate system is displaced against the other.

    Parameters
    ----------
    cells
        Cell table of all samples.
    folder
        Figure folder.
    max_points
        Cells drawn per sample (a random subset, for speed).

    Returns
    -------
    Path
        The PNG file.
    """
    apply_style()
    rng = np.random.default_rng(0)
    samples = list(dict.fromkeys(cells["sample_id"]))
    fig, axes = _panels(len(samples), width=3.2, height=3.2)
    for ax, sample in zip(axes, samples, strict=True):
        sub = cells[(cells["sample_id"] == sample) & cells["has_outline"]]
        if len(sub) > max_points:
            sub = sub.iloc[rng.choice(len(sub), max_points, replace=False)]
        dx = sub["platform_centroid_x_um"] - sub["centroid_x_um"]
        dy = sub["platform_centroid_y_um"] - sub["centroid_y_um"]
        ax.scatter(dx, dy, s=2, color=CATEGORICAL[0], alpha=0.4, linewidths=0, rasterized=True)
        ax.axhline(0, color=TEXT_SECONDARY, linewidth=0.8)
        ax.axvline(0, color=TEXT_SECONDARY, linewidth=0.8)
        ax.scatter(
            [dx.mean()],
            [dy.mean()],
            s=60,
            color=CATEGORICAL[1],
            edgecolors="white",
            linewidths=1.5,
            zorder=3,
        )
        limit = max(float(np.nanpercentile(np.abs(np.r_[dx, dy]), 99)), 0.05) * 1.2
        ax.set_xlim(-limit, limit)
        ax.set_ylim(limit, -limit)  # y down, as in the image
        ax.set_aspect("equal")
        ax.set_title(sample)
        ax.set_xlabel("dx (µm)")
        ax.set_ylabel("dy (µm, down)")
    handles = [
        Line2D([], [], marker="o", linestyle="", color=CATEGORICAL[0], label="cell"),
        Line2D(
            [],
            [],
            marker="o",
            linestyle="",
            color=CATEGORICAL[1],
            markeredgecolor="white",
            label="mean",
        ),
    ]
    fig.legend(handles=handles, loc="outside lower center", ncols=2)
    return save(fig, folder, "ids_offset_vectors")


def plot_coverage_map(
    cells: pd.DataFrame,
    extents_um: dict[str, tuple[float, float]],
    placements: dict[str, tuple[np.ndarray, tuple[int, int]]],
    folder: Path,
    max_points: int = 100_000,
    scale_bar: bool = True,
) -> Path:
    """Map of the cells per sample, marking cells partly or fully outside the protein image.

    Samples without a protein image (no entry in ``placements``) show their cells in the
    neutral color, without a protein image outline.

    Parameters
    ----------
    cells
        Cell table of all samples.
    extents_um
        (width, height) of each sample's Xenium image in µm.
    placements
        Per sample with a protein image: (protein pixel-to-µm matrix, protein image
        (height, width)).
    folder
        Figure folder.
    max_points
        Cells inside the image drawn per sample (a random subset); problem cells are
        always all drawn.
    scale_bar
        Draw a scale bar on each map (``figures.scale_bar``).

    Returns
    -------
    Path
        The PNG file.
    """
    apply_style()
    rng = np.random.default_rng(0)
    samples = list(dict.fromkeys(cells["sample_id"]))
    fig, axes = _panels(len(samples), width=4.2, height=4.2)
    for ax, sample in zip(axes, samples, strict=True):
        sub = cells[(cells["sample_id"] == sample) & cells["has_outline"]]
        # Cells of a sample without a protein image are drawn like cells inside one: the
        # neutral color, subsampled.
        coverage = sub["protein_coverage"].replace({NO_PROTEIN: "inside"})
        for cls, color in COVERAGE_COLORS.items():
            part = sub[coverage == cls]
            if cls == "inside" and len(part) > max_points:
                part = part.iloc[rng.choice(len(part), max_points, replace=False)]
            size = 1.5 if cls == "inside" else 6
            ax.scatter(
                part["centroid_x_um"], part["centroid_y_um"], s=size, color=color,
                linewidths=0, rasterized=True,
            )  # fmt: skip
        width, height = extents_um[sample]
        ax.add_patch(
            Rectangle((0, 0), width, height, fill=False, edgecolor=TEXT_SECONDARY, linewidth=1)
        )
        if sample in placements:
            matrix, shape = placements[sample]
            footprint = np.asarray(image_footprint(shape, matrix).exterior.coords)
            ax.plot(footprint[:, 0], footprint[:, 1], color=CATEGORICAL[0], linewidth=1.5)
        else:
            ax.set_title(f"{sample} (no protein image)")
        ax.set_xlim(-0.03 * width, 1.03 * width)
        ax.set_ylim(1.03 * height, -0.03 * height)  # y down
        ax.set_aspect("equal")
        ax.grid(False)
        if sample in placements:
            ax.set_title(sample)
        ax.set_xlabel("x (µm)")
        ax.set_ylabel("y (µm)")
        if scale_bar:
            add_scale_bar(ax)
    handles = [
        Patch(color=COVERAGE_COLORS["inside"], label="inside protein image"),
        Patch(color=COVERAGE_COLORS["partial"], label="partly outside"),
        Patch(color=COVERAGE_COLORS["outside"], label="outside"),
        Line2D([], [], color=TEXT_SECONDARY, linewidth=1, label="Xenium image"),
        Line2D([], [], color=CATEGORICAL[0], linewidth=1.5, label="protein image"),
    ]
    fig.legend(handles=handles, loc="outside lower center", ncols=5)
    return save(fig, folder, "ids_coverage_map")
