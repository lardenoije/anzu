"""Figures for the registration check."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from matplotlib.lines import Line2D

from anzu.io.images import TiledImage
from anzu.plots.scalebar import ON_DARK, add_scale_bar
from anzu.plots.style import CATEGORICAL, SURFACE, TEXT_SECONDARY, apply_style, plt, save
from anzu.qc.registration import RegistrationResult, protein_tile


def plot_shift_map(results: list[RegistrationResult], folder: Path,
                   scale_bar: bool = True) -> Path:  # fmt: skip
    """Map of the measured offsets over the tissue, one panel per sample.

    Arrows start at the tile centers and point where the protein content sits; they are
    enlarged by a common factor (stated in the title) so that offsets of a micrometer are
    visible on a section of millimeters. Tiles without a reliable measurement have no arrow
    and are marked with a dot.

    Parameters
    ----------
    results
        Registration results of the samples.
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
    fig, axes = plt.subplots(1, n, figsize=(4.4 * n, 4.6), squeeze=False, layout="constrained")
    # One enlargement for all panels, so arrow lengths compare across samples: the median
    # offset becomes about 3% of the median section width.
    widths = [r.overview.shape[1] * r.overview_pixel_um for r in results]
    medians = [r.summary["median_shift_um"] or 0 for r in results]
    typical = max(np.median(medians), 0.05)
    factor = float(10 ** np.round(np.log10(0.03 * np.median(widths) / typical)))
    for ax, r in zip(axes.ravel(), results, strict=True):
        h, w = r.overview.shape
        extent = (0, w * r.overview_pixel_um, h * r.overview_pixel_um, 0)
        image = np.log1p(r.overview.astype(float))
        ax.imshow(image, cmap="gray_r", extent=extent, alpha=0.35, interpolation="antialiased")
        ok = r.tiles[r.tiles["reliable"]]
        bad = r.tiles[~r.tiles["reliable"]]
        ax.quiver(
            ok["center_x_um"], ok["center_y_um"], ok["dx_um"] * factor, ok["dy_um"] * factor,
            angles="xy", scale_units="xy", scale=1, color=CATEGORICAL[0], width=0.004,
            headwidth=3.5, headlength=4,
        )  # fmt: skip
        # Filled orange dots with a light rim, on top of the arrows: a gray or open marker
        # disappears against the gray tissue, and these tiles are the ones to look at.
        ax.scatter(bad["center_x_um"], bad["center_y_um"], s=26, color=CATEGORICAL[1],
                   edgecolors=SURFACE, linewidths=0.7, zorder=3)  # fmt: skip
        ax.set_xlim(extent[0], extent[1])
        ax.set_ylim(extent[2], extent[3])
        ax.set_aspect("equal")
        ax.grid(False)
        ax.set_title(r.sample_id)
        ax.set_xlabel("x (µm)")
        ax.set_ylabel("y (µm)")
        if scale_bar:
            add_scale_bar(ax)
    handles = [
        Line2D([], [], color=CATEGORICAL[0], marker=r"$\rightarrow$", markersize=12, linestyle="",
               label=f"offset of the protein image, enlarged {factor:g}×"),
        Line2D([], [], color=CATEGORICAL[1], marker="o", markeredgecolor=SURFACE, linestyle="",
               label="tile without reliable measurement"),
    ]  # fmt: skip
    fig.legend(handles=handles, loc="outside lower center", ncols=2)
    return save(fig, folder, "registration_shift_map")


def plot_shift_histogram(results: list[RegistrationResult], warn_um: float, folder: Path) -> Path:
    """Histogram of the offset per reliable tile, one panel per sample.

    Parameters
    ----------
    results
        Registration results of the samples.
    warn_um
        Warning threshold for the median offset (reference line).
    folder
        Figure folder.

    Returns
    -------
    Path
        The PNG file.
    """
    apply_style()
    n = len(results)
    fig, axes = plt.subplots(1, n, figsize=(3.6 * n, 3.0), squeeze=False, layout="constrained")
    p99 = [
        float(r.tiles.loc[r.tiles["reliable"], "shift_um"].quantile(0.99))
        for r in results
        if r.tiles["reliable"].any()
    ]
    upper = max([warn_um * 1.5, *p99])
    for ax, r in zip(axes.ravel(), results, strict=True):
        shifts = r.tiles.loc[r.tiles["reliable"], "shift_um"].clip(upper=upper)
        ax.hist(shifts, bins=40, range=(0, upper), color=CATEGORICAL[0], rwidth=0.9)
        ax.axvline(warn_um, color=TEXT_SECONDARY, linewidth=1, linestyle="--")
        ax.text(
            warn_um, ax.get_ylim()[1] * 0.95, " warn", color=TEXT_SECONDARY, va="top", fontsize=8
        )
        ax.set_title(r.sample_id)
        ax.set_xlabel("offset per tile (µm)")
        ax.set_ylabel("tiles")
    return save(fig, folder, "registration_shift_histogram")


def plot_example_tiles(
    results: list[RegistrationResult],
    images: dict[str, tuple[TiledImage, float, TiledImage, int, np.ndarray]],
    folder: Path,
    scale_bar: bool = True,
) -> Path:
    """Show three tiles per sample as overlays of the two DAPI images.

    The Xenium DAPI is shown in magenta and the protein DAPI in green, so nuclei that line
    up appear white and offsets show as magenta and green fringes. The tiles shown are the
    reliable tiles closest to the median offset and to the 90th percentile, and the reliable
    tile with the largest offset.

    Parameters
    ----------
    results
        Registration results of the samples.
    images
        Per sample: (reference image, reference pixel size µm, protein image, protein DAPI
        channel, protein pixel-to-µm matrix).
    folder
        Figure folder.
    scale_bar
        Draw a scale bar on each tile (``figures.scale_bar``).

    Returns
    -------
    Path
        The PNG file.
    """
    apply_style()
    n = len(results)
    fig, axes = plt.subplots(n, 3, figsize=(9, 3.1 * n), squeeze=False, layout="constrained")
    labels = ("near the median", "near the 90th percentile", "largest offset")
    for row, r in zip(axes, results, strict=True):
        ok = r.tiles[r.tiles["reliable"]].reset_index(drop=True)
        reference, ref_um, protein, channel, matrix = images[r.sample_id]
        if ok.empty:
            for ax in row:
                ax.axis("off")
            row[0].set_title(f"{r.sample_id}: no reliable tiles")
            continue
        picks = [
            (ok["shift_um"] - ok["shift_um"].median()).abs().idxmin(),
            (ok["shift_um"] - ok["shift_um"].quantile(0.9)).abs().idxmin(),
            ok["shift_um"].idxmax(),
        ]
        size = round(r.summary["tile_um"] / ref_um)
        for ax, pick, label in zip(row, picks, labels, strict=True):
            tile = ok.loc[pick]
            x0 = round(tile["center_x_um"] / ref_um) - size // 2
            y0 = round(tile["center_y_um"] / ref_um) - size // 2
            a = reference.read(y0, y0 + size, x0, x0 + size).astype(float)
            b = protein_tile(protein, channel, matrix, ref_um, y0, x0, size)
            a = np.clip(
                (a - np.percentile(a, 1)) / (np.ptp(np.percentile(a, [1, 99.5])) or 1), 0, 1
            )
            b = np.clip(
                (b - np.percentile(b, 1)) / (np.ptp(np.percentile(b, [1, 99.5])) or 1), 0, 1
            )
            ax.imshow(np.dstack([a, b, a]), interpolation="nearest")
            title = (
                f"{r.sample_id}, {label}\n{tile['shift_um']:.2f} µm "
                f"(dx {tile['dx_um']:+.2f}, dy {tile['dy_um']:+.2f})"
            )
            ax.set_title(title, fontsize=9)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
            if scale_bar:
                # The tiles are drawn in Xenium pixels.
                add_scale_bar(ax, um_per_unit=ref_um, color=ON_DARK, fontsize=7)
    fig.suptitle("Xenium DAPI (magenta) and protein DAPI (green); aligned nuclei look white",
                 fontsize=10, color=TEXT_SECONDARY)  # fmt: skip
    return save(fig, folder, "registration_example_tiles")
