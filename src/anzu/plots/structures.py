"""Figures of the structures step.

Where each structure's stain was acquired (stage 1); the thresholds, the structures found
and the cells' distances to them (stage 4).
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, to_rgba
from matplotlib.patches import Patch

from anzu.plots.scalebar import ON_DARK, add_scale_bar
from anzu.plots.style import (
    CATEGORICAL,
    MUTED,
    SURFACE,
    TEXT_PRIMARY,
    TEXT_SECONDARY,
    apply_style,
    save,
)
from anzu.structures import StructureMasks

#: Colors of the mask classes: one categorical hue per class, in the palette's fixed order.
#: Unstained tissue that is too thin or small to censor gets the lighter context gray.
MASK_COLORS: dict[str, str] = {
    "stained": CATEGORICAL[0],
    "censor": CATEGORICAL[1],
    "unstained": MUTED,
}


def mask_figure_name(name: str) -> str:
    """File name (without extension) of the mask map of one structure name.

    Parameters
    ----------
    name
        Structure name.

    Returns
    -------
    str
        For example ``"structures_plaques_regions"``.
    """
    return f"structures_{name}_regions"


def plot_regions(masks: list[StructureMasks], dapi: dict[str, np.ndarray], folder: Path,
                 scale_bar: bool = True) -> Path:  # fmt: skip
    """Map the tissue, the stained region and the unstained tissue, one panel per sample.

    Parameters
    ----------
    masks
        The masks of one structure name, one entry per sample.
    dapi
        The binned reference DAPI per sample, on the same grid as the masks (drawn faintly
        underneath, so the tissue's shape is visible).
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
    n = len(masks)
    fig, axes = plt.subplots(1, n, figsize=(4.4 * n, 4.8), squeeze=False, layout="constrained")
    for ax, m in zip(axes.ravel(), masks, strict=True):
        h, w = m.tissue.shape
        # Extent in µm of the reference frame: pixel (i, j) covers [j, j + 1) × [i, i + 1)
        # mask pixels, so the image spans 0 to w × pixel size, with y pointing down.
        extent = (0, w * m.grid.pixel_um, h * m.grid.pixel_um, 0)
        image = np.log1p(np.nan_to_num(dapi[m.sample_id], nan=0.0))
        ax.imshow(image, cmap="gray_r", extent=extent, alpha=0.35, interpolation="antialiased")
        overlay = np.zeros((h, w, 4))
        thin = m.unstained & ~m.censor
        for mask, color in ((m.stained, "stained"), (thin, "unstained"), (m.censor, "censor")):
            overlay[mask] = to_rgba(MASK_COLORS[color], 0.55)
        ax.imshow(overlay, extent=extent, interpolation="nearest")
        ax.set_xlim(extent[0], extent[1])
        ax.set_ylim(extent[2], extent[3])
        ax.set_aspect("equal")
        ax.grid(False)
        fraction = m.summary.get("unstained_fraction")
        title = m.sample_id if fraction is None else f"{m.sample_id}: {fraction:.1%} unstained"
        ax.set_title(title)
        ax.set_xlabel("x (µm)")
        ax.set_ylabel("y (µm)")
        if scale_bar:
            add_scale_bar(ax)
    handles = [
        Patch(color=MASK_COLORS["stained"], alpha=0.55, label="stained region"),
        Patch(color=MASK_COLORS["censor"], alpha=0.55, label="unstained tissue (censors)"),
        Patch(color=MASK_COLORS["unstained"], alpha=0.55,
              label="unstained, too thin or small to censor"),
    ]  # fmt: skip
    fig.legend(handles=handles, loc="outside lower center", ncols=3)
    return save(fig, folder, mask_figure_name(masks[0].name))


# ---- Stage 4: the structures, the thresholds and the cells' distances ----------------------

#: Blue ramp of the reference palette (light to dark), for distances. Near is dark, so the
#: cells close to structures stand out against the surface.
BLUE_RAMP: tuple[str, ...] = ("#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac",
                              "#0e3d7e")  # fmt: skip
NEAR_DARK = LinearSegmentedColormap.from_list("anzu_near_dark", BLUE_RAMP[::-1])

#: Cell map: distances are colored up to this many µm; farther cells take the lightest color.
MAP_MAX_UM: float = 200.0

#: Colors of the objects on the overview map, in the palette's fixed order: kept, each
#: filter flag (as in FILTER_REASONS), then vessel-like. Tissue edge takes violet rather
#: than the palette's teal, which is hard to tell from the vessel-like green. Flag colors
#: are only drawn as outlines (censoring) and dots (removed), never filled like the kept
#: structures, so the violet stays apart from the kept blue too.
OBJECT_COLORS: dict[str, str] = {
    "kept": CATEGORICAL[0],
    "below_min_area": CATEGORICAL[1],
    "tissue_edge": CATEGORICAL[6],
    "too_large": CATEGORICAL[3],
    "elongated": CATEGORICAL[4],
    "vessel_like": CATEGORICAL[5],
}


def figure_name(name: str, kind: str, sample_id: str | None = None) -> str:
    """File name (without extension) of a stage 4 figure.

    Parameters
    ----------
    name
        Structure name.
    kind
        Figure kind: ``intensity``, ``objects``, ``gallery``, ``cell_distance``,
        ``distance_kde`` or ``density``.
    sample_id
        For figures drawn per sample (the galleries).

    Returns
    -------
    str
        For example ``"structures_plaques_density"``.
    """
    return f"structures_{name}_{kind}" + (f"_{sample_id}" if sample_id else "")


def _rings(geometry: object) -> list[np.ndarray]:
    """Exterior and interior rings of a (Multi)Polygon as (n, 2) arrays of µm."""
    import shapely

    out = []
    for part in shapely.get_parts(geometry):
        if part.geom_type != "Polygon" or part.is_empty:
            continue
        out.append(np.asarray(part.exterior.coords))
        out += [np.asarray(r.coords) for r in part.interiors]
    return out


def _panels(n: int, width: float = 4.4, height: float = 4.8) -> tuple[plt.Figure, np.ndarray]:
    """Make a row of ``n`` panels, wrapping after four."""
    cols = min(n, 4)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(width * cols, height * rows), squeeze=False,
                             layout="constrained")  # fmt: skip
    for ax in axes.ravel()[n:]:
        ax.set_visible(False)
    return fig, axes.ravel()


def plot_intensity_histograms(histograms: list, thresholds: list, folder: Path) -> Path:
    """Histogram of the background-corrected intensity with the candidate thresholds.

    One panel per sample. Counts are on a log axis (structures are a small part of the
    tissue). The threshold used is drawn in the first categorical color and labeled; the
    other candidates are gray.

    Parameters
    ----------
    histograms
        Per sample, the histogram table (``bin_start``, ``bin_end``, ``count``,
        ``sample_id``, ``structure``) of one structure name.
    thresholds
        Per sample, the thresholds table (``rule``, ``threshold``, ``used``), same order.
    folder
        Figure folder.

    Returns
    -------
    Path
        The PNG file.
    """
    apply_style()
    fig, axes = _panels(len(histograms), 4.8, 3.4)
    for ax, hist, thr in zip(axes, histograms, thresholds, strict=True):
        counts = hist["count"].to_numpy(float)
        starts, ends = hist["bin_start"].to_numpy(), hist["bin_end"].to_numpy()
        # Show up to the 99.9th percentile of the values, or past the largest candidate:
        # the brightest pixels stretch the axis far beyond the structures' range.
        cumulative = np.cumsum(counts) / counts.sum()
        upper = ends[min(np.searchsorted(cumulative, 0.999), len(ends) - 1)]
        upper = max(upper, 1.2 * float(thr["threshold"].max()))
        ax.stairs(counts, np.r_[starts, ends[-1]], color=TEXT_SECONDARY, linewidth=1)
        ax.set_yscale("log")
        ax.set_xlim(starts[0], upper)
        # Candidates often lie close together, so only the threshold used is labeled on its
        # line; every candidate's value is listed in the corner.
        for row in thr.sort_values("used").itertuples():
            used = bool(row.used)
            ax.axvline(row.threshold, color=CATEGORICAL[0] if used else MUTED,
                       linewidth=2 if used else 1, linestyle="-" if used else "--")  # fmt: skip
            if used:
                ax.text(row.threshold, 0.98, f" {row.rule} (used)", va="top", ha="left",
                        transform=ax.get_xaxis_transform(), fontsize=8,
                        color=TEXT_PRIMARY)  # fmt: skip
        listing = "\n".join(f"{r.rule}: {r.threshold:.4g}" + ("  (used)" if r.used else "")
                            for r in thr.itertuples())  # fmt: skip
        ax.text(0.98, 0.98, listing, transform=ax.transAxes, va="top", ha="right", fontsize=7,
                color=TEXT_SECONDARY, family="monospace",
                bbox={"facecolor": SURFACE, "edgecolor": "none", "alpha": 0.85})  # fmt: skip
        ax.set_title(str(hist["sample_id"].iloc[0]))
        ax.set_xlabel("background-corrected intensity")
        ax.set_ylabel("pixels")
    name = str(histograms[0]["structure"].iloc[0])
    return save(fig, folder, figure_name(name, "intensity"))


def plot_object_overview(objects: list, dapi: dict, mask_pixel_um: dict, folder: Path,
                         scale_bar: bool = True) -> Path:  # fmt: skip
    """Map of the kept structures and the removed objects, one panel per sample.

    Kept structures are drawn filled (vessel-like ones in their own color); censoring
    objects as outlines and removed objects as small dots at their centroid, both colored
    by their first removal reason (or as vessel-like), under the kept ones.

    Parameters
    ----------
    objects
        Per sample, the :class:`~anzu.structure_segmentation.StructureObjects` of one name.
    dapi
        The binned reference DAPI per sample (drawn faintly underneath).
    mask_pixel_um
        Pixel size of the DAPI grid per sample, in µm.
    folder
        Figure folder.
    scale_bar
        Draw a scale bar on each map.

    Returns
    -------
    Path
        The PNG file.
    """
    from matplotlib.collections import PolyCollection
    from matplotlib.lines import Line2D

    from anzu.structure_segmentation import FILTER_REASONS

    apply_style()
    fig, axes = _panels(len(objects))
    # Flags drawn on any panel, for the legend: flags set to keep have no color of their own
    # (vessel-like excepted).
    drawn: set[str] = set()
    for ax, obj in zip(axes, objects, strict=True):
        image = dapi[obj.sample_id]
        h, w = image.shape
        p = mask_pixel_um[obj.sample_id]
        extent = (0, w * p, h * p, 0)
        ax.imshow(np.log1p(np.nan_to_num(image, nan=0.0)), cmap="gray_r", extent=extent,
                  alpha=0.25, interpolation="antialiased")  # fmt: skip
        table = obj.table
        vessel = set()
        if "vessel_like" in table:
            vessel = set(table.loc[table["vessel_like"].fillna(False).astype(bool), "label"])
        for key, labels in (("kept", [k for k in obj.outlines if k not in vessel]),
                            ("vessel_like", [k for k in obj.outlines if k in vessel])):  # fmt: skip
            rings = [r for k in labels for r in _rings(obj.outlines[k])]
            if rings:
                drawn.add(key)
                ax.add_collection(PolyCollection(rings, facecolors=OBJECT_COLORS[key],
                                                 edgecolors=OBJECT_COLORS[key],
                                                 linewidths=0.6, zorder=3))  # fmt: skip
            # Most structures are a few µm across, below a screen pixel on a whole-section
            # map: a dot at the centroid keeps each one visible.
            rows = table[table["label"].isin(labels)] if len(table) else table
            if len(rows):
                ax.scatter(rows["centroid_x_um"], rows["centroid_y_um"], s=5,
                           color=OBJECT_COLORS[key], linewidths=0, zorder=3)  # fmt: skip
        # The first reason decides the color: vessel-like, or the first filter reason.
        first = (table["decision"].str.split(";").str[0].str.strip()
                 if len(table) else pd.Series(dtype=str))  # fmt: skip
        role = table["role"] if "role" in table else pd.Series("removed", index=table.index)
        for reason in (*FILTER_REASONS, "vessel_like"):
            color = OBJECT_COLORS[reason]
            labels = table.loc[(role == "censoring") & (first == reason), "label"]
            rings = [r for k in labels if int(k) in obj.censoring_outlines
                     for r in _rings(obj.censoring_outlines[int(k)])]  # fmt: skip
            if rings:
                ax.add_collection(PolyCollection(rings, facecolors="none", edgecolors=color,
                                                 linewidths=0.8, zorder=2.5))  # fmt: skip
            rows = table[(role == "removed") & (first == reason)]
            if rings or len(rows):
                drawn.add(reason)
            # Removed objects are usually many small ones: smaller dots, under the rest.
            ax.scatter(rows["centroid_x_um"], rows["centroid_y_um"], s=1.5, color=color,
                       linewidths=0, zorder=2)  # fmt: skip
        ax.set_xlim(extent[0], extent[1])
        ax.set_ylim(extent[2], extent[3])
        ax.set_aspect("equal")
        ax.grid(False)
        s = obj.summary
        ax.set_title(f"{obj.sample_id}: {s.get('n_kept', 0)} kept of {s.get('n_objects', 0)}")
        ax.set_xlabel("x (µm)")
        ax.set_ylabel("y (µm)")
        if scale_bar:
            add_scale_bar(ax)
    handles = [
        Patch(color=OBJECT_COLORS["kept"], label="kept (structure)"),
        Patch(facecolor="none", edgecolor=TEXT_SECONDARY, label="outline: censors distances"),
        Line2D([], [], marker="o", linestyle="", markersize=3, color=TEXT_SECONDARY,
               label="dot: removed"),
    ]  # fmt: skip
    handles += [Patch(color=OBJECT_COLORS[r], label=r.replace("_", " "))
                for r in (*FILTER_REASONS, "vessel_like") if r in drawn]  # fmt: skip
    fig.legend(handles=handles, loc="outside lower center", ncols=3)
    return save(fig, folder, figure_name(objects[0].name, "objects"))


def plot_gallery(items: list, crops: list, folder: Path, name: str, sample_id: str,
                 channel_label: str, scale_bar: bool = True,
                 tissue: tuple[np.ndarray, float] | None = None) -> Path:  # fmt: skip
    """Full-resolution crops of chosen structures, one row per group, outline on top.

    The contrast is shared within a group (1st to 99.5th percentile of its crops), so the
    crops of a group can be compared.

    Parameters
    ----------
    items
        :class:`~anzu.structure_qc.GalleryItem` objects, in group order.
    crops
        Per item, the crop (2-D array at the reference pixel size) and its extent
        (x0, x1, y1, y0) in µm.
    folder
        Figure folder.
    name
        Structure name.
    sample_id
        Sample ID.
    channel_label
        What the crops show (for the figure title), for example ``"Abeta"``.
    scale_bar
        Draw a scale bar on each crop.
    tissue
        The tissue mask and its pixel size in µm, to draw the tissue edge (dashed) where it
        crosses a crop; None to leave it out.

    Returns
    -------
    Path
        The PNG file.
    """
    apply_style()
    groups = list(dict.fromkeys(i.group for i in items))
    cols = max(sum(i.group == g for i in items) for g in groups)
    fig, axes = plt.subplots(len(groups), cols, figsize=(1.9 * cols, 2.2 * len(groups)),
                             squeeze=False, layout="constrained")  # fmt: skip
    for r, group in enumerate(groups):
        members = [(i, c) for i, c in zip(items, crops, strict=True) if i.group == group]
        values = np.concatenate([c[0].ravel() for _, c in members])
        low, high = np.percentile(values, [1, 99.5]) if values.size else (0.0, 1.0)
        high = high if high > low else low + 1
        for c in range(cols):
            ax = axes[r, c]
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
            if c >= len(members):
                ax.set_visible(False)
                continue
            item, (crop, extent) = members[c]
            ax.imshow(np.clip((crop - low) / (high - low), 0, 1), cmap="gray", extent=extent,
                      interpolation="nearest")  # fmt: skip
            if tissue is not None:
                _tissue_edge(ax, tissue[0], tissue[1], extent)
            for ring in _rings(item.geometry):
                ax.plot(ring[:, 0], ring[:, 1], color=CATEGORICAL[1], linewidth=1)
            ax.set_xlim(extent[0], extent[1])
            ax.set_ylim(extent[2], extent[3])
            ax.set_aspect("equal")
            ax.set_xlabel(item.caption, fontsize=7)
            for spine in ax.spines.values():
                spine.set_visible(False)
            if c == 0:
                ax.set_ylabel(group, fontsize=8, color=TEXT_PRIMARY)
            if scale_bar:
                add_scale_bar(ax, color=ON_DARK, fontsize=6)
    fig.suptitle(f"{sample_id}: {name} ({channel_label})", fontsize=11, fontweight="bold")
    return save(fig, folder, figure_name(name, "gallery", sample_id))


def _tissue_edge(ax: object, tissue: np.ndarray, pixel_um: float, extent: tuple) -> None:
    """Draw the tissue mask's edge (dashed) within a crop.

    Parameters
    ----------
    ax
        Matplotlib axes.
    tissue
        Tissue mask on its grid.
    pixel_um
        Mask pixel size in µm.
    extent
        The crop's extent (x0, x1, y1, y0) in µm.
    """
    x0, x1, y1, y0 = extent
    # Mask pixels around the crop, one extra on each side so the edge reaches the border.
    c0, c1 = max(0, int(x0 / pixel_um) - 1), min(tissue.shape[1], int(x1 / pixel_um) + 2)
    r0, r1 = max(0, int(y0 / pixel_um) - 1), min(tissue.shape[0], int(y1 / pixel_um) + 2)
    part = tissue[r0:r1, c0:c1]
    if part.size == 0 or part.all() or not part.any():
        return
    # Contour at 0.5 through the pixel centers: halfway between tissue and background.
    xs = (np.arange(c0, c1) + 0.5) * pixel_um
    ys = (np.arange(r0, r1) + 0.5) * pixel_um
    ax.contour(xs, ys, part.astype(float), levels=[0.5], colors=[CATEGORICAL[0]],
               linewidths=0.8, linestyles="dashed")  # fmt: skip


def plot_cell_distances_map(panels: list, folder: Path, name: str,
                            scale_bar: bool = True) -> Path:  # fmt: skip
    """Cells colored by their distance to the nearest structure, one panel per sample.

    Cells in the stained region that are not censored are colored from dark (touching) to
    light (:data:`MAP_MAX_UM` or farther); other cells are gray. Structure outlines are
    drawn on top.

    Parameters
    ----------
    panels
        Per sample: (sample ID, table with ``centroid_x_um``, ``centroid_y_um``,
        ``dist_um``, ``in_stained_region`` and ``censored``, structure outlines in µm,
        censoring objects' outlines in µm, (width, height) of the frame in µm).
    folder
        Figure folder.
    name
        Structure name.
    scale_bar
        Draw a scale bar on each map.

    Returns
    -------
    Path
        The PNG file.
    """
    from matplotlib.collections import PolyCollection

    apply_style()
    fig, axes = _panels(len(panels))
    mappable = None
    for ax, (sample_id, cells, outlines, censoring, size) in zip(axes, panels, strict=True):
        measured = (cells["in_stained_region"].astype(bool)
                    & ~cells["censored"].fillna(False).astype(bool)
                    & cells["dist_um"].notna())  # fmt: skip
        other = cells[~measured]
        ax.scatter(other["centroid_x_um"], other["centroid_y_um"], s=0.6, color=MUTED,
                   linewidths=0, rasterized=True)  # fmt: skip
        shown = cells[measured].sort_values("dist_um", ascending=False)  # near on top
        mappable = ax.scatter(shown["centroid_x_um"], shown["centroid_y_um"], s=0.8,
                              c=np.minimum(shown["dist_um"], MAP_MAX_UM), cmap=NEAR_DARK,
                              vmin=0, vmax=MAP_MAX_UM, linewidths=0, rasterized=True)  # fmt: skip
        rings = [r for g in outlines for r in _rings(g)]
        if rings:
            ax.add_collection(
                PolyCollection(rings, facecolors="none", edgecolors=CATEGORICAL[1], linewidths=0.6)
            )
        # Censoring objects: not structures, drawn in gray (the cells around them that are
        # closer to them than to a structure are the gray, censored ones).
        rings = [r for g in censoring for r in _rings(g)]
        if rings:
            ax.add_collection(PolyCollection(rings, facecolors="none", edgecolors=TEXT_SECONDARY,
                                             linewidths=0.6))  # fmt: skip
        ax.set_xlim(0, size[0])
        ax.set_ylim(size[1], 0)
        ax.set_aspect("equal")
        ax.grid(False)
        ax.set_title(sample_id)
        ax.set_xlabel("x (µm)")
        ax.set_ylabel("y (µm)")
        if scale_bar:
            add_scale_bar(ax)
    if mappable is not None:
        bar = fig.colorbar(mappable, ax=list(axes[: len(panels)]), location="bottom",
                           shrink=0.5, extend="max")  # fmt: skip
        bar.set_label(f"distance from the cell outline to the nearest structure ({name}), µm; "
                      f"gray: outside the stained region or censored")  # fmt: skip
    return save(fig, folder, figure_name(name, "cell_distance"))


def plot_distance_kde(tables: list, bandwidth_um: float, upper_um: float, folder: Path,
                      name: str) -> Path:  # fmt: skip
    """Kernel density estimates of the two distances, one line per sample.

    Cells in the stained region that are not censored. Cells at distance 0 (touching a
    structure, or with the centroid inside one) are a point mass a smooth curve cannot
    show; their share is given in the legend, and each curve integrates to the rest.

    Parameters
    ----------
    tables
        Per sample, the stage 3 distances of one structure name.
    bandwidth_um
        Kernel sigma in µm.
    upper_um
        Largest distance shown.
    folder
        Figure folder.
    name
        Structure name.

    Returns
    -------
    Path
        The PNG file.
    """
    from anzu.structure_qc import distance_kde

    apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.6), layout="constrained", sharey=True)
    columns = (("dist_um", "cell outline to structure outline", "touching"),
               ("centroid_dist_um", "cell centroid to structure outline", "inside"))  # fmt: skip
    for ax, (column, label, zero) in zip(axes, columns, strict=True):
        for k, table in enumerate(tables):
            measured = (table["in_stained_region"].astype(bool)
                        & ~table["censored"].fillna(False).astype(bool))  # fmt: skip
            values = table.loc[measured, column].to_numpy(float)
            values = values[np.isfinite(values)]
            if not len(values):
                continue
            x, density = distance_kde(values, bandwidth_um, upper_um)
            share = float((values == 0).mean())
            ax.plot(x, density, color=CATEGORICAL[k % len(CATEGORICAL)],
                    label=f"{table['sample_id'].iloc[0]} ({share:.1%} {zero})")  # fmt: skip
        ax.set_xlim(0, upper_um)
        ax.set_ylim(bottom=0)
        ax.set_xlabel(f"distance, {label} (µm)")
        ax.legend(loc="upper right")
    axes[0].set_ylabel("density (per µm)")
    fig.suptitle(f"Distance to the nearest structure ({name}), kernel sigma {bandwidth_um:g} µm",
                 fontsize=11, fontweight="bold")  # fmt: skip
    return save(fig, folder, figure_name(name, "distance_kde"))


def plot_density(results: list, folder: Path, name: str) -> Path:
    """Cells per mm² of stained tissue by distance to the nearest structure.

    Per sample, the smooth estimate (line) and the band estimates (points at the band
    middles, with Poisson standard errors); the density inside structures is a diamond at
    0. One color per sample. A dotted line marks where the smooth estimate stops.

    Parameters
    ----------
    results
        Per sample, the :class:`~anzu.structure_qc.DensityResult` of one structure name.
    folder
        Figure folder.
    name
        Structure name.

    Returns
    -------
    Path
        The PNG file.
    """
    apply_style()
    fig, ax = plt.subplots(figsize=(7.2, 3.8), layout="constrained")
    last = 0.0
    for k, result in enumerate(results):
        color = CATEGORICAL[k % len(CATEGORICAL)]
        curve, bands = result.curve, result.bands
        sample_id = str(bands["sample_id"].iloc[0])
        ax.plot(curve["distance_um"], curve["density_per_mm2"], color=color, label=sample_id)
        inner = bands[np.isfinite(bands["lo_um"]) & np.isfinite(bands["hi_um"])]
        middle = (inner["lo_um"] + inner["hi_um"]) / 2
        ax.errorbar(middle, inner["density_per_mm2"], yerr=inner["density_se"], fmt="o",
                    markersize=3, color=color, alpha=0.6, linewidth=1)  # fmt: skip
        inside = bands[bands["band"] == "inside"]
        ax.plot([0], inside["density_per_mm2"], marker="D", markersize=6, color=color,
                linestyle="")  # fmt: skip
        last = max(last, float(inner["hi_um"].max()))
        end = result.curve_end_um
        if end is not None and np.isfinite(end):
            # Mark where the line stops, so its end is not read as a drop in density.
            ax.axvline(end, color=color, linestyle=":", linewidth=1)
            ax.annotate(f"{sample_id}: line ends at {end:.0f} µm\n(too little tissue farther out)",
                        (end, 1), xycoords=("data", "axes fraction"), xytext=(4, -4),
                        textcoords="offset points", va="top", fontsize=7,
                        color=TEXT_SECONDARY)  # fmt: skip
    ax.set_xlim(-5, last)
    ax.set_ylim(bottom=0)
    ax.set_xlabel(f"distance from the cell centroid to the nearest structure ({name}), µm")
    ax.set_ylabel("cells per mm² of stained tissue")
    ax.legend(loc="lower right")
    return save(fig, folder, figure_name(name, "density"))
