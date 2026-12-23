"""Structures, stage 4: numbers behind the report's structures section.

- Cell density by distance: cells per mm² of stained tissue at each distance from the
  nearest structure. Cells are placed by their centroid distance (point to structure
  outline), and the tissue area at each distance comes from a distance map of the same
  region with the same definition (pixel center to structure outline). Tissue that is
  closer to censored (unstained) tissue than to a structure is left out, as are censored
  cells, so a structure hidden in unstained tissue does not lower the density near it.
  Two estimates: counts in distance bands (with Poisson standard errors), and a smooth
  curve, the ratio of two kernel density estimates (of the cells and of the area) with the
  same Gaussian kernel.
- Kernel density estimates of the cell distances.
- Gallery picks: which structures to show at full resolution.

Kernel density estimates are computed on a fine grid (0.5 µm bins): the values are
counted in the bins and the counts smoothed with a Gaussian of sigma ``kde_bandwidth_um``.
Distances cannot be negative, so the kernel is reflected at 0 (otherwise the estimate
would drop by half at 0, an artifact of the method).

Coordinates are µm in the reference frame; distances are µm.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d

from anzu.config import StructureSettings
from anzu.structure_curation import censoring_on_mask_grid
from anzu.structure_distances import mask_distance_map
from anzu.structure_segmentation import (
    GALLERY_REMOVED,
    TILE_PX,
    StructureObjects,
    _tiles,
    capped_distance,
    removed_picks,
    resample_mask,
)
from anzu.structures import MaskGrid, StructureMasks

#: Bin width (µm) of the fine grid the kernel density estimates are computed on.
KDE_STEP_UM: float = 0.5

#: Kept structures per gallery group (the largest, a random choice, vessel-like).
GALLERY_KEPT: int = 8

#: Seed of the random gallery choice, so reruns show the same structures.
GALLERY_SEED: int = 0

#: A gallery crop is this many times the structure's size, and at least
#: :data:`GALLERY_MIN_UM` across.
GALLERY_CONTEXT: float = 3.0
GALLERY_MIN_UM: float = 40.0

#: The density curve is left out where the tissue under the kernel would hold fewer than
#: this many cells at the overall density: too little tissue to estimate a density. With
#: 50 cells the Poisson noise of the estimate is about 14% (1 / sqrt(50)); with fewer, the
#: curve swings between neighboring distances far from all structures.
MIN_EXPECTED_CELLS: float = 50.0


def smooth_counts(
    counts: np.ndarray, bandwidth_um: float, step_um: float = KDE_STEP_UM
) -> np.ndarray:
    """Smooth counts on a fine distance grid with a Gaussian kernel, reflected at 0.

    Parameters
    ----------
    counts
        Counts (or areas) in bins of ``step_um`` starting at 0.
    bandwidth_um
        The kernel's sigma in µm.
    step_um
        Bin width in µm.

    Returns
    -------
    numpy.ndarray
        Smoothed values, same length. Their sum equals that of ``counts`` up to what the
        kernel moves past the last bin.
    """
    # mode="reflect" mirrors the counts about the edge of the first bin (distance 0).
    return gaussian_filter1d(np.asarray(counts, float), bandwidth_um / step_um, mode="reflect",
                             truncate=4.0)  # fmt: skip


def distance_kde(values: np.ndarray, bandwidth_um: float, upper_um: float,
                 step_um: float = KDE_STEP_UM) -> tuple[np.ndarray, np.ndarray]:  # fmt: skip
    """Kernel density estimate of positive distances, reflected at 0.

    Parameters
    ----------
    values
        Distances in µm (zeros, NaN and negative values are left out).
    bandwidth_um
        The kernel's sigma in µm.
    upper_um
        Largest distance of the estimate.
    step_um
        Grid step in µm.

    Returns
    -------
    tuple of numpy.ndarray
        Grid (bin centers, µm) and density per µm, scaled so that its integral is the
        fraction of all finite values that are positive (the curve and the share at 0
        together make 1).
    """
    values = np.asarray(values, float)
    values = values[np.isfinite(values)]
    n = len(values)
    # Count up to four bandwidths past the end, so the kernel near the end sees its data.
    edges = np.arange(0, upper_um + 4 * bandwidth_um + step_um, step_um)
    counts, _ = np.histogram(values[values > 0], edges)
    smooth = smooth_counts(counts, bandwidth_um, step_um)
    keep = edges[:-1] < upper_um
    centers = (edges[:-1] + step_um / 2)[keep]
    density = smooth[keep] / (n * step_um) if n else np.zeros(keep.sum())
    return centers, density


def band_labels(edges: list[float]) -> list[str]:
    """Names of the distance bands: ``"inside"``, ``"0-10"``, ..., ``">500"``.

    Parameters
    ----------
    edges
        Band edges in µm.

    Returns
    -------
    list of str
        One name per band, the band inside structures first.
    """
    inner = [f"{a:g}-{b:g}" for a, b in itertools.pairwise(edges)]
    return ["inside", *inner, f">{edges[-1]:g}"]


@dataclass
class DensityResult:
    """Cell density by distance of one sample and structure name.

    Parameters
    ----------
    bands
        One row per band: ``band``, ``lo_um``, ``hi_um``, ``area_mm2``, ``n_cells``,
        ``density_per_mm2``, ``density_se`` (Poisson) and ``relative_density`` (to the
        density over all bands).
    curve
        The smooth estimate: ``distance_um``, ``density_per_mm2`` and ``relative_density``
        (missing where there is too little tissue to estimate it).
    curve_end_um
        Distance (µm) where the smooth estimate stops: the end of its first unbroken
        stretch from 0, because farther out the tissue under the kernel would hold fewer
        than :data:`MIN_EXPECTED_CELLS` cells. None when it runs to the last band edge, NaN
        when there is no estimate at all.
    n_cells
        Cells that count: centroid in the stained region, not censored, distance known.
    n_cells_below_first_edge
        Those of them that are in no band, at a distance above 0 and below the first band
        edge. Always 0 when the first edge is 0. Such cells, and the tissue at these
        distances, are also left out of the overall density.
    """

    bands: pd.DataFrame
    curve: pd.DataFrame
    curve_end_um: float | None = None
    n_cells: int = 0
    n_cells_below_first_edge: int = 0


@dataclass
class DistanceField:
    """Distance to the nearest structure at every point of the stained, uncensored tissue.

    One distance map serves the tissue area at each distance and the distance of any point
    (a cell centroid or a transcript), with the same definitions, so densities (counts per
    mm² of tissue at a distance) compare like with like:

    - distance: from the point (or pixel center) to the nearest structure outline, in µm;
      0 inside a structure;
    - tissue counts only in the stained region and only where it is not closer to censored
      tissue (unstained tissue and censoring structures) than to any structure;
    - distances beyond ``upper_um`` are recorded as infinite ("farther than anything
      binned"). Whether censored tissue is closer still has to be decided there, so that
      tissue and cells far from all structures are left out by the same rule: for this,
      the distance to the structures comes from the mask grid (``far``), which is accurate
      to about a mask pixel, like the distance to the censored tissue.

    Build it with :func:`distance_field`.

    Parameters
    ----------
    grid
        The segmentation grid of the label image.
    to_pixel
        Memory-mapped distance (µm) from each pixel center to the nearest structure pixel
        center, 0 inside structures, capped (see
        :func:`~anzu.structure_segmentation.capped_distance`).
    stained
        Stained region resampled onto ``grid``.
    censor
        Distance (µm) to the censored tissue on the mask grid, or None when nothing is
        censored.
    mask_grid
        The mask grid ``censor`` is on.
    upper_um
        Distances are exact up to this value.
    far
        Distance (µm) to the structures on the mask grid, not capped. Required with
        ``censor``, None when nothing is censored.

    Raises
    ------
    ValueError
        When ``censor`` is given without ``far``.
    """

    grid: MaskGrid
    to_pixel: np.ndarray
    stained: np.ndarray
    censor: np.ndarray | None
    mask_grid: MaskGrid
    upper_um: float
    far: np.ndarray | None

    def __post_init__(self) -> None:
        """Check that tissue beyond the limit can be compared with the censored tissue."""
        if self.censor is not None and self.far is None:
            raise ValueError(
                "a distance field with censored tissue needs the distance to the structures on "
                "the mask grid (far), so at least one structure"
            )

    def _distances(self, raw: np.ndarray) -> np.ndarray:
        """Distances (µm) to the nearest structure outline from values of ``to_pixel``."""
        p = self.grid.pixel_um
        # Pixel center to structure outline: half a pixel less than to the nearest
        # structure pixel's center.
        d = np.where(raw == 0, 0.0, np.maximum(raw.astype(float) - p / 2, 0))
        # Capped pixels are farther than anything binned. The map stores the cap as float32,
        # which can be just below or above the exact value, so compare with the stored one.
        d[raw >= np.float32(self.upper_um + p)] = np.inf
        return d

    def _not_censored(self, d: np.ndarray, at: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
        """Whether censored tissue is not closer than the nearest structure.

        Parameters
        ----------
        d
            Distances from :meth:`_distances` (µm, infinite beyond the cap).
        at
            Index into the mask grid that gives the mask pixel of each value of ``d``.

        Returns
        -------
        numpy.ndarray
            Boolean, the shape of ``d``.
        """
        if self.censor is None:
            return np.ones(d.shape, bool)
        # Beyond the cap the mask grid gives the distance to the structures. It can be about a
        # mask pixel too short, so it is kept at or above the cap these pixels are known to
        # exceed (the cap is upper_um + a pixel, less the half pixel to the outline).
        at_least = self.upper_um + self.grid.pixel_um / 2
        to_structure = np.where(np.isinf(d), np.maximum(self.far[at], at_least), d)
        return ~(self.censor[at] < to_structure)

    def _mask_index(self, index: np.ndarray, axis: int) -> np.ndarray:
        """Mask-grid rows (axis 0) or columns (axis 1) holding segmentation pixel centers."""
        p, m = self.grid.pixel_um, self.mask_grid
        centers = (np.asarray(index) + 0.5) * p
        return np.minimum((centers / m.pixel_um).astype(np.int64), m.shape[axis] - 1)

    def tile(self, y0: int, y1: int, x0: int, x1: int) -> tuple[np.ndarray, np.ndarray]:
        """Distances and the tissue that counts, for one tile of the segmentation grid.

        Parameters
        ----------
        y0, y1, x0, x1
            Tile bounds in segmentation pixels (end exclusive).

        Returns
        -------
        tuple of numpy.ndarray
            Distance (µm) from each pixel center to the nearest structure outline (0
            inside, infinite beyond ``upper_um``), and a boolean mask of the pixels that
            count (stained, and not closer to censored tissue than to a structure).
        """
        d = self._distances(np.asarray(self.to_pixel[y0:y1, x0:x1]))
        at = np.ix_(self._mask_index(np.arange(y0, y1), 0), self._mask_index(np.arange(x0, x1), 1))
        keep = self.stained[y0:y1, x0:x1] & self._not_censored(d, at)
        return d, keep

    def points(self, x_um: np.ndarray, y_um: np.ndarray) -> np.ndarray:
        """Distance (µm) of points to the nearest structure, read from the map.

        A point takes the value of the segmentation pixel it lies in. The error is at most
        about 0.7 pixel (the distance from a pixel's center to its corner), 0.6 µm on the
        default 0.85 µm grid.

        Parameters
        ----------
        x_um, y_um
            Point coordinates in µm of the reference frame.

        Returns
        -------
        numpy.ndarray
            Distance in µm: 0 inside a structure, infinite beyond ``upper_um``, NaN where
            the point does not count (outside the grid or the stained region, or closer to
            censored tissue than to any structure).
        """
        p = self.grid.pixel_um
        rows = np.floor(np.asarray(y_um, float) / p).astype(np.int64)
        cols = np.floor(np.asarray(x_um, float) / p).astype(np.int64)
        on = (rows >= 0) & (rows < self.grid.shape[0]) & (cols >= 0) & (cols < self.grid.shape[1])
        out = np.full(len(rows), np.nan)
        r, c = rows[on], cols[on]
        # Fancy indexing into the memory map reads only the pixels needed.
        d = self._distances(np.asarray(self.to_pixel[r, c]))
        at = (self._mask_index(r, 0), self._mask_index(c, 1))
        keep = self.stained[r, c] & self._not_censored(d, at)
        out[np.flatnonzero(on)[keep]] = d[keep]
        return out

    def area_histograms(self, *edges: np.ndarray, tile_px: int = TILE_PX) -> list[AreaProfile]:
        """Tissue area that counts, by distance to the nearest structure.

        Parameters
        ----------
        *edges
            One or more sets of bin edges in µm. The map is read once for all of them.
            Tissue outside the structures but nearer than a first edge above 0 is in no bin.
        tile_px
            Tile side in segmentation pixels.

        Returns
        -------
        list of AreaProfile
            One per set of edges. Areas in mm²: inside structures, per bin (pixels with a
            distance above 0), and beyond the last edge.
        """
        px_mm2 = self.grid.pixel_um**2 / 1e6
        bins = [np.zeros(len(e) - 1) for e in edges]
        beyond = [0] * len(edges)
        inside = 0
        for y0, y1, x0, x1 in _tiles(self.grid.shape, tile_px):
            d, keep = self.tile(y0, y1, x0, x1)
            inside += int((keep & (d == 0)).sum())
            out = d[keep & (d > 0)]
            for k, e in enumerate(edges):
                bins[k] += np.histogram(out, e)[0]
                # np.histogram's last bin includes the last edge itself.
                beyond[k] += int((out > float(e[-1])).sum())
        return [AreaProfile(inside * px_mm2, b * px_mm2, n * px_mm2)
                for b, n in zip(bins, beyond, strict=True)]  # fmt: skip


@dataclass
class AreaProfile:
    """Tissue area by distance to the nearest structure (see :class:`DistanceField`).

    Parameters
    ----------
    inside_mm2
        Area inside structures, mm².
    bins_mm2
        Area per distance bin (distance above 0), mm².
    beyond_mm2
        Area farther than the last bin edge, mm².
    """

    inside_mm2: float
    bins_mm2: np.ndarray
    beyond_mm2: float

    @property
    def total_mm2(self) -> float:
        """All tissue that counts, mm²."""
        return float(self.inside_mm2 + self.bins_mm2.sum() + self.beyond_mm2)


def distance_field(labels: np.ndarray, grid: MaskGrid, stained: np.ndarray, censor: np.ndarray,
                   mask_grid: MaskGrid, upper_um: float, workdir: Path,
                   tile_px: int = TILE_PX) -> DistanceField:  # fmt: skip
    """Build the distance map of one sample and structure name.

    Parameters
    ----------
    labels
        Label image of the kept structures on ``grid`` (0 outside structures).
    grid
        The segmentation grid.
    stained, censor
        The stained region and the censored tissue (unstained tissue and censoring
        structures) on ``mask_grid``, as in the stage 1 masks after stage 2.
    mask_grid
        The mask grid.
    upper_um
        Distances are exact up to this value; farther ones count as infinite.
    workdir
        Folder for the memory-mapped distance map (a temporary file).
    tile_px
        Tile side in segmentation pixels.

    Returns
    -------
    DistanceField
        The distance map with the stained region and censoring.
    """
    workdir.mkdir(parents=True, exist_ok=True)
    p = grid.pixel_um
    to_pixel = capped_distance(labels == 0, p, upper_um + p, workdir / "density_distance.npy",
                               outside=True, tile_px=tile_px)  # fmt: skip
    # Censoring of tissue uses the same map as the cells' censoring (stage 3): the distance
    # to the censored tissue on the mask grid.
    to_censor = mask_distance_map(censor, mask_grid.pixel_um)
    far = None
    if to_censor is not None:
        # Uncapped distances to the structures, for tissue beyond the cap. On the mask grid a
        # whole section fits in memory; the structures are drawn onto it as censoring
        # structures are, so none is too small to appear.
        on_mask = censoring_on_mask_grid(labels > 0, p, mask_grid.shape, mask_grid.pixel_um)
        far = mask_distance_map(on_mask, mask_grid.pixel_um)
    return DistanceField(grid, to_pixel, resample_mask(stained, mask_grid, grid), to_censor,
                         mask_grid, upper_um, far)  # fmt: skip


def density_by_distance(
    objects: StructureObjects,
    masks: StructureMasks,
    distances: pd.DataFrame,
    settings: StructureSettings,
    workdir: Path,
    tile_px: int = TILE_PX,
) -> DensityResult | None:
    """Cells per mm² of stained, uncensored tissue as a function of distance to structures.

    Parameters
    ----------
    objects
        The sample's structures of this name (the label image on the segmentation grid).
    masks
        The stage 1 masks (stained region and censored tissue on the mask grid).
    distances
        The sample's cell distances to this structure name (stage 3 table).
    settings
        ``density_bands_um`` and ``kde_bandwidth_um``.
    workdir
        Folder for the distance map (a temporary memory map).
    tile_px
        Tile side in segmentation pixels.

    Returns
    -------
    DensityResult or None
        None when the sample has no kept structures.
    """
    if not objects.labels.any():
        return None
    edges = np.asarray(settings.density_bands_um, float)
    bw = settings.kde_bandwidth_um
    last = float(edges[-1])
    # Distances are needed exactly up to the last band edge plus the kernel's reach; beyond
    # that, a pixel only needs to be known as "beyond the last edge".
    fine_upper = last + 4 * bw
    fine = np.arange(0, fine_upper + KDE_STEP_UM, KDE_STEP_UM)
    field = distance_field(objects.labels, objects.grid, masks.stained, masks.censor,
                           masks.grid, fine_upper, workdir, tile_px)  # fmt: skip
    fine_area, band_area = field.area_histograms(fine, edges, tile_px=tile_px)
    area_fine = fine_area.bins_mm2
    area_bands = band_area.bins_mm2

    region = distances["in_stained_region"].astype(bool) & ~distances["censored"].fillna(
        False
    ).astype(bool)
    cdist = distances.loc[region, "centroid_dist_um"].to_numpy(float)
    cdist = cdist[np.isfinite(cdist)]
    n_inside = int((cdist == 0).sum())
    outside = cdist[cdist > 0]
    cells_bands = np.histogram(outside, edges)[0]
    n_beyond = int((outside > last).sum())

    # With a first edge above 0, the cells and the tissue between the structures and that edge
    # are in no band, so both are missing from the overall density as well.
    areas = np.r_[band_area.inside_mm2, area_bands, band_area.beyond_mm2]
    cells = np.r_[n_inside, cells_bands, n_beyond]
    overall = cells.sum() / areas.sum() if areas.sum() else np.nan
    with np.errstate(invalid="ignore", divide="ignore"):
        density = np.where(areas > 0, cells / areas, np.nan)
        se = np.where(areas > 0, np.sqrt(cells) / areas, np.nan)
    bands = pd.DataFrame({
        "sample_id": objects.sample_id, "structure": objects.name,
        "band": band_labels(list(edges)),
        "lo_um": np.r_[np.nan, edges[:-1], last], "hi_um": np.r_[0.0, edges[1:], np.inf],
        "area_mm2": areas, "n_cells": cells, "density_per_mm2": density, "density_se": se,
        "relative_density": density / overall,
    })  # fmt: skip

    # Smooth curve: the same kernel over cells and area, so their ratio is a density.
    cells_fine = np.histogram(outside, fine)[0]
    cells_smooth = smooth_counts(cells_fine, bw)
    area_smooth = smooth_counts(area_fine, bw)
    with np.errstate(invalid="ignore", divide="ignore"):
        curve_density = cells_smooth / area_smooth
    # The estimate at d rests on the tissue under the kernel, about sqrt(2 pi) sigma µm wide:
    # leave it out where that tissue would hold too few cells at the overall density.
    under_kernel_mm2 = area_smooth / KDE_STEP_UM * np.sqrt(2 * np.pi) * bw
    curve_density[under_kernel_mm2 * overall < MIN_EXPECTED_CELLS] = np.nan
    centers = fine[:-1] + KDE_STEP_UM / 2
    keep = centers <= last
    curve = pd.DataFrame({
        "sample_id": objects.sample_id, "structure": objects.name,
        "distance_um": centers[keep], "density_per_mm2": curve_density[keep],
        "relative_density": curve_density[keep] / overall,
    })  # fmt: skip
    return DensityResult(bands, curve, curve_end(curve), len(cdist),
                         int((outside < edges[0]).sum()))  # fmt: skip


def curve_end(curve: pd.DataFrame) -> float | None:
    """Find where the smooth density estimate stops (see :class:`DensityResult`).

    Parameters
    ----------
    curve
        The curve table, ``distance_um`` increasing, ``density_per_mm2`` NaN where missing.

    Returns
    -------
    float or None
        The distance (µm) of the last estimate of the first unbroken stretch, None when the
        curve has no gap after it starts, NaN when it is missing everywhere.
    """
    finite = np.isfinite(curve["density_per_mm2"].to_numpy(float))
    if not finite.any():
        return float("nan")
    start = int(np.argmax(finite))
    gaps = np.flatnonzero(~finite[start:])
    if not len(gaps):
        return None
    return float(curve["distance_um"].iloc[start + gaps[0] - 1])


@dataclass
class GalleryItem:
    """One structure in a gallery.

    Parameters
    ----------
    group
        Gallery name, for example ``"largest kept"`` or ``"removed: too large"``.
    structure_id
        The structure's ID.
    geometry
        Its outline in µm.
    window_um
        Crop (x0, y0, x1, y1) in µm of the reference frame.
    caption
        Short text under the crop (area, and the reason for removed objects).
    """

    group: str
    structure_id: str
    geometry: object
    window_um: tuple[float, float, float, float]
    caption: str


def crop_window(geometry: object) -> tuple[float, float, float, float]:
    """Return a square crop around a structure, :data:`GALLERY_CONTEXT` times its size.

    Parameters
    ----------
    geometry
        The structure's outline in µm.

    Returns
    -------
    tuple of float
        (x0, y0, x1, y1) in µm, centered on the outline's bounding box.
    """
    x0, y0, x1, y1 = geometry.bounds
    side = max(GALLERY_MIN_UM, GALLERY_CONTEXT * max(x1 - x0, y1 - y0))
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    return (cx - side / 2, cy - side / 2, cx + side / 2, cy + side / 2)


def gallery_items(objects: StructureObjects, seed: int) -> list[GalleryItem]:
    """Choose the structures shown at full resolution in the report.

    Groups: the largest kept, kept ones at random (not among the largest), vessel-like
    ones (largest first) and, per removal reason, the largest removed ones not shown for
    an earlier reason.

    Parameters
    ----------
    objects
        The structures of one sample and name.
    seed
        Seed for the random choice, so reruns show the same structures.

    Returns
    -------
    list of GalleryItem
        In group order.
    """
    table = objects.table
    if table.empty:
        return []
    kept = table[table["kept"].astype(bool) & table["label"].isin(list(objects.outlines))]
    items: list[GalleryItem] = []

    # Every outline anzu has, whatever the object's role.
    every = {**objects.removed_outlines, **objects.censoring_outlines, **objects.outlines}
    roles = table.set_index("label")["role"] if "role" in table else None

    def add(group: str, rows: pd.DataFrame, outlines: dict, reason: str | None = None) -> None:
        for row in rows.itertuples():
            geometry = outlines.get(int(row.label))
            if geometry is None:
                continue
            caption = f"{row.structure_id.split(':', 1)[1]}, {row.area_um2:.0f} µm²"
            if roles is not None and roles.get(int(row.label)) == "censoring":
                caption += ", censors"
            if reason is not None and row.decision != reason:
                # The other reasons on a second line, so the caption stays as narrow as
                # the crop.
                others = [r.strip() for r in row.decision.split(";") if r.strip() != reason]
                caption += "\nalso: " + ", ".join(r.replace("_", " ") for r in others)
            items.append(GalleryItem(group, row.structure_id, geometry, crop_window(geometry),
                                     caption))  # fmt: skip

    largest = kept.nlargest(GALLERY_KEPT, "area_um2")
    add("largest kept", largest, objects.outlines)
    rest = kept[~kept["label"].isin(largest["label"])]
    if len(rest):
        rng = np.random.default_rng(seed)
        chosen = rng.choice(len(rest), size=min(GALLERY_KEPT, len(rest)), replace=False)
        add("random kept", rest.iloc[np.sort(chosen)], objects.outlines)
    if "vessel_like" in table:
        # Vessel-like objects that no other flag left out, whatever vessel_like made of
        # them (kept, censoring or removed); the caption says which.
        vessels = table[table["vessel_like"].fillna(False).astype(bool)
                        & table["decision"].isin(["kept", "vessel_like"])]  # fmt: skip
        add("vessel-like", vessels.nlargest(GALLERY_KEPT, "area_um2"), every)
    # Removed objects: the same picks whose outlines stage 2 traced, each object once.
    by_label = table.set_index("label", drop=False)
    for reason, labels in removed_picks(table, GALLERY_REMOVED):
        add(f"removed: {reason.replace('_', ' ')}", by_label.loc[labels], every, reason)
    return items
