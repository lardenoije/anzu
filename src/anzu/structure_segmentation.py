"""Structures, stage 2: segmenting structures in the stained region.

The stained region of stage 1 says where a structure's channel was acquired. Within it,
structures are segmented at about 0.85 µm per pixel (``seg_um``):

1. Background: a median over ``background_um`` (100 µm), estimated at about 7 µm per
   pixel and interpolated back, is subtracted. It removes slow changes in tissue
   autofluorescence but not objects narrower than about half that width.
2. Smoothing: Gaussian, sigma ``smooth_um`` (1 µm).
3. Threshold: triangle (default), Otsu, median plus k times the MAD, or a
   number, set per sample on all of its stained-tissue pixels.
4. Clean-up: closing over ``close_um`` joins fragments of one structure; holes below
   ``hole_fill_um2`` are filled, so vessel lumens stay open; objects are labeled with
   8-connectivity.
5. Flags, recorded per object: too small, too close to the tissue edge, too large, too
   elongated, and vessel-like (large holes). ``flag_actions`` says what each flag does; by
   default only the first two leave objects out, since they are artifacts in any stain.
6. Outlines: marching squares on the object's pixels, converted to polygons in µm.
7. Sensitivity: the count and area of kept structures for every threshold rule and for the
   chosen threshold times 0.5, 0.75, 1.5 and 2.

Grids: the segmentation grid has square pixels of a whole number of reference pixels, like
the mask grid of stage 1 (:class:`anzu.structures.MaskGrid`). Pixel (row i, column j)
covers [j, j + 1) × [i, i + 1) times its pixel size in µm of the reference frame (origin
top left, x right, y down), so its center is at ((j + 0.5) × p, (i + 0.5) × p) µm.

Memory: float images of a whole section at this resolution are large (about 200 MB for a
mouse hemisphere), so they are computed in overlapping tiles and kept in temporary files on
disk (numpy memory maps). Only boolean and label images of a whole section are held in
memory.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from functools import reduce
from pathlib import Path

import numpy as np
import pandas as pd
import shapely
import tifffile
from scipy import ndimage
from shapely.geometry import LinearRing, MultiPolygon, Polygon, box, mapping, shape
from shapely.geometry.base import BaseGeometry
from shapely.validation import make_valid
from skimage.draw import polygon as draw_polygon
from skimage.filters import threshold_otsu
from skimage.measure import find_contours, regionprops
from skimage.morphology import closing, disk, remove_small_holes

from anzu.config import STRUCTURE_FLAGS, StructureSettings
from anzu.io.images import TiledImage
from anzu.structure_curation import Curation, assign_roles, flag_role, read_features, split_outlines
from anzu.structures import MaskGrid, StructureMasks

#: The filters' flags, in the order they are checked and listed (vessel-like is the fifth
#: flag, :data:`anzu.config.STRUCTURE_FLAGS`).
FILTER_REASONS: tuple[str, ...] = STRUCTURE_FLAGS[:4]

#: The chosen threshold is multiplied by these for the sensitivity table.
SENSITIVITY_FACTORS: tuple[float, ...] = (0.5, 0.75, 1.5, 2.0)

#: k of the "median plus k times the MAD" candidates in the threshold table.
MAD_KS: tuple[float, ...] = (3.0, 5.0, 8.0, 12.0)

#: Tile side in segmentation pixels for the tiled passes.
TILE_PX: int = 2048

#: Removed objects shown per removal reason in the report's galleries (the largest ones).
#: Their outlines are traced before their labels are cleared.
GALLERY_REMOVED: int = 4

#: Reads a window (y0, y1, x0, x1, end exclusive) of the structure channel on the
#: segmentation grid, 0 where the image has no data.
WindowReader = Callable[[int, int, int, int], np.ndarray]


# ---- Grids and tiles ----------------------------------------------------------------------


def resample_mask(mask: np.ndarray, source: MaskGrid, target: MaskGrid) -> np.ndarray:
    """Resample a mask from one grid onto another, by nearest pixel center.

    A target pixel takes the value of the source pixel that contains its center. Both grids
    are whole multiples of the reference pixel, so the lookup is exact integer arithmetic:
    the center of target pixel j lies at (j + 0.5) × target factor reference pixels.

    Parameters
    ----------
    mask
        Boolean mask on ``source``.
    source, target
        The grids.

    Returns
    -------
    numpy.ndarray
        Boolean mask of ``target.shape``.
    """

    def index(n_target: int, n_source: int) -> np.ndarray:
        # Doubled to stay in integers: center = (2j + 1) × factor / 2 reference pixels.
        centers = (2 * np.arange(n_target) + 1) * target.factor
        return np.minimum(centers // (2 * source.factor), n_source - 1)

    rows = index(target.shape[0], mask.shape[0])
    cols = index(target.shape[1], mask.shape[1])
    return mask[rows][:, cols]


def _tiles(shape: tuple[int, int], tile_px: int = TILE_PX) -> Iterator[tuple[int, int, int, int]]:
    """Yield the tiles of an image as (y0, y1, x0, x1), end exclusive.

    Parameters
    ----------
    shape
        (height, width) in pixels.
    tile_px
        Tile side in pixels.

    Yields
    ------
    tuple of int
        One tile.
    """
    h, w = shape
    for y0 in range(0, h, tile_px):
        for x0 in range(0, w, tile_px):
            yield y0, min(y0 + tile_px, h), x0, min(x0 + tile_px, w)


def _below(um2: float, pixel_um: float) -> int:
    """Largest whole number of pixels whose area is below ``um2``.

    ``skimage``'s ``max_size`` removes holes and objects of at most this many pixels, so
    ``max_size=_below(a)`` removes exactly those with an area below ``a``.

    Parameters
    ----------
    um2
        Area in µm².
    pixel_um
        Pixel size in µm.

    Returns
    -------
    int
        Number of pixels (0 or more).
    """
    return max(0, int(np.ceil(um2 / pixel_um**2)) - 1)


# ---- Background correction ----------------------------------------------------------------


def tissue_background(coarse: np.ndarray, stained: np.ndarray, pixel_um: float,
                      window_um: float) -> np.ndarray:  # fmt: skip
    """Estimate the slowly changing background of a channel within the stained region.

    Pixels outside the stained region are set to the region's median first, so the slide
    and unacquired tissue do not pull the background down along the region's edge.

    Parameters
    ----------
    coarse
        The channel on a coarse grid (about 7 µm per pixel).
    stained
        Stained region on the same grid.
    pixel_um
        Coarse pixel size in µm.
    window_um
        Width of the median filter in µm (0 for no background: all zeros).

    Returns
    -------
    numpy.ndarray
        Float32 background on the coarse grid.
    """
    if window_um <= 0:
        return np.zeros(coarse.shape, np.float32)
    fill = float(np.median(coarse[stained])) if stained.any() else 0.0
    filled = np.where(stained, coarse, fill).astype(np.float32)
    size = round(window_um / pixel_um) | 1  # odd, so the window is centered
    return ndimage.median_filter(filled, size=size)


def _interpolate_axis(values: np.ndarray, positions: np.ndarray, axis: int) -> np.ndarray:
    """Linear interpolation along one axis at fractional indices (clamped at the ends).

    Parameters
    ----------
    values
        2D array.
    positions
        Fractional indices along ``axis`` (pixel centers at whole numbers).
    axis
        0 for rows, 1 for columns.

    Returns
    -------
    numpy.ndarray
        Values at the positions.
    """
    n = values.shape[axis]
    positions = np.clip(positions, 0, n - 1)
    i0 = np.minimum(np.floor(positions).astype(int), max(n - 2, 0))
    i1 = np.minimum(i0 + 1, n - 1)
    weight = (positions - i0).astype(np.float32)
    a, b = np.take(values, i0, axis=axis), np.take(values, i1, axis=axis)
    if axis == 0:
        weight = weight[:, None]
    return a * (1 - weight) + b * weight


def background_window(background: np.ndarray, coarse: MaskGrid, grid: MaskGrid, y0: int,
                      y1: int, x0: int, x1: int) -> np.ndarray:  # fmt: skip
    """Interpolate the coarse background onto a window of the segmentation grid.

    Bilinear, with pixel centers aligned: the center of segmentation pixel j lies at
    (j + 0.5) × ``grid.factor`` reference pixels, which is coarse index
    (j + 0.5) × ``grid.factor`` / ``coarse.factor`` - 0.5.

    Parameters
    ----------
    background
        Background on the coarse grid.
    coarse, grid
        The coarse and the segmentation grid.
    y0, y1, x0, x1
        Window in segmentation pixels.

    Returns
    -------
    numpy.ndarray
        Float32 background of the window.
    """
    ratio = grid.factor / coarse.factor
    rows = (np.arange(y0, y1) + 0.5) * ratio - 0.5
    cols = (np.arange(x0, x1) + 0.5) * ratio - 0.5
    by_rows = _interpolate_axis(background, rows, 0)
    return _interpolate_axis(by_rows, cols, 1).astype(np.float32)


def corrected_stain(read_window: WindowReader, grid: MaskGrid, background: np.ndarray,
                    coarse: MaskGrid, smooth_um: float, path: Path,
                    tile_px: int = TILE_PX) -> np.ndarray:  # fmt: skip
    """Compute the background-corrected, smoothed channel on the segmentation grid.

    Tile by tile with a margin of four smoothing sigmas, so the result equals smoothing the
    whole image at once (the margin is clipped at the image edge, where the Gaussian
    reflects as it would on the whole image). The result is written to a memory-mapped
    ``.npy`` file.

    Parameters
    ----------
    read_window
        Reads a window of the channel on the segmentation grid.
    grid
        The segmentation grid.
    background
        Background on the coarse grid (:func:`tissue_background`).
    coarse
        The coarse grid.
    smooth_um
        Gaussian sigma in µm (0 for none).
    path
        File for the memory map (``.npy``).
    tile_px
        Tile side in segmentation pixels.

    Returns
    -------
    numpy.ndarray
        Memory-mapped float32 array of ``grid.shape``.
    """
    out = np.lib.format.open_memmap(path, mode="w+", dtype=np.float32, shape=grid.shape)
    sigma = smooth_um / grid.pixel_um
    # scipy's Gaussian reaches int(4 sigma + 0.5) pixels; one more for safety.
    halo = int(4 * sigma + 0.5) + 1 if sigma > 0 else 0
    h, w = grid.shape
    for y0, y1, x0, x1 in _tiles(grid.shape, tile_px):
        wy0, wy1, wx0, wx1 = (
            max(0, y0 - halo),
            min(h, y1 + halo),
            max(0, x0 - halo),
            min(w, x1 + halo),
        )
        data = read_window(wy0, wy1, wx0, wx1).astype(np.float32)
        data -= background_window(background, coarse, grid, wy0, wy1, wx0, wx1)
        if sigma > 0:
            data = ndimage.gaussian_filter(data, sigma)
        out[y0:y1, x0:x1] = data[y0 - wy0 : y1 - wy0, x0 - wx0 : x1 - wx0]
    out.flush()
    return out


def tissue_edge_distance(tissue: np.ndarray, pixel_um: float, cap_um: float, path: Path,
                         tile_px: int = TILE_PX) -> np.ndarray:  # fmt: skip
    """Distance (µm) from each pixel to the nearest pixel that is not tissue, capped.

    Euclidean, between pixel centers, so a tissue pixel next to the edge is one pixel away
    and pixels outside the tissue are 0. Outside the image counts as not tissue: tissue cut
    by the image border has an edge there. Computed tile by tile with a margin of the cap,
    so distances up to the cap are exact; larger ones are recorded as the cap.

    Parameters
    ----------
    tissue
        Tissue mask on the segmentation grid.
    pixel_um
        Pixel size in µm.
    cap_um
        Largest distance computed, in µm.
    path
        File for the memory map (``.npy``).
    tile_px
        Tile side in pixels.

    Returns
    -------
    numpy.ndarray
        Memory-mapped float32 array of ``tissue.shape``.
    """
    return capped_distance(tissue, pixel_um, cap_um, path, outside=False, tile_px=tile_px)


def capped_distance(mask: np.ndarray, pixel_um: float, cap_um: float, path: Path,
                    outside: bool, tile_px: int = TILE_PX) -> np.ndarray:  # fmt: skip
    """Distance (µm) from each True pixel to the nearest False pixel, capped, tile by tile.

    Euclidean, between pixel centers; False pixels are 0. ``outside`` is the value given to
    pixels beyond the image: False when the image border should count as an edge (tissue
    cut by the border), True when nothing lies beyond it (no structures outside the
    image). Each tile is computed with a margin of the cap, so distances up to the cap are
    exact; larger ones are recorded as the cap.

    Parameters
    ----------
    mask
        Boolean image.
    pixel_um
        Pixel size in µm.
    cap_um
        Largest distance computed, in µm.
    path
        File for the memory map (``.npy``).
    outside
        Value of the pixels beyond the image.
    tile_px
        Tile side in pixels.

    Returns
    -------
    numpy.ndarray
        Memory-mapped float32 array of ``mask.shape``.
    """
    out = np.lib.format.open_memmap(path, mode="w+", dtype=np.float32, shape=mask.shape)
    halo = int(np.ceil(cap_um / pixel_um)) + 1
    h, w = mask.shape
    for y0, y1, x0, x1 in _tiles(mask.shape, tile_px):
        crop = mask[max(0, y0 - halo) : y1 + halo, max(0, x0 - halo) : x1 + halo]
        # Pad with the outside value where the margin runs past the image.
        top, left = max(0, halo - y0), max(0, halo - x0)
        bottom, right = max(0, y1 + halo - h), max(0, x1 + halo - w)
        crop = np.pad(crop, ((top, bottom), (left, right)), constant_values=outside)
        if crop.all():
            out[y0:y1, x0:x1] = cap_um
            continue
        dist = ndimage.distance_transform_edt(crop) * pixel_um
        out[y0:y1, x0:x1] = np.minimum(dist[halo : halo + y1 - y0, halo : halo + x1 - x0], cap_um)
    out.flush()
    return out


# ---- Threshold ----------------------------------------------------------------------------


#: Reads the stained values tile by tile: each call returns a new iterator of 1D arrays.
Chunks = Callable[[], Iterator[np.ndarray]]


def stained_chunks(values: np.ndarray, mask: np.ndarray, tile_px: int = TILE_PX) -> Chunks:
    """Return a function that yields the values within a mask, one tile at a time.

    The thresholds use every stained pixel, not a sample, so they are the same on every
    run; reading tile by tile keeps memory bounded for a memory-mapped image.

    Parameters
    ----------
    values
        Image (may be memory-mapped).
    mask
        Pixels to read.
    tile_px
        Tile side in pixels.

    Returns
    -------
    Callable
        Each call starts a new pass over the tiles.
    """

    def chunks() -> Iterator[np.ndarray]:
        for y0, y1, x0, x1 in _tiles(mask.shape, tile_px):
            inside = mask[y0:y1, x0:x1]
            if inside.any():
                yield np.asarray(values[y0:y1, x0:x1])[inside]

    return chunks


def _bin_index(v: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Return the bin of each value.

    Bin i holds edges[i] <= v < edges[i + 1]; the last bin also holds its right edge, as in
    ``numpy.histogram``.

    Parameters
    ----------
    v
        Values within [edges[0], edges[-1]].
    edges
        Increasing bin edges.

    Returns
    -------
    numpy.ndarray
        Bin indices.
    """
    return np.clip(np.searchsorted(edges, v, side="right") - 1, 0, len(edges) - 2)


def _histogram(chunks: Chunks, edges: np.ndarray) -> np.ndarray:
    """Count values per bin over all tiles.

    Parameters
    ----------
    chunks
        From :func:`stained_chunks` (or derived from it).
    edges
        Bin edges.

    Returns
    -------
    numpy.ndarray
        Counts per bin.
    """
    counts = np.zeros(len(edges) - 1, np.int64)
    for v in chunks():
        counts += np.bincount(_bin_index(v, edges), minlength=len(counts))
    return counts


def _skimage_edges(lo: float, hi: float, nbins: int) -> np.ndarray:
    """Bin edges as ``skimage.exposure.histogram`` makes them for float32 values.

    skimage spreads ``nbins`` equal bins between the smallest and largest value, through
    ``numpy.histogram_bin_edges`` (in float32 for float32 values). Making the same edges
    gives the same histogram, so the thresholds equal skimage's on the whole data.

    Parameters
    ----------
    lo, hi
        Smallest and largest value.
    nbins
        Number of bins.

    Returns
    -------
    numpy.ndarray
        The edges.
    """
    ends = np.array([lo, hi], np.float32)
    return np.histogram_bin_edges(ends, bins=nbins, range=(ends[0], ends[1]))


def triangle_from_histogram(counts: np.ndarray, centers: np.ndarray) -> float:
    """Triangle threshold of a histogram.

    The algorithm of ``skimage.filters.threshold_triangle`` (Zack et al. 1977, as in
    ImageJ), applied to a histogram built tile by tile, because skimage's function only
    accepts the values themselves. The line from the histogram's peak to the end of its
    longer tail; the threshold is the bin farthest below that line.

    Parameters
    ----------
    counts
        Counts per bin.
    centers
        Bin centers.

    Returns
    -------
    float
        The threshold (a bin center).
    """
    hist = counts.astype(np.float64)
    nbins = len(hist)
    peak = int(np.argmax(hist))
    peak_height = hist[peak]
    low, high = np.flatnonzero(hist)[[0, -1]]
    if low == high:
        return float(centers[low])  # one value
    flip = peak - low < high - peak  # the right tail is the longer one: work on it
    if flip:
        hist = hist[::-1]
        low = nbins - high - 1
        peak = nbins - peak - 1
    width = peak - low
    x = np.arange(width)
    y = hist[x + low]
    norm = np.sqrt(peak_height**2 + width**2)
    level = int(np.argmax(peak_height / norm * x - width / norm * y)) + low
    if flip:
        level = nbins - level - 1
    return float(centers[level])


def _order_statistics(chunks: Chunks, ranks: list[int], lo: float, hi: float,
                      nbins: int = 65536) -> list[float]:  # fmt: skip
    """Exact values at given ranks (0 = smallest) of all values, in two passes.

    The first pass counts values in fine bins and finds the bin of each rank; the second
    keeps only the values in those bins, which are few, and sorts them.

    Parameters
    ----------
    chunks
        The values, tile by tile.
    ranks
        Ranks wanted.
    lo, hi
        Smallest and largest value.
    nbins
        Number of bins of the first pass.

    Returns
    -------
    list of float
        The value at each rank.
    """
    edges = np.linspace(lo, hi, nbins + 1)
    cumulative = np.cumsum(_histogram(chunks, edges))
    bins = [int(np.searchsorted(cumulative, r, side="right")) for r in ranks]
    wanted = sorted(set(bins))
    kept: dict[int, list[np.ndarray]] = {b: [] for b in wanted}
    for v in chunks():
        idx = _bin_index(v, edges)
        for b in wanted:
            kept[b].append(v[idx == b])
    out = []
    for r, b in zip(ranks, bins, strict=True):
        before = int(cumulative[b - 1]) if b > 0 else 0
        out.append(float(np.sort(np.concatenate(kept[b]))[r - before]))
    return out


def _median(chunks: Chunks, n: int, lo: float, hi: float) -> float:
    """Exact median of all values (the mean of the middle two for an even count).

    Parameters
    ----------
    chunks
        The values, tile by tile.
    n
        Number of values.
    lo, hi
        Smallest and largest value.

    Returns
    -------
    float
        The median.
    """
    if lo == hi:
        return float(lo)
    ranks = [(n - 1) // 2, n // 2]
    a, b = _order_statistics(chunks, ranks, lo, hi)
    return (a + b) / 2


def mad_rule(k: float) -> str:
    """Name of the "median plus k times the MAD" rule, as in the threshold table.

    Parameters
    ----------
    k
        The multiple.

    Returns
    -------
    str
        For example ``"mad_5"``.
    """
    return f"mad_{k:g}"


@dataclass
class Thresholds:
    """Candidate thresholds of one sample and structure name, from all stained pixels.

    Parameters
    ----------
    candidates
        Threshold by rule name.
    n
        Number of stained pixels.
    histogram
        The histogram the triangle rule uses (1024 bins between the lowest and highest
        value): columns ``bin_start``, ``bin_end`` and ``count``. Shown in the report.
    """

    candidates: dict[str, float]
    n: int
    histogram: pd.DataFrame = field(default_factory=pd.DataFrame)

    def fraction_above(self, chunks: Chunks, thresholds: list[float]) -> list[float]:
        """Fraction of the stained pixels above each threshold (one more pass).

        Parameters
        ----------
        chunks
            The stained values, tile by tile.
        thresholds
            Thresholds.

        Returns
        -------
        list of float
            One fraction per threshold.
        """
        t = np.asarray(thresholds, np.float64)
        above = np.zeros(len(t), np.int64)
        for v in chunks():
            # Values above t are those after its insertion point in the sorted values.
            above += v.size - np.searchsorted(np.sort(v), t, side="right")
        return list(above / self.n)


def candidate_thresholds(chunks: Chunks, mad_k: float = 5.0) -> Thresholds | None:
    """Compute the candidate thresholds on every stained pixel, tile by tile.

    Otsu (256 bins) and triangle (1024 bins, for a finer split of the long tail) on
    histograms equal to skimage's on the whole data, and the median plus k times the MAD
    (scaled by 1.4826, so it estimates the standard deviation of normal noise) for every k
    of :data:`MAD_KS` and ``mad_k``, with the exact median and MAD. No pixel is sampled, so
    the same image always gives the same thresholds.

    Parameters
    ----------
    chunks
        The background-corrected, smoothed values of the stained tissue, tile by tile
        (:func:`stained_chunks`).
    mad_k
        k of the configured rule ``mad``.

    Returns
    -------
    Thresholds or None
        The thresholds, or None when there are no values or they are all equal.
    """
    n, lo, hi = 0, np.inf, -np.inf
    for v in chunks():
        n += v.size
        lo, hi = min(lo, float(v.min())), max(hi, float(v.max()))
    if n == 0 or lo == hi:
        return None
    out = {}
    histogram = pd.DataFrame()
    for rule, nbins in (("triangle", 1024), ("otsu", 256)):
        edges = _skimage_edges(lo, hi, nbins)
        counts = _histogram(chunks, edges)
        centers = (edges[:-1] + edges[1:]) / 2
        if rule == "triangle":
            out[rule] = triangle_from_histogram(counts, centers)
            histogram = pd.DataFrame({"bin_start": edges[:-1].astype(float),
                                      "bin_end": edges[1:].astype(float),
                                      "count": counts.astype(np.int64)})  # fmt: skip
        else:
            out[rule] = float(threshold_otsu(hist=(counts, centers)))
    median = _median(chunks, n, lo, hi)

    def deviations() -> Iterator[np.ndarray]:
        for v in chunks():
            yield np.abs(v - np.float32(median))

    spread = max(hi - median, median - lo)
    mad = _median(deviations, n, 0.0, float(np.float32(spread)) * (1 + 1e-6)) * 1.4826
    for k in sorted({*MAD_KS, mad_k}):
        out[mad_rule(k)] = median + k * mad
    return Thresholds(out, n, histogram)


def choose_threshold(
    candidates: dict[str, float], settings: StructureSettings
) -> tuple[str, float]:
    """Pick the threshold the settings ask for.

    Parameters
    ----------
    candidates
        From :func:`candidate_thresholds`.
    settings
        ``threshold`` and ``mad_k``.

    Returns
    -------
    tuple
        Rule name (``"fixed"`` for a number) and threshold.
    """
    rule = settings.threshold
    if not isinstance(rule, str):
        return "fixed", float(rule)
    name = mad_rule(settings.mad_k) if rule == "mad" else rule
    return name, candidates[name]


# ---- Segmentation -------------------------------------------------------------------------


def segment(
    values: np.ndarray,
    stained: np.ndarray,
    threshold: float,
    pixel_um: float,
    settings: StructureSettings,
    tile_px: int = TILE_PX,
) -> tuple[np.ndarray, int]:
    """Threshold, clean and label structures in the stained region.

    The closing joins fragments of one structure; applying the stained region again after
    it keeps objects from growing past the region's edge. Only holes below
    ``hole_fill_um2`` are filled, so vessel lumens stay open and vessel walls show up as
    rings (flagged as vessel-like). Labels use 8-connectivity and are numbered in raster
    order (top to bottom, then left to right, by each object's first pixel).

    Parameters
    ----------
    values
        Background-corrected, smoothed channel on the segmentation grid (may be
        memory-mapped).
    stained
        Stained region on the same grid.
    threshold
        Pixels above it count as structure.
    pixel_um
        Pixel size in µm.
    settings
        ``close_um`` and ``hole_fill_um2``.
    tile_px
        Tile side for the threshold pass.

    Returns
    -------
    tuple
        Int32 label image (0 for background) and the number of objects.
    """
    mask = np.zeros(stained.shape, bool)
    for y0, y1, x0, x1 in _tiles(stained.shape, tile_px):
        mask[y0:y1, x0:x1] = np.asarray(values[y0:y1, x0:x1]) > threshold
    mask &= stained
    radius = round(settings.close_um / pixel_um)
    if radius > 0:
        mask = closing(mask, disk(radius)) & stained
    mask = remove_small_holes(mask, max_size=_below(settings.hole_fill_um2, pixel_um))
    labels = np.zeros(mask.shape, np.int32)
    n = ndimage.label(mask, structure=np.ones((3, 3), int), output=labels)
    return labels, int(n)


@dataclass
class _PerObject:
    """Sums, counts, minima and maxima of an image per label (index = label)."""

    total: np.ndarray
    count: np.ndarray
    minimum: np.ndarray
    maximum: np.ndarray

    @property
    def mean(self) -> np.ndarray:
        """Mean per label (NaN for labels without pixels)."""
        with np.errstate(invalid="ignore", divide="ignore"):
            return self.total / self.count


def per_object(values: np.ndarray, labels: np.ndarray, n: int,
               tile_px: int = TILE_PX) -> _PerObject:  # fmt: skip
    """Reduce an image per object, tile by tile (for memory-mapped images).

    Parameters
    ----------
    values
        Image of the same shape as ``labels``.
    labels
        Label image.
    n
        Largest label.
    tile_px
        Tile side in pixels.

    Returns
    -------
    _PerObject
        Arrays of length ``n + 1`` indexed by label.
    """
    total = np.zeros(n + 1)
    count = np.zeros(n + 1)
    minimum = np.full(n + 1, np.inf)
    maximum = np.full(n + 1, -np.inf)
    for y0, y1, x0, x1 in _tiles(labels.shape, tile_px):
        lab = labels[y0:y1, x0:x1]
        inside = lab > 0
        if not inside.any():
            continue
        idx = lab[inside]
        v = np.asarray(values[y0:y1, x0:x1])[inside].astype(np.float64)
        total += np.bincount(idx, weights=v, minlength=n + 1)
        count += np.bincount(idx, minlength=n + 1)
        np.minimum.at(minimum, idx, v)
        np.maximum.at(maximum, idx, v)
    return _PerObject(total, count, minimum, maximum)


def measure_objects(labels: np.ndarray, n: int, pixel_um: float, edge_um: np.ndarray,
                    settings: StructureSettings, full: bool = True) -> pd.DataFrame:  # fmt: skip
    """Measure the objects of a label image and decide which to keep.

    Columns: ``label``, ``area_um2`` (pixel area), ``edge_um`` (smallest distance of any of
    its pixels to the tissue edge, capped), ``flags`` (every flag joined by ``;``, from
    :data:`anzu.config.STRUCTURE_FLAGS`; empty when none), ``decision`` (the flags whose
    action in ``flag_actions`` is not keep, or ``"kept"``) and ``kept`` (no such flag; for
    the sensitivity table, as ready-made classes and the curation file come later). With
    ``full`` also ``area_filled_um2``, ``hole_fraction``, ``axis_ratio``, ``vessel_like``,
    ``centroid_x_um``, ``centroid_y_um`` (pixel centroid in µm of the reference frame) and
    the bounding box in pixels (``bbox_*``). Without ``full`` (for the sensitivity table),
    shape is measured only where the decision depends on it: for objects that size and edge
    leave in, and only when ``elongated`` or ``vessel_like`` does something.

    Parameters
    ----------
    labels
        Label image on the segmentation grid.
    n
        Largest label.
    pixel_um
        Pixel size in µm.
    edge_um
        Distance to the tissue edge on the same grid (:func:`tissue_edge_distance`).
    settings
        Filter settings.
    full
        Measure every object fully.

    Returns
    -------
    pandas.DataFrame
        One row per object, in label order.
    """
    area_px = np.bincount(labels.ravel(), minlength=n + 1)[1:]
    present = np.flatnonzero(area_px) + 1
    table = pd.DataFrame({"label": present, "area_um2": area_px[present - 1] * pixel_um**2})
    edge = per_object(edge_um, labels, n).minimum
    table["edge_um"] = edge[present]
    small = table["area_um2"] < settings.min_area_um2
    near_edge = table["edge_um"] <= settings.edge_margin_um
    large = table["area_um2"] > settings.max_area_um2
    flags = pd.DataFrame({"below_min_area": small, "tissue_edge": near_edge, "too_large": large})
    # Shape needs regionprops, which is slow for many tiny objects. Measure all objects when
    # full; otherwise only when a shape flag does something, and then only the objects that
    # no other flag leaves out already.
    actions = settings.flag_actions
    if full:
        measure = np.ones(len(table), bool)
    elif any(actions[f] != "keep" for f in ("elongated", "vessel_like")):
        out = [f for f in flags if actions[f] != "keep"]
        measure = ~flags[out].any(axis=1).to_numpy(bool)
    else:
        measure = np.zeros(len(table), bool)
    shape_cols: dict[str, list] = {c: [] for c in ("axis_ratio", "area_filled_um2", "centroid_y_um",
                                                   "centroid_x_um", "bbox_y0", "bbox_x0",
                                                   "bbox_y1", "bbox_x1")}  # fmt: skip
    wanted = set(table["label"][measure])
    by_label = {}
    if wanted:
        for region in regionprops(labels):
            if region.label in wanted:
                minor = max(region.axis_minor_length, 1.0)  # pixels; a 1-pixel line is not 0
                y0, x0, y1, x1 = region.bbox
                cy, cx = region.centroid
                by_label[region.label] = (
                    region.axis_major_length / minor,
                    region.area_filled * pixel_um**2,
                    (cy + 0.5) * pixel_um,
                    (cx + 0.5) * pixel_um,
                    y0, x0, y1, x1,
                )  # fmt: skip
    for label in table["label"]:
        values = by_label.get(label, (np.nan,) * len(shape_cols))
        for column, value in zip(shape_cols, values, strict=True):
            shape_cols[column].append(value)
    for column, values in shape_cols.items():
        table[column] = values
    # Comparisons with NaN (shape not measured) are False: no flag.
    flags["elongated"] = table["axis_ratio"] > settings.max_axis_ratio
    table["hole_fraction"] = 1 - table["area_um2"] / table["area_filled_um2"]
    table["vessel_like"] = table["hole_fraction"] > settings.vessel_hole_fraction
    flags["vessel_like"] = table["vessel_like"]
    # Every flag, whatever action it gets: kept objects keep theirs, so the tables can be
    # filtered on them later.
    table["flags"] = [";".join(f for f in STRUCTURE_FLAGS if row[f])
                      for row in flags.to_dict("records")]  # fmt: skip
    table["decision"] = [flag_role(text, actions)[1] for text in table["flags"]]
    table["kept"] = table["decision"] == "kept"
    return table


# ---- Outlines -----------------------------------------------------------------------------


def _polygonal(geometry: BaseGeometry) -> Polygon | MultiPolygon | None:
    """Keep only the polygonal parts of a geometry (``make_valid`` may add lines or points).

    Parameters
    ----------
    geometry
        A shapely geometry.

    Returns
    -------
    Polygon, MultiPolygon or None
        The polygonal part, or None when there is none.
    """
    parts = [g for g in shapely.get_parts(geometry) if g.geom_type == "Polygon" and not g.is_empty]
    if not parts:
        return None
    merged = shapely.union_all(parts)
    if merged.geom_type in ("Polygon", "MultiPolygon"):
        return merged
    return MultiPolygon([g for g in shapely.get_parts(merged) if g.geom_type == "Polygon"])


def outline(
    labels: np.ndarray, label: int, bbox: tuple[int, int, int, int], pixel_um: float
) -> Polygon | MultiPolygon | None:
    """Trace the outline of one object as a polygon in µm, holes included.

    Marching squares at level 0.5 on the object's mask, with pixel values at pixel centers,
    crosses halfway between a pixel inside and one outside: on the pixel edge. It cuts each
    corner diagonally, so the polygon's area is slightly smaller than the pixel area (by an
    eighth of a pixel per corner; compared as a check).
    Outer boundaries and holes are combined with the even-odd rule (symmetric difference),
    so vessel lumens stay holes. ``fully_connected="high"`` joins pixels that touch only at
    a corner, as the 8-connected labels do.

    Parameters
    ----------
    labels
        Label image on the segmentation grid.
    label
        The object's label.
    bbox
        Its bounding box (y0, x0, y1, x1) in pixels, end exclusive.
    pixel_um
        Pixel size in µm.

    Returns
    -------
    Polygon, MultiPolygon or None
        The outline in µm of the reference frame, or None for an object too small to trace.
    """
    y0, x0, y1, x1 = (int(v) for v in bbox)
    crop = np.pad(labels[y0:y1, x0:x1] == label, 1).astype(np.float32)
    rings = []
    for contour in find_contours(crop, 0.5, fully_connected="high"):
        if len(contour) < 4:
            continue
        # Crop index (row r, column c) -> pixel center in µm: the crop starts one pixel
        # before the bounding box because of the padding.
        ys = (contour[:, 0] + y0 - 1 + 0.5) * pixel_um
        xs = (contour[:, 1] + x0 - 1 + 0.5) * pixel_um
        ring = _polygonal(make_valid(Polygon(np.column_stack([xs, ys]))))
        if ring is not None:
            rings.append(ring)
    if not rings:
        return None
    return _polygonal(make_valid(reduce(lambda a, b: a.symmetric_difference(b), rings)))


# ---- Ready-made outlines ------------------------------------------------------------------


def _ring_pixels(ring: LinearRing, grid: MaskGrid) -> tuple[np.ndarray, np.ndarray]:
    """Return the pixels of a grid whose centers lie inside a ring in µm.

    Parameters
    ----------
    ring
        A shapely LinearRing in µm of the reference frame.
    grid
        The grid.

    Returns
    -------
    tuple of numpy.ndarray
        Rows and columns.
    """
    xs, ys = np.asarray(ring.coords).T
    # µm -> pixel index with centers at whole numbers: index = µm / pixel size - 0.5.
    p = grid.pixel_um
    return draw_polygon(ys / p - 0.5, xs / p - 0.5, shape=grid.shape)


def rasterize_polygons(polygons: list, grid: MaskGrid) -> tuple[np.ndarray, int]:
    """Draw polygons in µm onto the segmentation grid as labels 1, 2, ... in list order.

    A pixel belongs to a polygon when its center lies inside it. Holes are cleared. Where
    polygons overlap, the later one wins.

    Parameters
    ----------
    polygons
        Polygons and MultiPolygons in µm of the reference frame.
    grid
        The segmentation grid.

    Returns
    -------
    tuple
        Int32 label image and the number of polygons.
    """
    labels = np.zeros(grid.shape, np.int32)
    for number, geometry in enumerate(polygons, start=1):
        for part in shapely.get_parts(geometry):
            rr, cc = _ring_pixels(part.exterior, grid)
            labels[rr, cc] = number
            for hole in part.interiors:
                rr, cc = _ring_pixels(hole, grid)
                labels[rr, cc] = np.where(labels[rr, cc] == number, 0, labels[rr, cc])
    return labels, len(polygons)


def read_label_mask(path: Path, grid: MaskGrid, tile_px: int = TILE_PX) -> tuple[np.ndarray, int]:
    """Read a ready-made label or binary mask on the reference grid onto the segmentation grid.

    Level 0 is read tile by tile (pyramid levels of a label image are averages, which mix
    labels) and each segmentation pixel takes the largest label among the reference pixels
    it covers. A binary mask (one value besides 0) is labeled into connected objects with
    8-connectivity; a label mask keeps its labels, so its numbers name the objects.

    Parameters
    ----------
    path
        The mask TIFF, of the reference image's size.
    grid
        The segmentation grid.
    tile_px
        Tile side in segmentation pixels.

    Returns
    -------
    tuple
        Int32 label image and its largest label.
    """
    image = TiledImage(Path(path))
    f = grid.factor
    labels = np.zeros(grid.shape, np.int32)
    values: set[int] = set()
    for y0, y1, x0, x1 in _tiles(grid.shape, tile_px):
        block = image.read(y0 * f, y1 * f, x0 * f, x1 * f, level=0)
        block = block.reshape(y1 - y0, f, x1 - x0, f).max(axis=(1, 3))
        labels[y0:y1, x0:x1] = block
        values.update(np.unique(block).tolist())
    values.discard(0)
    if len(values) <= 1:
        out = np.zeros(grid.shape, np.int32)
        n = ndimage.label(labels > 0, structure=np.ones((3, 3), int), output=out)
        return out, int(n)
    return labels, int(labels.max())


# ---- Per sample and structure name --------------------------------------------------------


@dataclass
class StructureObjects:
    """The structures of one sample and structure name.

    Parameters
    ----------
    sample_id
        Sample ID.
    name
        Structure name.
    grid
        The segmentation grid.
    labels
        Label image of the kept structures (0 elsewhere); a label is the number in the
        structure's ID.
    table
        Every object, kept or removed, with features and decision.
    outlines
        Outlines of the kept structures in µm, by label.
    thresholds
        Candidate thresholds (rule, threshold, used, fraction of stained tissue above); empty
        for ready-made outlines.
    sensitivity
        Count and area of kept structures per threshold; empty for ready-made outlines.
    summary
        Numbers for the regions table and the report.
    histogram
        Histogram of the background-corrected intensity of the stained tissue (the
        triangle rule's bins), with ``sample_id`` and ``structure``; empty for ready-made
        outlines.
    removed_outlines
        Outlines in µm of the largest removed objects of each reason (for the galleries),
        by label.
    censoring_outlines
        Outlines in µm of the censoring objects, by label (see
        :mod:`anzu.structure_curation`).
    censoring_pixels
        The censoring objects' pixels on the segmentation grid (boolean), or None when
        there are none.
    segmentation
        Fingerprint of the segmentation (:func:`anzu.structure_curation.segmentation_id`).
    """

    sample_id: str
    name: str
    grid: MaskGrid
    labels: np.ndarray
    table: pd.DataFrame
    outlines: dict[int, object]
    thresholds: pd.DataFrame = field(default_factory=pd.DataFrame)
    sensitivity: pd.DataFrame = field(default_factory=pd.DataFrame)
    summary: dict = field(default_factory=dict)
    histogram: pd.DataFrame = field(default_factory=pd.DataFrame)
    removed_outlines: dict[int, object] = field(default_factory=dict)
    censoring_outlines: dict[int, object] = field(default_factory=dict)
    censoring_pixels: np.ndarray | None = None
    segmentation: str = ""


def structure_id(sample_id: str, name: str, label: int) -> str:
    """Return the ID of a structure: ``<sample_id>:<name>_<label>``.

    Parameters
    ----------
    sample_id
        Sample ID.
    name
        Structure name.
    label
        The object's label.

    Returns
    -------
    str
        The ID.
    """
    return f"{sample_id}:{name}_{label}"


def _finish(sample_id: str, name: str, grid: MaskGrid, labels: np.ndarray, table: pd.DataFrame,
            stained_px: int, tissue: np.ndarray, outlines: dict | None = None,
            settings: StructureSettings | None = None, curation: Curation | None = None,
            preset: dict[int, str] | None = None,
            cell_xy: np.ndarray | None = None) -> StructureObjects:  # fmt: skip
    """Add IDs, roles, outlines and the tissue fraction to a measured table, and summarize.

    Parameters
    ----------
    sample_id, name
        Sample ID and structure name.
    grid
        Segmentation grid.
    labels
        Label image of all objects; removed objects are cleared from it here.
    table
        From :func:`measure_objects`.
    stained_px
        Pixels in the stained region (for the kept area as a fraction of it).
    tissue
        Tissue on the segmentation grid.
    outlines
        Ready-made outlines by label; traced from the labels when None.
    settings
        Settings (``flag_actions`` decides the roles); defaults when None.
    curation
        Curation of this sample and name, or None.
    preset
        Role by label from the classes of ready-made outlines, or None.
    cell_xy
        Cell centroids in µm (x, y), to count the cells inside each object; None to skip.

    Returns
    -------
    StructureObjects
        Without thresholds and sensitivity (added by the caller).

    Raises
    ------
    anzu.structure_curation.CurationError
        When the curation file does not fit this segmentation.
    """
    settings = settings or StructureSettings()
    # Ready-made outlines may name labels without pixels (outlines covering no pixel center).
    n = int(max(labels.max(), table["label"].max() if len(table) else 0))
    in_tissue = per_object(tissue, labels, n).mean
    table["tissue_fraction"] = in_tissue[table["label"]]
    if outlines is not None:
        # Pixels exist only inside the image: scale by the part of each outline's area that
        # lies on the image, so an outline reaching past the image counts as partly outside.
        # Outlines wholly on the image get exactly 1: the area ratio can come out a rounding
        # error below 1 and would flag them as partly outside.
        image = box(0, 0, grid.shape[1] * grid.pixel_um, grid.shape[0] * grid.pixel_um)
        on_image = {k: 1.0 if not g.area or g.within(image) else g.intersection(image).area / g.area
                    for k, g in outlines.items()}  # fmt: skip
        table["tissue_fraction"] *= table["label"].map(on_image).fillna(1.0).to_numpy()
    _count_cells(table, labels, tissue, grid, cell_xy)
    # Roles: kept, censoring or removed (filters, settings, ready-made classes, curation).
    table.insert(0, "structure_id", [structure_id(sample_id, name, lb) for lb in table["label"]])
    table.insert(1, "sample_id", sample_id)
    table.insert(2, "structure", name)
    assign_roles(table, settings.flag_actions, curation, preset)
    segmentation = table.attrs["segmentation"]
    kept = table[table["kept"]]
    removed = table["label"][~table["kept"]].to_numpy()
    censoring = table["label"][table["role"] == "censoring"].to_numpy()
    # Censoring objects: their pixels (for the censoring mask) and their outlines (for the
    # maps, the galleries and the file for editing), taken before their labels are cleared.
    censoring_pixels = np.isin(labels, censoring) if len(censoring) else None
    censoring_outlines = {}
    for row in table[table["role"] == "censoring"].itertuples():
        if outlines is not None and int(row.label) in outlines:
            censoring_outlines[int(row.label)] = outlines[int(row.label)]
        elif "bbox_y0" in table and pd.notna(row.bbox_y0):
            bbox = (int(row.bbox_y0), int(row.bbox_x0), int(row.bbox_y1), int(row.bbox_x1))
            geometry = outline(labels, int(row.label), bbox, grid.pixel_um)
            if geometry is not None:
                censoring_outlines[int(row.label)] = geometry
    # The galleries show the largest removed objects of each reason: trace them while their
    # labels are still in the image.
    removed_outlines = {}
    if "bbox_y0" in table:
        for label in largest_removed(table, GALLERY_REMOVED):
            row = table.loc[table["label"] == label].iloc[0]
            bbox = (int(row.bbox_y0), int(row.bbox_x0), int(row.bbox_y1), int(row.bbox_x1))
            geometry = outline(labels, int(label), bbox, grid.pixel_um)
            if geometry is not None:
                removed_outlines[int(label)] = geometry
    if len(removed):
        labels[np.isin(labels, removed)] = 0
    if outlines is None:
        outlines = {}
        for row in kept.itertuples():
            bbox = (row.bbox_y0, row.bbox_x0, row.bbox_y1, row.bbox_x1)
            geometry = outline(labels, row.label, bbox, grid.pixel_um)
            if geometry is not None:
                outlines[row.label] = geometry
    else:
        # Ready-made outlines: only the kept ones are structures.
        outlines = {k: g for k, g in outlines.items() if k in set(kept["label"].astype(int))}
    table["polygon_area_um2"] = [
        outlines[label].area if label in outlines else np.nan for label in table["label"]
    ]
    kept = table[table["kept"]]
    # Polygon area relative to pixel area: marching squares cuts the corners, so polygons
    # are slightly smaller; a large difference points to a tracing error.
    relative = (kept["polygon_area_um2"] / kept["area_um2"] - 1).replace(np.inf, np.nan).dropna()
    summary = {
        "seg_pixel_um": grid.pixel_um,
        "n_objects": len(table),
        "n_kept": int(table["kept"].sum()),
        "kept_mm2": float(table.loc[table["kept"], "area_um2"].sum() / 1e6),
        "kept_fraction_of_stained": (
            float(table.loc[table["kept"], "area_um2"].sum() / (stained_px * grid.pixel_um**2))
            if stained_px
            else None
        ),
        "n_vessel_like": int(table["vessel_like"].fillna(False).astype(bool).sum()),
        "n_censoring": int((table["role"] == "censoring").sum()),
        "n_curated": int((table["curated"] != "").sum()),
        "segmentation": segmentation,
        "n_outside_tissue": int((table["tissue_fraction"] < 1).sum()),
        "polygon_pixel_area_median": float(relative.median()) if len(relative) else None,
        "polygons_valid": bool(all(shapely.is_valid(g) for g in outlines.values())),
    }
    # Objects with each filter flag, whatever its action (vessel-like is counted above).
    for reason in FILTER_REASONS:
        # astype(str): the column of a table without objects has no text type.
        summary[f"n_{reason}"] = int(table["flags"].astype(str).str.contains(reason).sum())
    return StructureObjects(sample_id, name, grid, labels, table, outlines, summary=summary,
                            removed_outlines=removed_outlines,
                            censoring_outlines=censoring_outlines,
                            censoring_pixels=censoring_pixels,
                            segmentation=segmentation)  # fmt: skip


def _count_cells(table: pd.DataFrame, labels: np.ndarray, tissue: np.ndarray, grid: MaskGrid,
                 cell_xy: np.ndarray | None) -> None:  # fmt: skip
    """Count the cell centroids inside each object, and compare with chance.

    Small objects that sit on cells more often than chance may be signal inside cells
    rather than extracellular structures; large plaques push cells aside. Adds
    ``n_cell_centroids`` (cells whose centroid lies in the object) and
    ``cell_centroid_ratio`` (that number over the number expected for the object's area at
    the tissue's cell density; 1 is chance). Missing when no centroids are given.

    Parameters
    ----------
    table
        Object table with ``label`` and ``area_um2``; changed in place.
    labels
        Label image of all objects on the segmentation grid.
    tissue
        Tissue on the segmentation grid.
    grid
        The segmentation grid.
    cell_xy
        Cell centroids in µm (x, y), or None.
    """
    if cell_xy is None or not len(table):
        table["n_cell_centroids"] = np.nan
        table["cell_centroid_ratio"] = np.nan
        return
    # Cells without a usable outline have no centroid.
    cell_xy = cell_xy[np.isfinite(cell_xy).all(axis=1)]
    # The pixel holding each centroid (pixel j covers x from j p to (j + 1) p).
    cols = np.floor(cell_xy[:, 0] / grid.pixel_um).astype(np.int64)
    rows = np.floor(cell_xy[:, 1] / grid.pixel_um).astype(np.int64)
    on = (rows >= 0) & (rows < labels.shape[0]) & (cols >= 0) & (cols < labels.shape[1])
    rows, cols = rows[on], cols[on]
    hit = labels[rows, cols]
    counts = np.bincount(hit[hit > 0], minlength=int(table["label"].max()) + 1)
    table["n_cell_centroids"] = counts[table["label"].to_numpy(int)]
    tissue_um2 = tissue.sum() * grid.pixel_um**2
    density = tissue[rows, cols].sum() / tissue_um2 if tissue_um2 else np.nan
    with np.errstate(invalid="ignore", divide="ignore"):
        table["cell_centroid_ratio"] = table["n_cell_centroids"] / (table["area_um2"] * density)


def removed_picks(table: pd.DataFrame, n: int) -> list[tuple[str, list[int]]]:
    """Pick the largest removed objects of each removal reason, each object once.

    Reasons are taken in :data:`FILTER_REASONS` order. An object removed for several reasons
    is picked for the first of them where it is among the ``n`` largest not yet picked, so a
    later reason shows other objects instead of repeating it (large objects are often both
    too large and elongated).

    Parameters
    ----------
    table
        Object table with ``label``, ``kept``, ``decision`` and ``area_um2``.
    n
        Objects per reason.

    Returns
    -------
    list of (str, list of int)
        Per reason, the labels picked, largest first (an empty list when none are left).
    """
    picked: set[int] = set()
    out: list[tuple[str, list[int]]] = []
    removed = table[~table["kept"].astype(bool)] if len(table) else table
    for reason in FILTER_REASONS:
        if not len(removed):
            out.append((reason, []))
            continue
        rows = removed[removed["decision"].str.contains(reason)]
        rows = rows[~rows["label"].astype(int).isin(picked)]
        labels = [int(k) for k in rows.nlargest(n, "area_um2")["label"]]
        picked.update(labels)
        out.append((reason, labels))
    return out


def largest_removed(table: pd.DataFrame, n: int) -> list[int]:
    """Labels of the removed objects shown in the galleries (see :func:`removed_picks`).

    Parameters
    ----------
    table
        Object table with ``label``, ``kept``, ``decision`` and ``area_um2``.
    n
        Objects per reason.

    Returns
    -------
    list of int
        Labels, by reason in :data:`FILTER_REASONS` order, largest first.
    """
    return [label for _, labels in removed_picks(table, n) for label in labels]


def segment_stain(sample_id: str, name: str, read_window: WindowReader, grid: MaskGrid,
                  coarse_stain: np.ndarray, coarse: MaskGrid, masks: StructureMasks,
                  settings: StructureSettings, workdir: Path, tile_px: int = TILE_PX,
                  curation: Curation | None = None,
                  cell_xy: np.ndarray | None = None) -> StructureObjects:  # fmt: skip
    """Segment one structure name of one sample from its stained channel.

    Parameters
    ----------
    sample_id, name
        Sample ID and structure name.
    read_window
        Reads a window of the channel on the segmentation grid.
    grid
        The segmentation grid.
    coarse_stain
        The channel on the coarse grid (for the background).
    coarse
        The coarse grid.
    masks
        Stage 1 masks (tissue and stained region on the mask grid).
    settings
        The structure name's settings.
    workdir
        Folder for the temporary memory-mapped files (removed by the caller).
    tile_px
        Tile side in segmentation pixels.
    curation
        Curation of this sample and name, or None.
    cell_xy
        Cell centroids in µm (x, y), to count the cells inside each object; None to skip.

    Returns
    -------
    StructureObjects
        The structures, thresholds and sensitivity table.
    """
    tissue = resample_mask(masks.tissue, masks.grid, grid)
    stained = resample_mask(masks.stained, masks.grid, grid)
    background = tissue_background(coarse_stain, resample_mask(masks.stained, masks.grid, coarse),
                                   coarse.pixel_um, settings.background_um)  # fmt: skip
    values = corrected_stain(read_window, grid, background, coarse, settings.smooth_um,
                             workdir / "corrected.npy", tile_px)  # fmt: skip
    cap = max(50.0, 2 * settings.edge_margin_um)
    edge = tissue_edge_distance(tissue, grid.pixel_um, cap, workdir / "edge.npy", tile_px)
    chunks = stained_chunks(values, stained, tile_px)
    found = candidate_thresholds(chunks, settings.mad_k)
    if found is None:
        # No stained tissue, or a flat channel: nothing to threshold.
        labels = np.zeros(grid.shape, np.int32)
        objects = _finish(sample_id, name, grid, labels, _empty_table(), int(stained.sum()),
                          tissue, settings=settings, curation=curation)  # fmt: skip
        objects.summary.update({"threshold_rule": None, "threshold": None})
        return objects
    candidates = found.candidates
    rule, chosen = choose_threshold(candidates, settings)
    thresholds = pd.DataFrame(
        {
            "sample_id": sample_id,
            "structure": name,
            "rule": list(candidates) + ([rule] if rule == "fixed" else []),
            "threshold": list(candidates.values()) + ([chosen] if rule == "fixed" else []),
        }
    )
    thresholds["used"] = thresholds["rule"] == rule
    thresholds["stained_fraction_above"] = found.fraction_above(
        chunks, list(thresholds["threshold"])
    )

    # Sensitivity: every candidate rule, and the chosen threshold times each factor.
    runs = [(r, t) for r, t in zip(thresholds["rule"], thresholds["threshold"], strict=True)]
    runs += [(f"{rule} x{f:g}", chosen * f) for f in SENSITIVITY_FACTORS]
    stained_um2 = stained.sum() * grid.pixel_um**2
    sensitivity = []
    for run_rule, t in runs:
        if run_rule == rule:
            continue  # measured fully below
        lab, n = segment(values, stained, t, grid.pixel_um, settings, tile_px)
        table = measure_objects(lab, n, grid.pixel_um, edge, settings, full=False)
        sensitivity.append(_sensitivity_row(run_rule, t, table, stained_um2))
        del lab

    labels, n = segment(values, stained, chosen, grid.pixel_um, settings, tile_px)
    table = measure_objects(labels, n, grid.pixel_um, edge, settings, full=True)
    intensity = per_object(values, labels, n, tile_px)
    table["intensity_mean"] = intensity.mean[table["label"]]
    table["intensity_max"] = intensity.maximum[table["label"]]
    sensitivity.insert(0, _sensitivity_row(rule, chosen, table, stained_um2))
    sens = pd.DataFrame(sensitivity)
    sens.insert(0, "structure", name)
    sens.insert(0, "sample_id", sample_id)
    objects = _finish(sample_id, name, grid, labels, table, int(stained.sum()), tissue,
                      settings=settings, curation=curation, cell_xy=cell_xy)  # fmt: skip
    objects.thresholds = thresholds
    objects.sensitivity = sens
    histogram = found.histogram.copy()
    histogram.insert(0, "structure", name)
    histogram.insert(0, "sample_id", sample_id)
    objects.histogram = histogram
    objects.summary.update({"threshold_rule": rule, "threshold": chosen})
    return objects


def _empty_table() -> pd.DataFrame:
    """Return an object table without rows, with the columns of :func:`measure_objects`.

    Returns
    -------
    pandas.DataFrame
        The empty table.
    """
    columns = ["label", "area_um2", "edge_um", "axis_ratio", "area_filled_um2", "centroid_y_um",
               "centroid_x_um", "bbox_y0", "bbox_x0", "bbox_y1", "bbox_x1", "hole_fraction",
               "vessel_like", "decision", "kept", "flags"]  # fmt: skip
    table = pd.DataFrame({c: pd.Series(dtype=float) for c in columns})
    table["label"] = table["label"].astype(int)
    table["decision"] = table["decision"].astype(object)
    table["flags"] = table["flags"].astype(object)
    table["kept"] = table["kept"].astype(bool)
    table["vessel_like"] = table["vessel_like"].astype(bool)
    return table


def _sensitivity_row(rule: str, threshold: float, table: pd.DataFrame,
                     stained_um2: float) -> dict:  # fmt: skip
    """Summarize one segmentation for the sensitivity table.

    Parameters
    ----------
    rule
        Threshold rule (or the chosen rule times a factor).
    threshold
        The threshold.
    table
        From :func:`measure_objects`.
    stained_um2
        Area of the stained region in µm².

    Returns
    -------
    dict
        One row.
    """
    kept = table[table["kept"]]
    area = float(kept["area_um2"].sum())
    return {
        "rule": rule,
        "threshold": threshold,
        "n_objects": len(table),
        "n_kept": len(kept),
        "kept_mm2": area / 1e6,
        "kept_fraction_of_stained": area / stained_um2 if stained_um2 else None,
        "median_area_um2": float(kept["area_um2"].median()) if len(kept) else None,
    }


def outline_objects(sample_id: str, name: str, source: str, path: Path, grid: MaskGrid,
                    masks: StructureMasks, settings: StructureSettings, workdir: Path,
                    tile_px: int = TILE_PX, units: str = "um", curation: Curation | None = None,
                    cell_xy: np.ndarray | None = None) -> StructureObjects:  # fmt: skip
    """Read ready-made outlines and measure them like segmented structures.

    anzu does not segment or filter them: someone made them on purpose. The features are
    recorded as for segmented structures, and ``tissue_fraction`` (the fraction of each
    outline's pixels in the tissue) shows outlines that lie partly outside it. In a GeoJSON
    file with classes (as in anzu's file for editing, and as QuPath writes them), features
    of class ``<name>`` (or without a class) are structures, ``<name> censoring`` are
    censoring objects, and other classes are left out. Flags are recorded, but
    ``flag_actions`` does not apply: every outline is kept unless its class or the curation
    file says otherwise.

    Parameters
    ----------
    sample_id, name
        Sample ID and structure name.
    source
        ``"polygons"`` or ``"mask"``.
    path
        The GeoJSON or mask file.
    grid
        The segmentation grid.
    masks
        Stage 1 masks (tissue on the mask grid).
    settings
        Settings (for the vessel-like flag and the edge distance cap).
    workdir
        Folder for the temporary memory-mapped files.
    tile_px
        Tile side in segmentation pixels.
    units
        Units of the GeoJSON coordinates: ``um`` or ``reference_px``.
    curation
        Curation of this sample and name, or None.
    cell_xy
        Cell centroids in µm (x, y), to count the cells inside each object; None to skip.

    Returns
    -------
    StructureObjects
        All outlines kept, except those of class ``<name> censoring`` or curated otherwise.
    """
    tissue = resample_mask(masks.tissue, masks.grid, grid)
    preset = None
    if source == "polygons":
        reference_px_um = grid.pixel_um / grid.factor
        features = read_features(path, units, reference_px_um)
        polygons, preset = split_outlines(features, name)
        labels, n = rasterize_polygons(polygons, grid)
        outlines = {i: g for i, g in enumerate(polygons, start=1)}
    else:
        labels, n = read_label_mask(path, grid, tile_px)
        outlines = None
    cap = max(50.0, 2 * settings.edge_margin_um)
    edge = tissue_edge_distance(tissue, grid.pixel_um, cap, workdir / "edge.npy", tile_px)
    table = measure_objects(labels, n, grid.pixel_um, edge, settings, full=True)
    table["decision"] = "kept"
    table["kept"] = True
    if outlines is not None:
        # Outlines too small to cover a pixel center have no pixels; keep their geometry.
        missing = sorted(set(outlines) - set(table["label"]))
        if missing:
            extra = pd.DataFrame({"label": missing, "area_um2": 0.0, "decision": "kept",
                                  "kept": True, "flags": ""})  # fmt: skip
            table = pd.concat([table, extra], ignore_index=True).sort_values("label")
            table = table.reset_index(drop=True)
    # Ready-made outlines were drawn on purpose: every one is a structure unless its class
    # or the curation file says otherwise. Their flags are kept for filtering later.
    roles = settings.model_copy(update={"flag_actions": dict.fromkeys(STRUCTURE_FLAGS, "keep")})
    objects = _finish(sample_id, name, grid, labels, table, int(tissue.sum()), tissue, outlines,
                      settings=roles, curation=curation, preset=preset,
                      cell_xy=cell_xy)  # fmt: skip
    objects.summary.update({"threshold_rule": None, "threshold": None})
    return objects


# ---- Files --------------------------------------------------------------------------------


def write_labels(path: Path, labels: np.ndarray, pixel_um: float) -> Path:
    """Write a label image of kept structures as an OME-TIFF with its pixel size.

    Pixel (0, 0) is the top-left corner of the reference frame; a label is the number in
    the structure's ID.

    Parameters
    ----------
    path
        Output file (``.ome.tif``).
    labels
        Int32 label image on the segmentation grid.
    pixel_um
        Pixel size in µm.

    Returns
    -------
    Path
        The file written.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    metadata = {
        "axes": "YX",
        "PhysicalSizeX": pixel_um,
        "PhysicalSizeXUnit": "µm",
        "PhysicalSizeY": pixel_um,
        "PhysicalSizeYUnit": "µm",
    }
    tifffile.imwrite(path, labels.astype(np.int32), ome=True, metadata=metadata,
                     compression="zlib", tile=(512, 512), photometric="minisblack")  # fmt: skip
    return path


def read_labels(path: Path) -> tuple[np.ndarray, float]:
    """Read a label image written by :func:`write_labels`.

    Parameters
    ----------
    path
        The label file.

    Returns
    -------
    tuple
        The int32 label image and its pixel size in µm.
    """
    with tifffile.TiffFile(path) as tif:
        labels = tif.series[0].asarray()
        pixels = tifffile.xml2dict(tif.ome_metadata)["OME"]["Image"]["Pixels"]
    return labels.astype(np.int32), float(pixels["PhysicalSizeX"])


def write_geojson(path: Path, objects: list[StructureObjects]) -> Path:
    """Write the kept outlines of one structure name, for all samples, as GeoJSON in µm.

    Each feature has the properties ``structure_id``, ``sample_id``, ``area_um2`` (polygon
    area), ``pixel_area_um2``, ``vessel_like`` and ``intensity_mean`` (mean corrected
    intensity; missing for ready-made outlines). Coordinates are µm of each sample's
    reference frame.

    Parameters
    ----------
    path
        Output file.
    objects
        The samples' structures of one name.

    Returns
    -------
    Path
        The file written.
    """
    features = []
    for obj in objects:
        kept = obj.table[obj.table["kept"]].set_index("label")
        for label, geometry in obj.outlines.items():
            row = kept.loc[label]
            intensity = row.get("intensity_mean", np.nan)
            features.append(
                {
                    "type": "Feature",
                    "geometry": mapping(geometry),
                    "properties": {
                        "structure_id": row["structure_id"],
                        "sample_id": obj.sample_id,
                        "area_um2": round(float(geometry.area), 3),
                        "pixel_area_um2": round(float(row["area_um2"]), 3),
                        "vessel_like": bool(row["vessel_like"])
                        if pd.notna(row["vessel_like"])
                        else None,
                        "intensity_mean": None
                        if pd.isna(intensity)
                        else round(float(intensity), 3),
                    },
                }
            )
    name = objects[0].name if objects else path.stem
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"type": "FeatureCollection", "name": name, "features": features}))
    return path


def read_geojson(path: Path) -> dict[str, object]:
    """Read outlines written by :func:`write_geojson`.

    Parameters
    ----------
    path
        The GeoJSON file.

    Returns
    -------
    dict
        Geometry by structure ID.
    """
    data = json.loads(Path(path).read_text())
    return {f["properties"]["structure_id"]: shape(f["geometry"]) for f in data["features"]}
