"""Structures, stage 3: each cell's distance to the nearest structure.

For every cell with an outline (also cells the QC filters remove) and every structure name
of its sample:

- ``dist_um``: the shortest distance from the cell outline to the outline of the nearest
  kept structure, 0 when they touch or overlap. Computed on the polygons with a
  shapely STRtree.
- ``centroid_dist_um``: from the cell's polygon centroid to the nearest structure outline;
  0 inside a structure. A centroid in the lumen of a vessel-like structure is measured to
  the lumen's wall.
- ``nearest``: the ID of the structure nearest to the cell outline.
- ``nearest_area_um2`` and ``nearest_flags``: that structure's pixel area and its flags
  (``;``-joined, empty when none). With the default settings kept structures carry no
  flags except through curation; with a flag set to keep in ``flag_actions``, the flag lets
  such cells be told apart or left out later.
- ``in_stained_region``: whether the centroid lies in the stained region. Distances are
  computed for every cell but only mean something there: outside it, structures could not
  be found.
- ``censor_dist_um``: from the centroid to the nearest censoring tissue (unstained tissue
  and censoring objects, on the 1.7 µm mask grid, so accurate to about a pixel); 0 inside
  it, infinite when nothing censors. With ``centroid_dist_um`` it allows a stricter
  censoring rule later, for example a margin.
- ``censored``: the censoring tissue is closer to the centroid than the nearest structure
  (``censor_dist_um < centroid_dist_um``), so a structure hidden there could be nearer than
  the one found.

An independent raster route checks the polygon distances. A distance map of the structure
label image (segmentation grid, about 0.85 µm) gives each pixel center's distance to the
nearest structure pixel; half a pixel less is its distance to the structure outline, which
runs along the pixel edges. A cell's raster distance is the smallest value over the pixels
whose centers lie in the cell and the pixels that hold its vertices; the centroid's is
interpolated between the four nearest pixel centers. The two routes differ by up to about
a pixel because the outlines cut pixel corners and cells are sampled at pixel centers; a
larger difference points to a mistake. The map is computed tile by tile up to
``distance_check_um`` (100 µm), so only distances up to that are compared.

Coordinates are µm in the reference frame (origin top left, x right, y down). Pixel (row
i, column j) of a grid with pixel size p covers [j p, (j + 1) p) × [i p, (i + 1) p) µm.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import shapely
from scipy import ndimage
from shapely.strtree import STRtree

from anzu.config import StructureSettings
from anzu.geometry import polygon_centroids
from anzu.ids import make_cell_keys
from anzu.structure_segmentation import (
    TILE_PX,
    StructureObjects,
    _ring_pixels,
    capped_distance,
    structure_id,
)
from anzu.structures import MaskGrid, StructureMasks

#: Per-cell values of each structure name, as named in the distances table. In the cell
#: table of the MuData file they are prefixed with the structure name (``plaques_dist_um``).
DISTANCE_FIELDS: tuple[str, ...] = (
    "dist_um", "centroid_dist_um", "nearest", "nearest_area_um2", "nearest_flags",
    "in_stained_region", "censor_dist_um", "censored",
)  # fmt: skip

#: Columns of ``tables/structure_distances.parquet``, in order.
DISTANCE_COLUMNS: tuple[str, ...] = (
    "cell_key", "sample_id", "cell_id", "structure", *DISTANCE_FIELDS,
    "raster_dist_um", "raster_centroid_dist_um",
)  # fmt: skip

#: The raster check warns when the 99th percentile of the difference between the raster
#: and polygon distances is above this many segmentation pixels.
RASTER_CHECK_PIXELS: float = 2.0


@dataclass
class CellOutlines:
    """The cell outlines of one sample, ready for distance queries.

    Parameters
    ----------
    sample_id
        Sample ID.
    cell_ids
        The cell source's own cell IDs (strings), one per outline.
    geoms
        Cell polygons in µm; empty for degenerate outlines (no area). Invalid polygons are
        repaired with ``make_valid``.
    centroids
        Polygon centroids (x, y) in µm, NaN for degenerate outlines.
    """

    sample_id: str
    cell_ids: np.ndarray
    geoms: np.ndarray
    centroids: np.ndarray


def cell_outlines(sample_id: str, boundaries: object) -> CellOutlines:
    """Prepare the cell outlines of one sample for distance queries.

    Duplicated cell IDs keep their first outline, as in the QC's cell table. Centroids are
    taken from the outlines as read, so they equal the centroids of ``cells.parquet``.

    Parameters
    ----------
    sample_id
        Sample ID.
    boundaries
        Cell outlines (GeoDataFrame indexed by ``cell_id``, µm) from the cell source.

    Returns
    -------
    CellOutlines
        IDs, polygons and centroids.
    """
    ids = boundaries.index.astype(str).to_numpy()
    first = ~pd.Index(ids).duplicated()
    ids = ids[first]
    geoms = np.asarray(boundaries.geometry.to_numpy()[first], dtype=object)
    centroids = polygon_centroids(geoms)
    # Self-intersecting outlines can make distance queries fail; repair them. Empty
    # (degenerate) outlines stay empty.
    bad = ~shapely.is_valid(geoms) & ~shapely.is_empty(geoms)
    if bad.any():
        geoms = geoms.copy()
        geoms[bad] = shapely.make_valid(geoms[bad])
    return CellOutlines(sample_id, ids, geoms, centroids)


def polygon_distances(
    cells: CellOutlines, structures: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Distances from cell outlines and centroids to the nearest structure, on polygons.

    Parameters
    ----------
    cells
        The cell outlines.
    structures
        Structure polygons in µm.

    Returns
    -------
    tuple of numpy.ndarray
        Outline distance (µm, 0 when touching or overlapping), centroid distance (µm, 0
        inside a structure) and the index into ``structures`` of the structure nearest to
        the outline (-1 when unknown). NaN and -1 for degenerate outlines and when there
        are no structures.
    """
    n = len(cells.cell_ids)
    dist = np.full(n, np.nan)
    centroid_dist = np.full(n, np.nan)
    nearest = np.full(n, -1, dtype=np.int64)
    if len(structures) == 0:
        return dist, centroid_dist, nearest
    tree = STRtree(structures)
    usable = np.flatnonzero(~shapely.is_empty(cells.geoms))
    if usable.size:
        # One nearest structure per cell (all_matches=False); when a cell touches several,
        # one of them is named.
        (i, j), d = tree.query_nearest(cells.geoms[usable], return_distance=True,
                                       all_matches=False)  # fmt: skip
        dist[usable[i]] = d
        nearest[usable[i]] = j
    has_centroid = np.flatnonzero(np.isfinite(cells.centroids[:, 0]))
    if has_centroid.size:
        points = shapely.points(cells.centroids[has_centroid])
        (i, _), d = tree.query_nearest(points, return_distance=True, all_matches=False)
        centroid_dist[has_centroid[i]] = d
    return dist, centroid_dist, nearest


def _pixel_of(x_um: np.ndarray, y_um: np.ndarray, pixel_um: float,
              shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:  # fmt: skip
    """Return the pixel that contains each point, and whether it lies on the image.

    Parameters
    ----------
    x_um, y_um
        Point coordinates in µm (NaN allowed).
    pixel_um
        Pixel size of the grid in µm.
    shape
        (height, width) of the grid.

    Returns
    -------
    tuple of numpy.ndarray
        Row and column (clipped to the image) and a boolean "on the image" (False for NaN).
    """
    with np.errstate(invalid="ignore"):
        col = np.floor(np.asarray(x_um) / pixel_um)
        row = np.floor(np.asarray(y_um) / pixel_um)
    on = np.isfinite(col) & np.isfinite(row)
    on &= (row >= 0) & (row < shape[0]) & (col >= 0) & (col < shape[1])
    row = np.clip(np.nan_to_num(row), 0, shape[0] - 1).astype(np.int64)
    col = np.clip(np.nan_to_num(col), 0, shape[1] - 1).astype(np.int64)
    return row, col, on


def in_mask(mask: np.ndarray, pixel_um: float, x_um: np.ndarray, y_um: np.ndarray) -> np.ndarray:
    """Whether each point lies in a mask: the value of the mask pixel that contains it.

    Parameters
    ----------
    mask
        Boolean mask on a grid with ``pixel_um`` pixels from the frame's origin.
    pixel_um
        Pixel size in µm.
    x_um, y_um
        Point coordinates in µm.

    Returns
    -------
    numpy.ndarray
        Boolean, False for points off the image or with NaN coordinates.
    """
    row, col, on = _pixel_of(x_um, y_um, pixel_um, mask.shape)
    return on & mask[row, col]


def mask_distance_map(mask: np.ndarray, pixel_um: float) -> np.ndarray | None:
    """Distance (µm) from each pixel center to the edge of a mask, 0 inside it.

    The distance transform runs between pixel centers; half a pixel less is the distance
    to the edge of the mask, which runs along the pixel edges. Computed on the whole grid
    at once (whole-section distances are needed; about 0.5 GB for a large section at
    1.7 µm).

    Parameters
    ----------
    mask
        Boolean mask.
    pixel_um
        Pixel size in µm.

    Returns
    -------
    numpy.ndarray or None
        Float32 map of ``mask.shape``, or None when the mask is empty.
    """
    if not mask.any():
        return None
    dist = ndimage.distance_transform_edt(~mask).astype(np.float32) * np.float32(pixel_um)
    return np.where(mask, np.float32(0), np.maximum(dist - np.float32(pixel_um / 2), 0))


def distance_to_mask(mask: np.ndarray, pixel_um: float, x_um: np.ndarray,
                     y_um: np.ndarray) -> np.ndarray:  # fmt: skip
    """Distance (µm) from each point to the edge of a mask, 0 inside it.

    Each point takes the value of :func:`mask_distance_map` at the pixel that contains it,
    so the result is accurate to about a pixel. Used on the 1.7 µm mask grid for censoring.

    Parameters
    ----------
    mask
        Boolean mask.
    pixel_um
        Pixel size in µm.
    x_um, y_um
        Point coordinates in µm.

    Returns
    -------
    numpy.ndarray
        Distances in µm; infinite when the mask is empty, NaN for NaN coordinates.
    """
    x_um, y_um = np.asarray(x_um, float), np.asarray(y_um, float)
    dist = mask_distance_map(mask, pixel_um)
    if dist is None:
        return np.full(len(x_um), np.inf)
    row, col, _ = _pixel_of(x_um, y_um, pixel_um, mask.shape)
    out = dist[row, col].astype(float)
    out[~(np.isfinite(x_um) & np.isfinite(y_um))] = np.nan
    return out


def _bilinear(image: np.ndarray, x_um: np.ndarray, y_um: np.ndarray,
              pixel_um: float) -> np.ndarray:  # fmt: skip
    """Interpolate an image between the four pixel centers around each point.

    Pixel (i, j) has its center at ((j + 0.5) p, (i + 0.5) p) µm; points within half a
    pixel of the image border take the border values.

    Parameters
    ----------
    image
        2-D array (may be a memory map).
    x_um, y_um
        Point coordinates in µm, finite.
    pixel_um
        Pixel size p in µm.

    Returns
    -------
    numpy.ndarray
        Interpolated values.
    """
    h, w = image.shape
    fx = np.clip(np.asarray(x_um) / pixel_um - 0.5, 0, w - 1)
    fy = np.clip(np.asarray(y_um) / pixel_um - 0.5, 0, h - 1)
    x0, y0 = np.floor(fx).astype(np.int64), np.floor(fy).astype(np.int64)
    x1, y1 = np.minimum(x0 + 1, w - 1), np.minimum(y0 + 1, h - 1)
    ax, ay = fx - x0, fy - y0
    top = image[y0, x0] * (1 - ax) + image[y0, x1] * ax
    bottom = image[y1, x0] * (1 - ax) + image[y1, x1] * ax
    return top * (1 - ay) + bottom * ay


def raster_distances(
    labels: np.ndarray,
    pixel_um: float,
    cells: CellOutlines,
    polygon_dist: np.ndarray,
    cap_um: float,
    workdir: Path,
    tile_px: int = TILE_PX,
) -> tuple[np.ndarray, np.ndarray]:
    """Distances from cells to the nearest structure on the label image (the raster route).

    Parameters
    ----------
    labels
        Label image of the kept structures on the segmentation grid (0 elsewhere).
    pixel_um
        Pixel size of the segmentation grid in µm.
    cells
        The cell outlines.
    polygon_dist
        The polygon route's outline distances, used to choose which cells to check.
    cap_um
        Largest distance compared, in µm.
    workdir
        Folder for the distance map (a temporary memory map).
    tile_px
        Tile side in pixels.

    Returns
    -------
    tuple of numpy.ndarray
        Outline and centroid distances in µm; NaN beyond ``cap_um``, for degenerate
        outlines and when there are no structures.
    """
    n = len(cells.cell_ids)
    outline = np.full(n, np.nan)
    centroid = np.full(n, np.nan)
    if not labels.any() or n == 0:
        return outline, centroid
    workdir.mkdir(parents=True, exist_ok=True)
    half = pixel_um / 2
    # Distance from each pixel center to the nearest structure pixel center, exact up to the
    # cap plus a pixel (so that the half-pixel correction keeps values up to the cap exact).
    # Nothing lies beyond the image, so outside pixels count as "no structure".
    to_pixel = capped_distance(labels == 0, pixel_um, cap_um + pixel_um,
                               workdir / "structure_distance.npy", outside=True,
                               tile_px=tile_px)  # fmt: skip
    limit = np.float32(cap_um + pixel_um)

    def to_outline(values: np.ndarray) -> np.ndarray:
        """Pixel-center distances to outline distances; NaN where the map was capped."""
        values = np.asarray(values, dtype=float)
        out = np.where(values > 0, np.maximum(values - half, 0), 0.0)
        out[values >= limit] = np.nan
        out[out > cap_um] = np.nan
        return out

    shape = labels.shape
    # Vertices: every cell, vectorized. Each vertex takes the value of its pixel.
    coords, owner = shapely.get_coordinates(cells.geoms, return_index=True)
    vertex_min = np.full(n, np.inf)
    if len(coords):
        row, col, _ = _pixel_of(coords[:, 0], coords[:, 1], pixel_um, shape)
        values = to_outline(to_pixel[row, col])
        np.fmin.at(vertex_min, owner, np.where(np.isnan(values), np.inf, values))
    # Pixels inside the cell, only for cells that one of the routes puts within the cap
    # (drawing every cell of a section would take minutes and add nothing).
    candidates = np.flatnonzero(
        ~shapely.is_empty(cells.geoms)
        & ((np.nan_to_num(polygon_dist, nan=np.inf) <= cap_um) | (vertex_min <= cap_um))
    )
    grid = MaskGrid(factor=1, pixel_um=pixel_um, shape=shape)
    for k in candidates:
        best = vertex_min[k]
        for part in shapely.get_parts(cells.geoms[k]):
            if not isinstance(part, shapely.Polygon) or part.is_empty:
                continue
            rr, cc = _ring_pixels(part.exterior, grid)
            if rr.size:
                values = to_outline(to_pixel[rr, cc])
                if np.isfinite(values).any():
                    best = min(best, float(np.nanmin(values)))
        outline[k] = best
    outline[~np.isfinite(outline)] = np.nan
    has_centroid = np.isfinite(cells.centroids[:, 0])
    if has_centroid.any():
        xy = cells.centroids[has_centroid]
        # Interpolate the pixel-center map, then correct by half a pixel. Inside a
        # structure the interpolation can mix 0 with neighbors; it stays near 0.
        raw = _bilinear(to_pixel, xy[:, 0], xy[:, 1], pixel_um)
        corrected = np.maximum(raw - half, 0)
        corrected[corrected > cap_um] = np.nan
        centroid[has_centroid] = corrected
    return outline, centroid


@dataclass
class CellDistances:
    """Distances from the cells of one sample to one structure name.

    Parameters
    ----------
    sample_id
        Sample ID.
    name
        Structure name.
    table
        One row per cell, columns :data:`DISTANCE_COLUMNS`.
    summary
        Numbers for the regions table and the report.
    """

    sample_id: str
    name: str
    table: pd.DataFrame
    summary: dict = field(default_factory=dict)


def measure_distances(
    cells: CellOutlines,
    objects: StructureObjects,
    masks: StructureMasks,
    settings: StructureSettings,
    workdir: Path,
    tile_px: int = TILE_PX,
) -> CellDistances:
    """Measure every cell's distance to the nearest structure of one name.

    Parameters
    ----------
    cells
        The sample's cell outlines.
    objects
        The sample's structures of this name (stage 2); kept outlines are used.
    masks
        The stage 1 masks of this name (stained region and censored tissue).
    settings
        Settings of this structure name (``distance_check_um``).
    workdir
        Folder for temporary files.
    tile_px
        Tile side in pixels for the raster route.

    Returns
    -------
    CellDistances
        The per-cell table and its summary.
    """
    labels_sorted = sorted(objects.outlines)
    polygons = np.asarray([objects.outlines[k] for k in labels_sorted], dtype=object)
    ids = np.asarray([structure_id(objects.sample_id, objects.name, k) for k in labels_sorted],
                     dtype=object)  # fmt: skip
    dist, centroid_dist, nearest = polygon_distances(cells, polygons)
    x, y = cells.centroids[:, 0], cells.centroids[:, 1]
    p = masks.grid.pixel_um
    in_region = in_mask(masks.stained, p, x, y)
    to_censor = distance_to_mask(masks.censor, p, x, y)
    # Censored: the censored tissue is closer to the centroid than the nearest structure.
    # Unknown (missing) when the centroid distance is.
    censored = pd.array(to_censor < centroid_dist, dtype="boolean")
    censored[np.isnan(centroid_dist)] = pd.NA
    raster, raster_centroid = raster_distances(objects.labels, objects.grid.pixel_um, cells,
                                               dist, settings.distance_check_um, workdir,
                                               tile_px)  # fmt: skip
    names = np.where(nearest >= 0, ids[np.maximum(nearest, 0)] if len(ids) else None, None)
    # The nearest structure's area and flags, for filtering later.
    by_id = objects.table.set_index("structure_id") if len(objects.table) else None
    area = flags = None
    if by_id is not None:
        area = pd.Series(names).map(by_id["area_um2"]).to_numpy(float)
        if "flags" in by_id:
            flags = pd.Series(names).map(by_id["flags"].fillna(""))
    if area is None:
        area = np.full(len(names), np.nan)
    if flags is None:
        flags = pd.Series([None] * len(names))
    table = pd.DataFrame(
        {
            "cell_key": make_cell_keys(cells.sample_id, cells.cell_ids),
            "sample_id": cells.sample_id,
            "cell_id": cells.cell_ids,
            "structure": objects.name,
            "dist_um": dist,
            "centroid_dist_um": centroid_dist,
            "nearest": pd.array(names, dtype="string"),
            "nearest_area_um2": area,
            "nearest_flags": pd.array(flags.to_numpy(object), dtype="string"),
            "in_stained_region": in_region,
            "censor_dist_um": to_censor,
            "censored": censored,
            "raster_dist_um": raster,
            "raster_centroid_dist_um": raster_centroid,
        },
        columns=list(DISTANCE_COLUMNS),
    )
    summary = distance_summary(table, objects.grid.pixel_um, settings.distance_check_um)
    return CellDistances(cells.sample_id, objects.name, table, summary)


def distance_summary(table: pd.DataFrame, seg_pixel_um: float, cap_um: float) -> dict:
    """Summarize the distances of one sample and structure name.

    Counts and the median use the cells whose centroid lies in the stained region; the
    median also leaves out censored cells. The raster check compares the two routes on the
    cells in the stained region that both put within ``cap_um``.

    Parameters
    ----------
    table
        The per-cell distances (:data:`DISTANCE_COLUMNS`).
    seg_pixel_um
        Pixel size of the segmentation grid in µm (for the raster check's warning).
    cap_um
        Largest distance the raster route compares, in µm.

    Returns
    -------
    dict
        ``n_cells``, ``n_cells_in_stained_region``, ``n_cells_censored``,
        ``n_cells_touching``, ``median_dist_um``, ``raster_check_n``,
        ``raster_check_p99_um``, ``raster_centroid_check_p99_um``,
        ``raster_check_limit_um`` and ``distance_check_um``.
    """
    region = table["in_stained_region"].to_numpy(bool)
    censored = table["censored"].fillna(False).to_numpy(bool)
    dist = table["dist_um"].to_numpy(float)
    ok = region & ~censored & np.isfinite(dist)
    both = (region & np.isfinite(dist) & np.isfinite(table["raster_dist_um"].to_numpy(float))
            & (dist <= cap_um))  # fmt: skip
    diff = np.abs(table["raster_dist_um"].to_numpy(float) - dist)[both]
    cdist = table["centroid_dist_um"].to_numpy(float)
    craster = table["raster_centroid_dist_um"].to_numpy(float)
    cboth = region & np.isfinite(cdist) & np.isfinite(craster) & (cdist <= cap_um)
    cdiff = np.abs(craster - cdist)[cboth]
    return {
        "n_cells": len(table),
        "n_cells_in_stained_region": int(region.sum()),
        "n_cells_censored": int((region & censored).sum()),
        "n_cells_touching": int((region & (dist == 0)).sum()),
        "median_dist_um": float(np.median(dist[ok])) if ok.any() else None,
        "raster_check_n": int(both.sum()),
        "raster_check_p99_um": float(np.quantile(diff, 0.99)) if diff.size else None,
        "raster_centroid_check_p99_um": float(np.quantile(cdiff, 0.99)) if cdiff.size else None,
        "raster_check_limit_um": RASTER_CHECK_PIXELS * seg_pixel_um,
        "distance_check_um": cap_um,
    }


def distance_names(columns: Iterable[str]) -> list[str]:
    """Structure names whose distances are among the columns of a cell table.

    Recognized by ``<name>_in_stained_region``, which is written for every name. The other
    fields have more common endings (``_nearest``, ``_dist_um``), which a column that has
    nothing to do with structures may share.

    Parameters
    ----------
    columns
        Column names.

    Returns
    -------
    list of str
        The names, in column order.
    """
    marker = "_in_stained_region"
    return [str(c).removesuffix(marker) for c in columns if str(c).endswith(marker)]


def with_distance_columns(obs: pd.DataFrame, table: pd.DataFrame | None) -> pd.DataFrame:
    """Replace the distance columns of a cell table with those of a distances table.

    Distance columns already in the table (of any structure name) are removed first, so
    names taken out of the configuration leave nothing behind.

    Parameters
    ----------
    obs
        Cell table indexed by cell key.
    table
        ``tables/structure_distances.parquet``, or None to only remove the columns.

    Returns
    -------
    pandas.DataFrame
        The cell table with the distances joined by cell key; cells without a row (samples
        without that structure name) have missing values.
    """
    old = {f"{name}_{field}" for name in distance_names(obs.columns) for field in DISTANCE_FIELDS}
    out = obs[[c for c in obs.columns if c not in old]]
    if table is not None and len(table):
        out = out.join(wide_distances(table), how="left")
    return out


class DamagedFileError(ValueError):
    """An ``anzu.h5mu`` file that is damaged, or whose writing was interrupted."""


@contextmanager
def reading(path: Path) -> Iterator[None]:
    """Turn the errors that a damaged MuData file gives while it is read into one error.

    Only for code that reads: an error while writing says nothing about the file.

    Parameters
    ----------
    path
        The MuData file, for the message.

    Raises
    ------
    DamagedFileError
        When the content is damaged or a part is missing. Errors of the operating system
        (no permission, locked by another program, a failing drive) are passed on as they
        are: the file may be fine.
    """
    try:
        yield
    except (OSError, KeyError, RuntimeError) as err:
        # HDF5 reports damaged content as an OSError without an error number, a missing
        # part as a KeyError, and some damage inside groups as a RuntimeError.
        if isinstance(err, OSError) and err.errno is not None:
            raise
        raise DamagedFileError(f"{path.name} is damaged or incomplete ({err})") from err


def stored_distances(path: Path) -> list[str]:
    """Structure names whose distances an ``anzu.h5mu`` file holds, in its shared cell table.

    Reads only the column names, which takes milliseconds.

    Parameters
    ----------
    path
        The MuData file.

    Returns
    -------
    list of str
        The names. Empty when the file does not exist.

    Raises
    ------
    DamagedFileError
        When the file is damaged or incomplete.
    """
    import h5py

    path = Path(path)
    if not path.is_file():
        return []
    with reading(path), h5py.File(path, "r") as f:
        # MuData writes the list of modalities after everything else, so a file whose
        # writing was interrupted does not have it. The tables of the modalities hold no
        # distances; they are looked up only to notice that one is missing or damaged.
        places = ["obs", *(f"mod/{name}/obs" for name in f["mod"].attrs["mod-order"])]
        shared, *_ = [f[place].attrs["column-order"] for place in places]
        return distance_names(shared)


def update_mudata(path: Path, table: pd.DataFrame | None) -> bool:
    """Replace the distance columns in the shared cell table of an existing ``anzu.h5mu``.

    Only this table (``/obs``) is rewritten, in place, which takes well under a second: a
    change to the structures does not need the clustering of ``anzu integrate`` to run
    again. The new table is written under a temporary name before it replaces the old one,
    so an interruption while writing leaves the old table, and repeating the update finishes
    it. An interruption in the moment between removing the old table and moving the new one
    into its place leaves a file without that table, which counts as damaged: ``anzu run``
    then makes the file again with integrate. HDF5 does not give the old table's space back;
    the file grows by its size each time (a few MB for a whole section).

    Parameters
    ----------
    path
        The MuData file.
    table
        ``tables/structure_distances.parquet``, or None to remove the distance columns.

    Returns
    -------
    bool
        True when the file was updated: it exists, and there are distances to write or
        distance columns to remove.

    Raises
    ------
    DamagedFileError
        When the file is damaged or incomplete; it is left as it is.
    """
    path = Path(path)
    if not path.is_file():
        return False
    import h5py
    from anndata.io import read_elem, write_elem

    if not stored_distances(path) and (table is None or not len(table)):
        return False  # nothing to write or remove: leave the file (and its time) as it is
    with reading(path), h5py.File(path, "r") as f:
        old = read_elem(f["obs"])
    with h5py.File(path, "r+") as f:
        new = "obs_anzu_new"
        if new in f:
            del f[new]  # left by an interrupted update
        write_elem(f, new, with_distance_columns(old, table),
                   dataset_kwargs={"compression": "gzip", "compression_opts": 4})  # fmt: skip
        del f["obs"]
        f.move(new, "obs")
    return True


def wide_distances(table: pd.DataFrame) -> pd.DataFrame:
    """Turn the distances table into one row per cell, one column set per structure name.

    Parameters
    ----------
    table
        ``tables/structure_distances.parquet`` (:data:`DISTANCE_COLUMNS`).

    Returns
    -------
    pandas.DataFrame
        Indexed by ``cell_key``, columns ``<name>_<field>`` for each field of
        :data:`DISTANCE_FIELDS`, in structure name order. ``nearest`` and
        ``nearest_flags`` are categorical (they repeat a few values);
        ``in_stained_region`` and ``censored`` are nullable booleans.
    """
    parts = []
    for name in dict.fromkeys(table["structure"].astype(str)):
        part = table[table["structure"].astype(str) == name].set_index("cell_key")
        part = part[list(DISTANCE_FIELDS)].copy()
        part["nearest"] = part["nearest"].astype("category")
        part["nearest_flags"] = part["nearest_flags"].astype("category")
        # Nullable, so that cells of samples without this structure stay missing (not False)
        # when the columns are joined onto the cells of every sample.
        part["in_stained_region"] = part["in_stained_region"].astype("boolean")
        part["censored"] = part["censored"].astype("boolean")
        part.columns = [f"{name}_{c}" for c in part.columns]
        parts.append(part)
    if not parts:
        return pd.DataFrame(index=pd.Index([], name="cell_key"))
    return pd.concat(parts, axis=1)
