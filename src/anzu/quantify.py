"""Per-cell protein quantification: mean intensity and more per cell, nucleus and cytoplasm.

How it works, for one sample:

1. **Outlines into the protein image's pixels.** Cell and nucleus outlines (µm, reference
   frame) are mapped into the protein image's own pixel frame with the inverse of the
   placement matrix. The protein image is never resampled, so with an affine placement the
   measurement runs at the protein image's native resolution.
2. **Tiles by owner.** The image is divided into square tiles. Each cell belongs to the tile
   that contains its polygon centroid. A tile reads the image region that covers all of its
   cells completely (the tile plus a margin as wide as its cells stick out), so every cell is
   measured in one piece and results do not depend on the tile size.
3. **Labels per tile.** The tile's cell outlines and nucleus outlines are drawn into two
   label images with the pixel-center rule (:func:`anzu.geometry.rasterize_rings`): a pixel
   belongs to a cell if its center lies inside the outline. Pixels outside the protein
   image are never counted. The compartments are:

    - cell: pixels inside the cell outline;
    - nucleus: pixels inside the cell's nucleus outline;
    - cytoplasm: cell pixels that are not in the cell's own nucleus.

4. **Sums per cell.** For every channel, ``numpy.bincount`` adds up pixel values and
   saturated pixels per cell label, which gives the mean. A second pass adds up the squared
   differences from that mean, which gives the standard deviation without the rounding
   errors of the one-pass formula. Medians (optional) need a sort of the pixel values per
   cell. Because every cell is measured whole within one tile, all of these are exact.
   Xenium Protein channels (see :func:`anzu.inputs.find_xenium_protein_channels`) are
   handled differently: zero pixels are pixels 10x could not correct for autofluorescence,
   so they are left out of every statistic of that channel, and 10x's offset of 100 is
   subtracted from the remaining pixels. The means are then intensities above the
   autofluorescence background, as in 10x's own per-cell protein values (which are about
   10 times these means). The pixel counts and areas stay those of the outlines.
5. **DAPI agreement per cell.** Inside each cell outline, the protein DAPI is correlated
   (Pearson) with the Xenium DAPI on the same pixels. A cell whose two DAPI images line up
   has a high correlation; this checks the registration at the scale of single cells.

Tiles run in separate worker processes (as in the registration check), because reading
compressed image tiles does not run in parallel within one process.
"""

from __future__ import annotations

import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from skimage.transform import AffineTransform, warp

from anzu.config import QuantifyConfig
from anzu.findings import Finding
from anzu.geometry import (
    apply_affine,
    invert_affine,
    matrix_pixel_size,
    polygon_centroids,
    rasterize_rings,
    rings_from_polygons,
    scale_matrix,
)
from anzu.ids import make_cell_keys
from anzu.io.images import TiledImage
from anzu.io.xenium import XENIUM_PROTEIN_OFFSET

#: Compartments measured, in the order of the first axis of the result arrays.
COMPARTMENTS: tuple[str, ...] = ("cell", "nucleus", "cytoplasm")

#: Fewest pixels a cell needs for its DAPI correlation to be computed.
MIN_PIXELS_FOR_CORRELATION: int = 10


# ---- Outlines --------------------------------------------------------------------------------


@dataclass
class Outlines:
    """Cell and nucleus outlines of one sample, in the protein image's pixel frame.

    Parameters
    ----------
    cell_ids
        The platform's cell IDs, one per cell, in the order of all per-cell arrays.
    cell_xy, cell_offsets
        Cell outline vertices (x, y) in protein pixels; ring ``k`` (cell ``k``) is
        ``cell_xy[cell_offsets[k]:cell_offsets[k + 1]]`` (empty for degenerate outlines).
    nucleus_xy, nucleus_offsets
        Nucleus outline vertices and ring offsets, in protein pixels.
    nucleus_owner
        Index of the cell each nucleus ring belongs to.
    centroids_px
        Cell polygon centroids in protein pixels, shape (n, 2); NaN for degenerate outlines.
    degenerate
        True for cells whose outline has no area (they are not measured).
    n_nuclei_without_cell
        Nucleus outlines whose cell ID has no cell outline (ignored).
    """

    cell_ids: np.ndarray
    cell_xy: np.ndarray
    cell_offsets: np.ndarray
    nucleus_xy: np.ndarray
    nucleus_offsets: np.ndarray
    nucleus_owner: np.ndarray
    centroids_px: np.ndarray
    degenerate: np.ndarray
    n_nuclei_without_cell: int = 0

    @property
    def n_cells(self) -> int:
        """Number of cells."""
        return len(self.cell_ids)


def prepare_outlines(
    cells: pd.DataFrame, nuclei: pd.DataFrame | None, matrix_px_to_um: np.ndarray
) -> Outlines:
    """Map cell and nucleus outlines from µm into a protein image's pixel frame.

    Parameters
    ----------
    cells
        Cell outlines as read by :func:`anzu.io.xenium.read_boundaries` (columns
        ``cell_id``, ``geometry`` in µm, ``degenerate``).
    nuclei
        Nucleus outlines in the same form, or None.
    matrix_px_to_um
        Placement matrix from protein pixels to reference µm.

    Returns
    -------
    Outlines
        Outlines in protein pixels.
    """
    to_px = invert_affine(matrix_px_to_um)
    cell_ids = cells["cell_id"].astype(str).to_numpy()
    geoms = np.asarray(cells.geometry.to_numpy(), dtype=object)
    degenerate = cells["degenerate"].to_numpy(dtype=bool)
    xy, offsets = rings_from_polygons(geoms)
    centroids = polygon_centroids(geoms)
    centroids[degenerate] = np.nan

    n_orphans = 0
    if nuclei is not None and len(nuclei):
        owner = pd.Index(cell_ids).get_indexer(nuclei["cell_id"].astype(str).to_numpy())
        usable = (owner >= 0) & ~nuclei["degenerate"].to_numpy(dtype=bool)
        n_orphans = int((owner < 0).sum())
        nxy, noffsets = rings_from_polygons(nuclei.geometry.to_numpy()[usable])
        nowner = owner[usable]
    else:
        nxy, noffsets, nowner = np.zeros((0, 2)), np.zeros(1, np.int64), np.zeros(0, np.int64)

    valid = np.isfinite(centroids[:, 0])
    centroids_px = np.full_like(centroids, np.nan)
    centroids_px[valid] = apply_affine(to_px, centroids[valid])
    return Outlines(
        cell_ids=cell_ids,
        cell_xy=apply_affine(to_px, xy),
        cell_offsets=offsets,
        nucleus_xy=apply_affine(to_px, nxy),
        nucleus_offsets=noffsets,
        nucleus_owner=nowner,
        centroids_px=centroids_px,
        degenerate=degenerate,
        n_nuclei_without_cell=n_orphans,
    )


def _subset_rings(
    xy: np.ndarray, offsets: np.ndarray, which: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Pick some rings out of a flat vertex array.

    Parameters
    ----------
    xy
        All vertices.
    offsets
        Ring offsets into ``xy``.
    which
        Indices of the rings to keep, in the order wanted.

    Returns
    -------
    tuple of numpy.ndarray
        The kept vertices and their new ring offsets.
    """
    lengths = offsets[which + 1] - offsets[which]
    total = int(lengths.sum())
    index = (
        np.repeat(offsets[which], lengths)
        + np.arange(total)
        - np.repeat(np.cumsum(lengths) - lengths, lengths)
    )
    return xy[index], np.r_[0, np.cumsum(lengths)].astype(np.int64)


def plan_tiles(outlines: Outlines, tile_px: int) -> list[tuple]:
    """Group cells into tiles by the position of their centroid, and pack one task per tile.

    Parameters
    ----------
    outlines
        Outlines in protein pixels.
    tile_px
        Tile side in protein pixels.

    Returns
    -------
    list of tuple
        One task per tile: (cell indices, cell vertices, cell ring offsets, nucleus
        vertices, nucleus ring offsets, nucleus labels). Nucleus labels are the position of
        the owning cell within the tile plus one, matching the cell labels.
    """
    measured = np.flatnonzero(np.isfinite(outlines.centroids_px[:, 0]))
    if len(measured) == 0:
        return []
    keys = np.floor(outlines.centroids_px[measured] / tile_px).astype(np.int64)
    _, tile_of = np.unique(keys, axis=0, return_inverse=True)
    tile_of = tile_of.ravel()
    order = np.argsort(tile_of, kind="stable")
    bounds = np.flatnonzero(np.diff(tile_of[order])) + 1
    groups = np.split(measured[order], bounds)

    # Tile and position within the tile, for every cell (-1 for cells not measured).
    tile_of_cell = np.full(outlines.n_cells, -1, dtype=np.int64)
    position = np.full(outlines.n_cells, -1, dtype=np.int64)
    for t, group in enumerate(groups):
        tile_of_cell[group] = t
        position[group] = np.arange(len(group))

    nucleus_tile = tile_of_cell[outlines.nucleus_owner]
    keep = nucleus_tile >= 0
    nuclei = np.flatnonzero(keep)
    norder = nuclei[np.argsort(nucleus_tile[nuclei], kind="stable")]
    nbounds = np.searchsorted(nucleus_tile[norder], np.arange(len(groups) + 1))

    tasks = []
    for t, group in enumerate(groups):
        cxy, coff = _subset_rings(outlines.cell_xy, outlines.cell_offsets, group)
        nsel = norder[nbounds[t] : nbounds[t + 1]]
        nxy, noff = _subset_rings(outlines.nucleus_xy, outlines.nucleus_offsets, nsel)
        nlabels = position[outlines.nucleus_owner[nsel]] + 1
        tasks.append((group, cxy, coff, nxy, noff, nlabels))
    return tasks


# ---- Measuring one tile ------------------------------------------------------------------


def _median_per_label(values: np.ndarray, labels: np.ndarray, n_labels: int) -> np.ndarray:
    """Median of the values with each label.

    Parameters
    ----------
    values
        Pixel values.
    labels
        Label of each value, 1 to ``n_labels``.
    n_labels
        Number of labels.

    Returns
    -------
    numpy.ndarray
        Median per label (index 0 is label 1), NaN for labels without values.
    """
    out = np.full(n_labels, np.nan)
    if len(values) == 0:
        return out
    order = np.lexsort((values, labels))
    v, lab = values[order], labels[order]
    counts = np.bincount(lab, minlength=n_labels + 1)[1:]
    present = np.flatnonzero(counts)
    n = counts[present]
    start = (np.cumsum(counts) - counts)[present]
    out[present] = (v[start + (n - 1) // 2] + v[start + n // 2]) / 2.0
    return out


def _sums_per_label(values: np.ndarray, labels: np.ndarray, n_labels: int) -> np.ndarray:
    """Sum of the values with each label.

    Parameters
    ----------
    values
        Values (any numeric type).
    labels
        Label of each value, 1 to ``n_labels``.
    n_labels
        Number of labels.

    Returns
    -------
    numpy.ndarray
        Sum per label (index 0 is label 1).
    """
    return np.bincount(labels, weights=values, minlength=n_labels + 1)[1:]


def _correlation_per_label(
    a: np.ndarray, b: np.ndarray, labels: np.ndarray, counts: np.ndarray
) -> np.ndarray:
    """Pearson correlation of two pixel arrays within each label.

    Computed in two passes (means first, then centered sums) to avoid the loss of precision
    of the one-pass formula.

    Parameters
    ----------
    a, b
        Pixel values of the two images, as float.
    labels
        Label of each pixel, 1 to ``len(counts)``.
    counts
        Pixels per label.

    Returns
    -------
    numpy.ndarray
        Correlation per label; NaN for labels with fewer than
        ``MIN_PIXELS_FOR_CORRELATION`` pixels or without variation.
    """
    m = len(counts)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean_a = _sums_per_label(a, labels, m) / counts
        mean_b = _sums_per_label(b, labels, m) / counts
        da = a - mean_a[labels - 1]
        db = b - mean_b[labels - 1]
        r = _sums_per_label(da * db, labels, m) / np.sqrt(
            _sums_per_label(da * da, labels, m) * _sums_per_label(db * db, labels, m)
        )
    r[counts < MIN_PIXELS_FOR_CORRELATION] = np.nan
    return r


_WORKER: dict = {}


def _init_worker(
    protein_path: str,
    channels: list[int],
    dapi_channel: int,
    reference: TiledImage | None,
    protein_to_reference_px: np.ndarray,
    median: bool,
    zero_is_missing: list[bool] | None = None,
    offsets: list[float] | None = None,
) -> None:
    """Open the images once per worker process.

    Parameters
    ----------
    protein_path
        Protein image file.
    channels
        Indices of the protein channels to measure, in output order.
    dapi_channel
        Index of the protein DAPI channel.
    reference
        Xenium DAPI image, or None to skip the DAPI correlation. It opens its file on the
        first read in each process.
    protein_to_reference_px
        Affine matrix from protein pixels to reference pixels.
    median
        Also compute medians.
    zero_is_missing
        Per measured channel: True to leave out pixels that are exactly 0 (Xenium Protein
        channels). None means False for every channel.
    offsets
        Per measured channel: a value subtracted from every pixel, in intensity units (100
        for Xenium Protein channels). None means 0 for every channel.
    """
    protein = TiledImage(Path(protein_path))
    dtype = protein.dtype
    _WORKER.update(
        protein=protein,
        channels=channels,
        dapi_channel=dapi_channel,
        reference=reference,
        to_reference=protein_to_reference_px,
        on_grid=np.allclose(protein_to_reference_px, np.eye(3)),
        median=median,
        saturated=np.iinfo(dtype).max if np.issubdtype(dtype, np.integer) else None,
        zero_is_missing=zero_is_missing or [False] * len(channels),
        offsets=offsets or [0.0] * len(channels),
    )


def _reference_region(y0: int, y1: int, x0: int, x1: int) -> np.ndarray:
    """Read the Xenium DAPI on the pixels of a protein image region.

    Parameters
    ----------
    y0, y1, x0, x1
        Region in protein pixels (end exclusive).

    Returns
    -------
    numpy.ndarray
        Xenium DAPI values at the centers of the region's pixels, as float.
    """
    reference: TiledImage = _WORKER["reference"]
    if _WORKER["on_grid"]:
        return reference.read(y0, y1, x0, x1).astype(np.float64)
    # Map the region's corners into reference pixels, read that patch, and interpolate
    # (bilinear) at the mapped pixel centers. skimage puts pixel centers at integer
    # coordinates, hence the 0.5 shifts on both sides.
    to_ref = _WORKER["to_reference"]
    corners = np.array([[x0, y0], [x1, y0], [x0, y1], [x1, y1]], dtype=np.float64)
    mapped = apply_affine(to_ref, corners)
    rx0, ry0 = np.floor(mapped.min(axis=0)).astype(int) - 2
    rx1, ry1 = np.ceil(mapped.max(axis=0)).astype(int) + 2
    patch = reference.read(ry0, ry1, rx0, rx1).astype(np.float64)
    out_to_patch = (
        np.array([[1, 0, -rx0 - 0.5], [0, 1, -ry0 - 0.5], [0, 0, 1]])
        @ to_ref
        @ np.array([[1, 0, x0 + 0.5], [0, 1, y0 + 0.5], [0, 0, 1]])
    )
    return warp(patch, AffineTransform(matrix=out_to_patch), output_shape=(y1 - y0, x1 - x0),
                order=1, preserve_range=True, mode="constant", cval=0)  # fmt: skip


def _quantify_tile(task: tuple) -> dict:
    """Measure the cells of one tile.

    Parameters
    ----------
    task
        A task from :func:`plan_tiles`.

    Returns
    -------
    dict
        ``cells`` (global indices), ``count`` (compartment, cell), ``valid`` (pixels used
        per compartment, channel and cell: ``count`` minus left-out zero pixels), ``sum``,
        ``sqdev`` (sum of squared differences from the cell's mean), ``saturated`` and
        optionally ``median`` (compartment, channel, cell), and ``dapi_r`` (cell).
    """
    cells, cxy, coff, nxy, noff, nlabels = task
    protein: TiledImage = _WORKER["protein"]
    channels: list[int] = _WORKER["channels"]
    m, n_ch = len(cells), len(channels)
    out = {
        "cells": cells,
        "count": np.zeros((3, m), dtype=np.int64),
        "valid": np.zeros((3, n_ch, m), dtype=np.int64),
        "sum": np.zeros((3, n_ch, m)),
        "sqdev": np.zeros((3, n_ch, m)),
        "saturated": np.zeros((3, n_ch, m)),
        "dapi_r": np.full(m, np.nan),
    }
    if _WORKER["median"]:
        out["median"] = np.full((3, n_ch, m), np.nan)

    # The region that holds all of this tile's outlines, clipped to the image.
    height, width = protein.level_shape(0)
    both = np.vstack([cxy, nxy])
    x0 = max(int(np.floor(both[:, 0].min())), 0)
    y0 = max(int(np.floor(both[:, 1].min())), 0)
    x1 = min(int(np.ceil(both[:, 0].max())), width)
    y1 = min(int(np.ceil(both[:, 1].max())), height)
    if x1 <= x0 or y1 <= y0:
        return out  # every cell of the tile lies outside the image
    shape = (y1 - y0, x1 - x0)
    origin = np.array([x0, y0], dtype=np.float64)
    cell_labels = rasterize_rings(cxy - origin, coff, np.arange(1, m + 1), shape).ravel()
    nucleus_labels = rasterize_rings(nxy - origin, noff, nlabels, shape).ravel()

    # Pixel indices and labels of each compartment.
    cell_pix = np.flatnonzero(cell_labels)
    cell_lab = cell_labels[cell_pix]
    nuc_pix = np.flatnonzero(nucleus_labels)
    nuc_lab = nucleus_labels[nuc_pix]
    in_cytoplasm = nucleus_labels[cell_pix] != cell_lab
    compartments = [
        (cell_pix, cell_lab),
        (nuc_pix, nuc_lab),
        (cell_pix[in_cytoplasm], cell_lab[in_cytoplasm]),
    ]
    for k, (_, lab) in enumerate(compartments):
        out["count"][k] = np.bincount(lab, minlength=m + 1)[1:]

    saturated = _WORKER["saturated"]
    protein_dapi = None
    for c, channel in enumerate(channels):
        image = protein.read(y0, y1, x0, x1, channel=channel).ravel()
        skip_zeros = _WORKER["zero_is_missing"][c]
        offset = _WORKER["offsets"][c]
        for k, (pix, lab) in enumerate(compartments):
            raw = image[pix]
            if skip_zeros:
                # Xenium Protein: 0 marks a pixel without a value, not a dark pixel.
                kept = raw != 0
                raw, lab = raw[kept], lab[kept]
                out["valid"][k, c] = np.bincount(lab, minlength=m + 1)[1:]
            else:
                out["valid"][k, c] = out["count"][k]
            values = raw.astype(np.float64) - offset
            total = _sums_per_label(values, lab, m)
            out["sum"][k, c] = total
            with np.errstate(invalid="ignore", divide="ignore"):
                deviation = values - (total / out["valid"][k, c])[lab - 1]
            out["sqdev"][k, c] = _sums_per_label(deviation * deviation, lab, m)
            if saturated is not None:
                out["saturated"][k, c] = _sums_per_label(raw >= saturated, lab, m)
            if "median" in out:
                out["median"][k, c] = _median_per_label(values, lab, m)
        if channel == _WORKER["dapi_channel"]:
            protein_dapi = image[cell_pix].astype(np.float64)

    if _WORKER["reference"] is not None:
        if protein_dapi is None:  # DAPI is not among the measured channels
            protein_dapi = (
                protein.read(y0, y1, x0, x1, channel=_WORKER["dapi_channel"])
                .ravel()[cell_pix]
                .astype(np.float64)
            )
        reference_dapi = _reference_region(y0, y1, x0, x1).ravel()[cell_pix]
        out["dapi_r"] = _correlation_per_label(
            protein_dapi, reference_dapi, cell_lab, out["count"][0]
        )
    return out


# ---- One sample --------------------------------------------------------------------------


@dataclass
class QuantResult:
    """Protein quantification of one sample.

    Parameters
    ----------
    sample_id
        Sample ID.
    cell_ids
        The platform's cell IDs, in the order of the arrays.
    channels
        Names of the measured channels, in the order of the arrays.
    pixel_area_um2
        Area of one protein pixel in µm².
    counts
        Pixels per compartment and cell, shape (3, n_cells).
    stats
        Per statistic (``mean``, ``sd``, ``saturated`` and optionally ``median``), an array of
        shape (3, n_channels, n_cells); NaN where a compartment has no pixels. ``saturated``
        is the fraction of saturated pixels.
    dapi_r
        Per-cell Pearson correlation between protein and Xenium DAPI (NaN when not computed).
    summary
        Per-sample numbers for the report.
    findings
        Findings of the step for this sample.
    """

    sample_id: str
    cell_ids: np.ndarray
    channels: list[str]
    pixel_area_um2: float
    counts: np.ndarray
    stats: dict[str, np.ndarray]
    dapi_r: np.ndarray
    summary: dict = field(default_factory=dict)
    findings: list[Finding] = field(default_factory=list)

    def table(self, stat: str) -> pd.DataFrame:
        """One statistic as a table: one row per cell and compartment, one column per channel.

        Parameters
        ----------
        stat
            ``mean``, ``sd``, ``median`` or ``saturated``.

        Returns
        -------
        pandas.DataFrame
            Columns ``cell_key``, ``sample_id``, ``cell_id``, ``compartment``, then one
            column per channel.
        """
        values = self.stats[stat]  # (compartment, channel, cell)
        n = len(self.cell_ids)
        frame = pd.DataFrame(
            values.transpose(0, 2, 1).reshape(3 * n, len(self.channels)), columns=self.channels
        )
        frame.insert(0, "compartment", np.repeat(COMPARTMENTS, n))
        frame.insert(0, "cell_id", np.tile(self.cell_ids, 3))
        frame.insert(0, "sample_id", self.sample_id)
        frame.insert(0, "cell_key", np.tile(make_cell_keys(self.sample_id, self.cell_ids), 3))
        frame["compartment"] = pd.Categorical(frame["compartment"], categories=COMPARTMENTS)
        return frame

    def pixel_table(self) -> pd.DataFrame:
        """Pixel counts and areas: one row per cell and compartment.

        Returns
        -------
        pandas.DataFrame
            Columns ``cell_key``, ``sample_id``, ``cell_id``, ``compartment``, ``n_pixels``
            and ``area_um2`` (pixels times pixel area; only the part inside the image).
        """
        n = len(self.cell_ids)
        frame = pd.DataFrame(
            {
                "cell_key": np.tile(make_cell_keys(self.sample_id, self.cell_ids), 3),
                "sample_id": self.sample_id,
                "cell_id": np.tile(self.cell_ids, 3),
                "compartment": pd.Categorical(np.repeat(COMPARTMENTS, n), categories=COMPARTMENTS),
                "n_pixels": self.counts.ravel(),
            }
        )
        frame["area_um2"] = frame["n_pixels"] * self.pixel_area_um2
        return frame


def quantify_sample(
    sample_id: str,
    outlines: Outlines,
    protein: TiledImage,
    channels: list[str],
    dapi_channel: str,
    matrix_px_to_um: np.ndarray,
    settings: QuantifyConfig,
    reference: TiledImage | None = None,
    reference_pixel_um: float | None = None,
    xenium_protein_channels: list[str] | None = None,
) -> QuantResult:
    """Measure protein intensities per cell, nucleus and cytoplasm for one sample.

    Parameters
    ----------
    sample_id
        Sample ID.
    outlines
        Outlines in the protein image's pixel frame (:func:`prepare_outlines`).
    protein
        Protein image, with channel names.
    channels
        Names of the channels to measure.
    dapi_channel
        Name of the protein DAPI channel.
    matrix_px_to_um
        Placement matrix from protein pixels to reference µm.
    settings
        Quantification settings.
    reference
        Xenium DAPI image for the per-cell DAPI correlation, or None to skip it.
    reference_pixel_um
        Xenium pixel size in µm (needed with ``reference``).
    xenium_protein_channels
        Channels that are Xenium Protein images: their zero pixels are left out and
        :data:`anzu.io.xenium.XENIUM_PROTEIN_OFFSET` is subtracted from the others.

    Returns
    -------
    QuantResult
        Statistics per compartment, channel and cell, plus summary and findings. For
        Xenium Protein channels, ``summary["excluded_zero_fraction"]`` gives the fraction
        of pixels inside cells that were left out.
    """
    pixel_um = matrix_pixel_size(matrix_px_to_um)
    tile_px = max(64, round(settings.tile_um / pixel_um))
    tasks = plan_tiles(outlines, tile_px)
    channel_index = [protein.channel_index(c) for c in channels]
    xenium = set(xenium_protein_channels or [])
    to_reference = (
        invert_affine(scale_matrix(reference_pixel_um)) @ matrix_px_to_um
        if reference is not None
        else np.eye(3)
    )
    job = (
        str(protein.path), channel_index, protein.channel_index(dapi_channel),
        reference, to_reference, settings.median,
        [c in xenium for c in channels],
        [XENIUM_PROTEIN_OFFSET if c in xenium else 0.0 for c in channels],
    )  # fmt: skip

    workers = settings.n_workers or os.cpu_count() or 1
    if workers > 1 and len(tasks) >= 4:
        # Separate processes, as in the registration check: reading compressed tiles does
        # not run in parallel within one process.
        context = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(
            min(workers, len(tasks)), mp_context=context, initializer=_init_worker, initargs=job
        ) as pool:
            parts = list(pool.map(_quantify_tile, tasks))
    else:
        _init_worker(*job)
        parts = [_quantify_tile(t) for t in tasks]

    # Every cell belongs to exactly one tile, so the parts are placed, not added.
    n, n_ch = outlines.n_cells, len(channels)
    counts = np.zeros((3, n), dtype=np.int64)
    valid = np.zeros((3, n_ch, n), dtype=np.int64)
    sums, sqdev, sat = (np.zeros((3, n_ch, n)) for _ in range(3))
    median = np.full((3, n_ch, n), np.nan) if settings.median else None
    dapi_r = np.full(n, np.nan)
    for part in parts:
        idx = part["cells"]
        counts[:, idx] = part["count"]
        valid[:, :, idx] = part["valid"]
        sums[:, :, idx] = part["sum"]
        sqdev[:, :, idx] = part["sqdev"]
        sat[:, :, idx] = part["saturated"]
        dapi_r[idx] = part["dapi_r"]
        if median is not None:
            median[:, :, idx] = part["median"]

    with np.errstate(invalid="ignore", divide="ignore"):
        # Per channel, because Xenium Protein channels leave out their zero pixels.
        per_pixel = np.where(valid > 0, 1.0 / valid, np.nan)
        mean = sums * per_pixel
        sd = np.sqrt(sqdev * per_pixel)  # population standard deviation (divides by n)
        saturated = sat * per_pixel
    if not np.issubdtype(protein.dtype, np.integer):
        saturated[:] = np.nan
    stats = {"mean": mean, "sd": sd, "saturated": saturated}
    if median is not None:
        stats["median"] = median

    result = QuantResult(
        sample_id=sample_id,
        cell_ids=outlines.cell_ids,
        channels=list(channels),
        pixel_area_um2=float(abs(np.linalg.det(matrix_px_to_um[:2, :2]))),
        counts=counts,
        stats=stats,
        dapi_r=dapi_r,
    )
    _summarize(result, outlines, sat, settings, tile_px, len(tasks))
    if xenium:
        # Share of cell pixels left out per Xenium Protein channel (zero in the image).
        total = counts[0].sum()
        result.summary["excluded_zero_fraction"] = {
            name: float(1 - valid[0, c].sum() / total) if total else None
            for c, name in enumerate(channels)
            if name in xenium
        }
        listed = ", ".join(
            f"{name} {share:.1%}"
            for name, share in result.summary["excluded_zero_fraction"].items()
            if share is not None
        )
        result.findings.append(Finding(
            "info", "quantify", "Xenium Protein channels: 10x's offset of 100 subtracted; "
            f"share of cell pixels left out because they are zero: {listed}", sample_id,
        ))  # fmt: skip
    return result


def _summarize(
    result: QuantResult,
    outlines: Outlines,
    saturated_pixels: np.ndarray,
    settings: QuantifyConfig,
    tile_px: int,
    n_tiles: int,
) -> None:
    """Fill in the summary and findings of a quantification result.

    Parameters
    ----------
    result
        The result to complete (changed in place).
    outlines
        The outlines used.
    saturated_pixels
        Saturated pixel counts, shape (3, n_channels, n_cells).
    settings
        Quantification settings (thresholds).
    tile_px
        Tile side used, in protein pixels.
    n_tiles
        Number of tiles processed.
    """
    sid = result.sample_id
    cell_counts = result.counts[0]
    measured = cell_counts > 0
    n_cells = len(cell_counts)
    n_measured = int(measured.sum())
    n_outside = int((~measured & ~outlines.degenerate).sum())
    no_nucleus = measured & (result.counts[1] == 0)
    total_pixels = int(cell_counts.sum())
    sat_fraction = saturated_pixels[0].sum(axis=1) / total_pixels if total_pixels else np.zeros(0)
    r = result.dapi_r[np.isfinite(result.dapi_r)]
    result.summary = {
        "n_cells": n_cells,
        "n_measured": n_measured,
        "n_degenerate": int(outlines.degenerate.sum()),
        "n_outside_image": n_outside,
        "n_without_nucleus_pixels": int(no_nucleus.sum()),
        "n_nuclei_without_cell": outlines.n_nuclei_without_cell,
        "n_channels": len(result.channels),
        "median_cell_area_um2": float(np.median(cell_counts[measured]) * result.pixel_area_um2)
        if n_measured
        else None,
        "median_nucleus_fraction": float(
            np.median(result.counts[1][measured] / cell_counts[measured])
        )
        if n_measured
        else None,
        "tile_px": tile_px,
        "n_tiles": n_tiles,
        "dapi_r_median": float(np.median(r)) if len(r) else None,
        "dapi_r_p10": float(np.quantile(r, 0.1)) if len(r) else None,
        "dapi_n_cells": len(r),
        "channels": {
            name: {
                "median_cell_mean": float(np.nanmedian(result.stats["mean"][0, c]))
                if n_measured
                else None,
                "saturated_fraction": float(sat_fraction[c]) if total_pixels else None,
            }
            for c, name in enumerate(result.channels)
        },
    }

    def add(level: str, check: str, message: str) -> None:
        result.findings.append(Finding(level, check, message, sid))

    n_ch = len(result.channels)
    add("pass" if n_measured else "fail", "quantify",
        f"measured {n_measured:,} of {n_cells:,} cells in {n_ch} channels")  # fmt: skip
    if n_outside:
        add("info", "quantify", f"{n_outside:,} cells lie entirely outside the protein image")
    if result.summary["n_without_nucleus_pixels"]:
        add("info", "quantify",
            f"{result.summary['n_without_nucleus_pixels']:,} measured cells have no nucleus "
            "pixels; their nucleus values are missing (NaN), not zero")  # fmt: skip
    if total_pixels:
        for c, name in enumerate(result.channels):
            if sat_fraction[c] > settings.saturated_warn_fraction:
                add("warn", "saturation",
                    f"{name}: {sat_fraction[c]:.1%} of the pixels inside cells are saturated "
                    f"(threshold {settings.saturated_warn_fraction:.1%}); means of bright "
                    "cells are underestimated")  # fmt: skip
    if len(r):
        median_r = result.summary["dapi_r_median"]
        level = "pass" if median_r >= settings.dapi_correlation_warn else "warn"
        add(level, "dapi_per_cell",
            f"median per-cell DAPI correlation {median_r:.2f} over {len(r):,} cells "
            f"(warn below {settings.dapi_correlation_warn:.2f})")  # fmt: skip
