"""Channel checks: whether each protein channel is usable, and what its background is.

For every sample and channel, anzu measures:

- **Saturation, zeros and intensity levels.** On full-resolution tiles sampled over the
  tissue: the fraction of pixels at the data type's maximum (saturated) and at zero, and the
  number of distinct intensity values used. An 8-bit channel whose tissue pixels use only a
  handful of values carries little information.
- **Cell signal.** From the per-cell means of the quantification step (whole cell): the 99th
  percentile minus the median. This is how far the brightest cells stand out from a typical
  cell, in intensity units.
- **Background.** From a low-resolution level: the median of pixels outside the tissue (or a
  low percentile of tissue pixels, or the median inside user-drawn regions), and its spread.
  Normalization subtracts it later.
- **Seams.** Imaging platforms such as PhenoCycler acquire the section as overlapping tiles
  and stitch them. When tiles differ in background, the stitched image shows straight
  brightness steps along tile edges. anzu first makes a background map: the low-resolution
  level is divided into blocks larger than a cell (``qc.channels.seam_block_um``), and each
  block is reduced to the mean (or a low percentile) of its pixels, so single cells disappear.
  For every row and column line of that map, the step from the blocks on one side to those on
  the other is taken over tissue (without its edge), minus the steps on the lines next to it,
  so that gradual staining changes cancel. The steps are averaged over windows along the line
  (``qc.channels.seam_window_um``, shorter than a tile). Along a seam the step keeps its sign
  over the length of a tile edge; along biological edges and in noise it does not, and
  averages out. The seam size is the 97th percentile of the line values minus their median
  (the typical line, without a seam), see :func:`seam_size`. Seams are found without knowing
  the tile size, because stitched tiles are not on an exact grid.
- **No-data regions.** The fraction of the tissue (found on the reference DAPI) where every
  protein channel is exactly zero, as cropping during registration or missing tiles leave
  behind.

Flags per channel (several can apply):

- ``saturated``: more saturated pixels inside cells than ``quantify.saturated_warn_fraction``;
- ``low-signal``: the cell signal is below a fraction of the data type's range:
  ``qc.channels.low_signal_fraction_8bit`` for 8-bit images (and floating-point images, whose
  range is taken as the 99.9th percentile of their tissue pixels) and
  ``qc.channels.low_signal_fraction_16bit`` for 16-bit images (see :func:`low_signal_threshold`);
- ``suspected tiling``: the seam size is larger than ``qc.channels.tiling_ratio_warn`` times
  the cell signal, so tile seams are a sizable part of what the cells show;
- ``fine``: none of the above.

Flags are advice: no channel is dropped unless it is listed in ``channels.exclude``.

Xenium Protein channels (see :func:`anzu.inputs.find_xenium_protein_channels`) are read as in
the quantification: zero pixels have no value and are left out of the background and the
seam map, and 10x's offset of 100 is subtracted, so the background is on the same scale as
the cell means. The saturation, zero and intensity level columns describe the stored pixels
as they are. The low-resolution level used for the background is made by 10x from the
full-resolution image, so zero pixels there may already be averaged with their neighbors;
they are rare (a few percent of the tissue), so this changes the background little.
"""

from __future__ import annotations

import warnings
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import shapely
from scipy import ndimage
from skimage.measure import block_reduce

from anzu.config import ChannelQcConfig, ProteinSettingsConfig, TissueConfig
from anzu.findings import Finding
from anzu.geometry import apply_affine, matrix_pixel_size
from anzu.io.images import TiledImage
from anzu.io.xenium import XENIUM_PROTEIN_OFFSET
from anzu.structures import check_tissue, tissue_mask

#: Distance (µm) kept from the tissue edge: background pixels lie further off the tissue, and
#: seams are looked for further inside it.
EDGE_MARGIN_UM: float = 20.0

#: Columns of the per-channel table (``tables/qc_channels.csv``).
CHANNEL_COLUMNS: tuple[str, ...] = (
    "sample_id", "channel", "flags", "saturated_fraction_cells", "saturated_fraction_tissue",
    "zero_fraction_tissue", "n_levels_tissue", "cell_median", "cell_p99", "cell_signal",
    "signal_fraction_of_range", "background", "background_spread", "background_method",
    "signal_over_background", "seam_size", "seam_ratio",
)  # fmt: skip

#: Longest side of the channel maps kept for figures, in pixels.
DISPLAY_MAX_PX: int = 900


@dataclass
class ChannelQcResult:
    """Channel checks of one sample.

    Parameters
    ----------
    sample_id
        Sample ID.
    table
        One row per channel (``CHANNEL_COLUMNS``).
    maps
        Per channel, a low-resolution map of the image for figures (float32).
    tissue
        Tissue mask matching the maps.
    map_um
        Pixel size of the maps in µm.
    summary
        Per-sample numbers for the report.
    findings
        Findings of the checks.
    """

    sample_id: str
    table: pd.DataFrame
    maps: dict[str, np.ndarray] = field(default_factory=dict)
    tissue: np.ndarray | None = None
    map_um: float = 0.0
    summary: dict = field(default_factory=dict)
    findings: list[Finding] = field(default_factory=list)


def choose_level(image: TiledImage, pixel_um: float, target_um: float) -> int:
    """Coarsest pyramid level whose pixels are at most ``target_um``.

    Parameters
    ----------
    image
        The image.
    pixel_um
        Level-0 pixel size in µm.
    target_um
        Largest pixel size wanted, in µm.

    Returns
    -------
    int
        Level index (0 if even level 1 is too coarse).
    """
    best = 0
    for level in range(image.n_levels):
        if image.downsample(level)[1] * pixel_um <= target_um * (1 + 1e-6):
            best = level
    return best


def seam_size(image: np.ndarray, valid: np.ndarray, window_px: int) -> float:
    """Size of straight, sharp brightness steps along rows and columns (tile seams).

    Between every row and the row below it (and every column and the next), the step in
    brightness is taken at each position along the line where both pixels are valid. The steps
    of two neighboring lines are added, because a seam that falls within a pixel of the map is
    split over two lines. The steps of the lines on either side are subtracted: staining that
    changes gradually has similar steps there and cancels, a seam does not. These signed steps
    are averaged over windows of ``window_px`` positions along the line. A seam between two
    tiles gives a consistent step over the length of the tile edge, so its windows keep their
    size; a biological edge crosses a line only briefly and noise changes sign, so both
    average out within a window. Windows shorter than a tile keep seams whose step changes
    from one tile to the next.

    Per line, the windows are combined as a root mean square, which keeps seams that are
    strong along only part of the section. Rows and columns are judged separately and the
    larger value counts, because many images have stripes in one direction only.

    Parameters
    ----------
    image
        Map of one channel (see :func:`background_map`); NaN is allowed where not valid.
    valid
        Pixels to use.
    window_px
        Window length along the line, in pixels.

    Returns
    -------
    float
        97th percentile minus median of the line values, in intensity units, for the
        direction where it is larger; 0 if there are too few usable lines. Finds seams when
        at least about 3% of the lines lie on one, that is, for tiles up to about 70 pixels.
    """
    w = max(1, window_px)
    sizes = [0.0]
    for values, mask in ((image, valid), (image.T, valid.T)):
        if values.shape[0] < 6:
            continue
        v = np.where(mask, np.nan_to_num(values.astype(np.float64)), 0.0)
        step = v[1:] - v[:-1]
        both = mask[1:] & mask[:-1]
        # Lines L and L + 1, minus the lines before and after them (L - 1 and L + 2).
        usable = both[:-3] & both[1:-2] & both[2:-1] & both[3:]
        sharp = np.where(usable, step[1:-2] + step[2:-1] - step[:-3] - step[3:], 0.0)
        # Window sums along each line (axis 1), counting only usable positions.
        zero_col = np.zeros((sharp.shape[0], 1))
        ssum = np.cumsum(np.hstack([zero_col, sharp]), axis=1)
        scount = np.cumsum(np.hstack([zero_col, usable]), axis=1)
        starts = np.arange(0, max(sharp.shape[1] - w, 0) + 1, max(1, w // 2))
        stops = np.minimum(starts + w, sharp.shape[1])
        win_sum = ssum[:, stops] - ssum[:, starts]
        win_count = scount[:, stops] - scount[:, starts]
        enough = win_count >= max(2, w // 2)
        lines = enough.sum(axis=1) >= 2
        if lines.sum() < 10:
            continue
        with np.errstate(invalid="ignore", divide="ignore"):
            squares = np.where(enough, (win_sum / win_count) ** 2, 0.0)[lines]
        size = np.sqrt(squares.sum(axis=1) / enough[lines].sum(axis=1))
        sizes.append(float(np.percentile(size, 97) - np.median(size)))
    return max(sizes)


def background_map(
    image: np.ndarray, valid: np.ndarray, block_px: int, percentile: float | None
) -> tuple[np.ndarray, np.ndarray]:
    """Reduce an image to a coarse background map: a low percentile per square block.

    Parameters
    ----------
    image
        Low-resolution image of one channel.
    valid
        Pixels to use (tissue with data).
    block_px
        Block side in pixels (the remainder at the right and bottom edges is dropped).
    percentile
        Percentile of each block's valid pixels.

    Returns
    -------
    tuple of numpy.ndarray
        The map (NaN for blocks with fewer than three quarters valid pixels) and a boolean
        mask of the usable blocks.
    """
    b = max(1, block_px)
    h, w = image.shape[0] // b * b, image.shape[1] // b * b
    ok = valid[:h, :w]
    # Fraction of valid pixels per block (sums over the two within-block axes).
    counts = ok.reshape(h // b, b, w // b, b).sum(axis=(1, 3))
    usable = counts >= 0.75 * b * b
    if percentile is None:
        # Block means from sums: no full-size floating-point copies of the image.
        sums = (
            np.where(ok, image[:h, :w], 0)
            .reshape(h // b, b, w // b, b)
            .sum(axis=(1, 3), dtype=np.float64)
        )
        with np.errstate(invalid="ignore", divide="ignore"):
            values = np.where(usable, sums / counts, np.nan)
        return values, usable
    blocks = image[:h, :w].astype(np.float32).reshape(h // b, b, w // b, b).swapaxes(1, 2)
    flat = np.where(ok.reshape(h // b, b, w // b, b).swapaxes(1, 2), blocks, np.nan)
    flat = flat.reshape(h // b, w // b, b * b)
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN blocks are expected
        values = np.nanpercentile(np.where(usable[..., None], flat, np.nan), percentile, axis=2)
    return values, usable


def _reference_tissue(
    reference: TiledImage, reference_um: float, settings: TissueConfig
) -> tuple[np.ndarray, np.ndarray, float]:
    """Find the tissue on the nuclear stain of the reference frame, at low resolution.

    This is the tissue mask of the structures step, also for samples with transcriptomics, so
    that a protein image gives the same results with and without them. It joins the tissue
    between nuclei that lie far apart; a threshold alone finds little more than the nuclei and
    the dense layers when the stain is dim, as it often is on a CODEX image.

    Parameters
    ----------
    reference
        Image with the nuclear stain of the reference frame (the Xenium morphology image, or
        the nuclear channel of the protein image for a sample without transcriptomics).
    reference_um
        Its level-0 pixel size in µm.
    settings
        Tissue mask settings (``structures.tissue``).

    Returns
    -------
    tuple
        The low-resolution stain, the boolean tissue mask of the same shape, and their pixel
        size in µm.
    """
    level = reference.overview_level(2048)
    overview = reference.read_level(level).astype(np.float64)
    overview_um = reference.downsample(level)[1] * reference_um
    return overview, tissue_mask(overview, overview_um, settings), overview_um


def _mask_on_level(
    mask: np.ndarray, mask_um: float, shape: tuple[int, int], level_px_to_um: np.ndarray
) -> np.ndarray:
    """Look up a mask of the reference frame at every pixel of a protein image level.

    Parameters
    ----------
    mask
        Boolean mask whose pixel (0, 0) is the top-left corner of the reference frame.
    mask_um
        Its pixel size in µm.
    shape
        (height, width) of the protein level.
    level_px_to_um
        Affine matrix from that level's pixels to reference µm.

    Returns
    -------
    numpy.ndarray
        Boolean mask of the protein level's shape (False outside the mask).
    """
    # The nearest mask pixel of every protein pixel center, in chunks of rows so that the
    # coordinate arrays stay small for whole sections.
    out = np.zeros(shape, dtype=bool)
    for row0, um in _pixel_centers_um(shape, level_px_to_um):
        mi = np.floor(um[:, 1] / mask_um).astype(np.int64)
        mj = np.floor(um[:, 0] / mask_um).astype(np.int64)
        inside = (mi >= 0) & (mi < mask.shape[0]) & (mj >= 0) & (mj < mask.shape[1])
        values = np.zeros(len(um), dtype=bool)
        values[inside] = mask[mi[inside], mj[inside]]
        out[row0 : row0 + len(um) // shape[1]] = values.reshape(-1, shape[1])
    return out


def _pixel_centers_um(
    shape: tuple[int, int], level_px_to_um: np.ndarray, rows: int = 256
) -> Iterator[tuple[int, np.ndarray]]:
    """Yield the µm coordinates of the pixel centers of an image, a block of rows at a time.

    Parameters
    ----------
    shape
        (height, width) of the image.
    level_px_to_um
        Affine matrix from the image's pixels to µm.
    rows
        Rows per block.

    Yields
    ------
    tuple
        First row of the block, and an array of shape (rows × width, 2) with (x, y) in µm.
    """
    cols = np.arange(shape[1]) + 0.5
    for row0 in range(0, shape[0], rows):
        r = np.arange(row0, min(row0 + rows, shape[0])) + 0.5
        centers = np.column_stack([np.tile(cols, len(r)), np.repeat(r, len(cols))])
        yield row0, apply_affine(level_px_to_um, centers)


def _regions_mask(path: Path, shape: tuple[int, int], level_px_to_um: np.ndarray) -> np.ndarray:
    """Pixels of a protein image level inside the polygons of a GeoJSON file (µm).

    Parameters
    ----------
    path
        GeoJSON file with polygons in reference µm.
    shape
        (height, width) of the level.
    level_px_to_um
        Affine matrix from the level's pixels to reference µm.

    Returns
    -------
    numpy.ndarray
        Boolean mask.
    """
    import geopandas as gpd  # installed with spatialdata

    regions = shapely.union_all(gpd.read_file(path).geometry.to_numpy())
    shapely.prepare(regions)
    out = np.zeros(shape, dtype=bool)
    for row0, um in _pixel_centers_um(shape, level_px_to_um):
        inside = shapely.contains_xy(regions, um[:, 0], um[:, 1])
        out[row0 : row0 + len(um) // shape[1]] = inside.reshape(-1, shape[1])
    return out


def _display(image: np.ndarray) -> np.ndarray:
    """Shrink an image for figures by averaging blocks, to at most ``DISPLAY_MAX_PX``.

    Parameters
    ----------
    image
        Image (2D).

    Returns
    -------
    numpy.ndarray
        Smaller image, float32.
    """
    factor = int(np.ceil(max(image.shape) / DISPLAY_MAX_PX))
    if factor <= 1:
        return image.astype(np.float32)
    return block_reduce(image.astype(np.float32), (factor, factor), np.mean)


def _sample_pixels(
    protein: TiledImage,
    channels: list[int],
    tissue: np.ndarray,
    level_scale: float,
    settings: ChannelQcConfig,
) -> dict[int, np.ndarray]:
    """Full-resolution pixel values from tiles sampled over the tissue.

    Parameters
    ----------
    protein
        Protein image.
    channels
        Channel indices.
    tissue
        Tissue mask on a lower level.
    level_scale
        Level-0 pixels per pixel of that level.
    settings
        Channel QC settings (number and size of tiles, seed).

    Returns
    -------
    dict
        Channel index to a 1D array of sampled level-0 pixel values (empty without tissue).
    """
    size = settings.sample_tile_px
    # Tile centers: tissue pixels whose surroundings (one tile wide) are tissue too.
    radius = max(1, int(np.ceil(size / level_scale / 2)))
    core = ndimage.binary_erosion(tissue, iterations=radius) if tissue.any() else tissue
    candidates = np.argwhere(core if core.any() else tissue)
    if len(candidates) == 0:
        return {c: np.zeros(0) for c in channels}
    rng = np.random.default_rng(settings.seed)
    picks = candidates[rng.choice(len(candidates), min(settings.n_sample_tiles, len(candidates)),
                                  replace=False)]  # fmt: skip
    out: dict[int, list[np.ndarray]] = {c: [] for c in channels}
    for i, j in picks:
        y0 = int((i + 0.5) * level_scale) - size // 2
        x0 = int((j + 0.5) * level_scale) - size // 2
        for c in channels:
            out[c].append(protein.read(y0, y0 + size, x0, x0 + size, channel=c).ravel())
    return {c: np.concatenate(v) for c, v in out.items()}


def low_signal_threshold(dtype: np.dtype, settings: ChannelQcConfig) -> float:
    """Choose the low-signal threshold for an image's data type, as a fraction of its range.

    A single fraction does not fit both 8-bit and 16-bit images. 8-bit images are usually
    scaled to use most of their 0 to 255 range, so a cell signal of one intensity level
    (0.4% of the range) is very little. 16-bit images usually use only a small part of their
    0 to 65535 range: a camera with 12 bits fills at most 1/16 of it, and background-subtracted
    images such as Xenium Protein use less. A threshold of 0.4% would then flag even a bright
    DAPI channel, so 16-bit images get their own, lower threshold.

    Parameters
    ----------
    dtype
        Pixel data type of the protein image.
    settings
        Channel QC settings.

    Returns
    -------
    float
        ``low_signal_fraction_8bit`` for 8-bit integer and floating-point images,
        ``low_signal_fraction_16bit`` for wider integer images.
    """
    dtype = np.dtype(dtype)
    if np.issubdtype(dtype, np.integer) and dtype.itemsize > 1:
        return settings.low_signal_fraction_16bit
    return settings.low_signal_fraction_8bit


def check_channels(
    sample_id: str,
    protein: TiledImage,
    channels: list[str],
    matrix_px_to_um: np.ndarray,
    reference: TiledImage,
    reference_um: float,
    cell_means: pd.DataFrame | None,
    saturated_cells: dict[str, float] | None,
    settings: ChannelQcConfig,
    protein_settings: ProteinSettingsConfig,
    saturated_warn_fraction: float,
    background_regions: Path | None = None,
    xenium_protein_channels: list[str] | None = None,
    tissue_settings: TissueConfig | None = None,
    cell_xy_um: np.ndarray | None = None,
) -> ChannelQcResult:
    """Run the channel checks for one sample.

    Parameters
    ----------
    sample_id
        Sample ID.
    protein
        Protein image with channel names.
    channels
        Channels to check (usually all that are not excluded).
    matrix_px_to_um
        Placement matrix from protein pixels to reference µm.
    reference
        Image with the nuclear stain of the reference frame (for the tissue mask).
    reference_um
        Its pixel size in µm.
    cell_means
        Whole-cell means of this sample, one column per channel; None if the quantification
        has not been run (the cell signal and the seam ratio are then missing).
    saturated_cells
        Fraction of saturated pixels inside cells per channel (from the quantification).
    settings
        Channel QC settings.
    protein_settings
        Protein settings (background method).
    saturated_warn_fraction
        Threshold for the saturated flag.
    background_regions
        GeoJSON file of background regions (for background: regions).
    xenium_protein_channels
        Channels that are Xenium Protein images: zero pixels are left out of the background
        and the seam map, and :data:`anzu.io.xenium.XENIUM_PROTEIN_OFFSET` is subtracted.
    tissue_settings
        Tissue mask settings (``structures.tissue``); None for the defaults.
    cell_xy_um
        Cell centroids (x, y) in µm in the reference frame, to check that the tissue found
        covers the area where the cells lie; None skips that check.

    Returns
    -------
    ChannelQcResult
        Table, maps and findings.
    """
    result = ChannelQcResult(sample_id, pd.DataFrame(columns=CHANNEL_COLUMNS))

    def add(level: str, check: str, message: str) -> None:
        result.findings.append(Finding(level, check, message, sample_id))

    pixel_um = matrix_pixel_size(matrix_px_to_um)
    level = choose_level(protein, pixel_um, settings.overview_um)
    scale_x = protein.downsample(level)[1]
    level_um = scale_x * pixel_um
    level_to_um = protein_level_matrix(matrix_px_to_um, protein, level)
    shape = protein.level_shape(level)
    tissue_settings = tissue_settings or TissueConfig()
    stain, found, found_um = _reference_tissue(reference, reference_um, tissue_settings)
    tissue = _mask_on_level(found, found_um, shape, level_to_um)
    covered = None
    if cell_xy_um is not None:
        level_found, message, covered = check_tissue(
            stain, found, found_um, cell_xy_um, tissue_settings
        )
        if message:
            add(level_found, "tissue", message)

    indices = [protein.channel_index(c) for c in channels]
    images = {c: protein.read_level(level, i) for c, i in zip(channels, indices, strict=True)}
    has_data = np.zeros(shape, dtype=bool)
    for image in images.values():
        has_data |= image != 0
    no_data = float((tissue & ~has_data).sum() / tissue.sum()) if tissue.any() else 0.0
    usable = tissue & has_data

    # Background pixels: data outside the tissue, kept a margin away from it so that blurred
    # tissue edges do not count as background.
    margin = max(1, round(EDGE_MARGIN_UM / level_um))
    off_tissue = has_data & ~ndimage.binary_dilation(tissue, iterations=margin)
    method = protein_settings.background
    region_mask = None
    if method == "regions":
        if background_regions is None:
            add("warn", "background", "background: regions, but this sample has no "
                "protein.background_regions file; using off_tissue")  # fmt: skip
            method = "off_tissue"
        else:
            region_mask = _regions_mask(background_regions, shape, level_to_um) & has_data
    if method == "off_tissue" and off_tissue.sum() < 500:
        percentile = protein_settings.background_percentile
        add("info", "background", "too little background outside the tissue "
            f"({int(off_tissue.sum())} pixels); using the {percentile:g}th percentile of "
            "tissue pixels instead")  # fmt: skip
        method = "tissue_percentile"

    # Seams are looked for inside the tissue: along a straight cut, the tissue edge itself is a
    # straight step, and how much of it counts would depend on where exactly the mask ends.
    inner = usable & (ndimage.distance_transform_edt(tissue) * level_um > EDGE_MARGIN_UM)

    samples = _sample_pixels(protein, indices, tissue, scale_x, settings)
    block_px = max(1, round(settings.seam_block_um / level_um))
    window_blocks = max(2, round(settings.seam_window_um / (block_px * level_um)))
    dtype = protein.dtype
    integer = np.issubdtype(dtype, np.integer)
    low_signal = low_signal_threshold(dtype, settings)
    xenium = set(xenium_protein_channels or [])
    rows = []
    for name, index in zip(channels, indices, strict=True):
        image = images[name]
        # Pixels with a value in this channel. For Xenium Protein, 0 means "no value".
        has_value = image != 0 if name in xenium else np.ones(image.shape, dtype=bool)
        offset = XENIUM_PROTEIN_OFFSET if name in xenium else 0.0
        if method == "off_tissue":
            bg_values = image[off_tissue & has_value]
        elif method == "regions":
            bg_values = image[region_mask & has_value]
        else:
            bg_values = image[usable & has_value]
        bg_values = bg_values.astype(np.float64) - offset
        if method == "tissue_percentile" and len(bg_values):
            cutoff = np.percentile(bg_values, protein_settings.background_percentile)
            background = float(cutoff)
            spread_values = bg_values[bg_values <= cutoff]
        else:
            background = float(np.median(bg_values)) if len(bg_values) else float("nan")
            spread_values = bg_values
        spread = (
            float(1.4826 * np.median(np.abs(spread_values - np.median(spread_values))))
            if len(spread_values)
            else float("nan")
        )

        pix = samples[index]
        full_range = float(np.iinfo(dtype).max) if integer else float(np.percentile(pix, 99.9))
        saturated_tissue = (
            float(np.mean(pix >= np.iinfo(dtype).max)) if integer and len(pix) else None
        )
        row = {
            "sample_id": sample_id,
            "channel": name,
            "saturated_fraction_cells": (saturated_cells or {}).get(name),
            "saturated_fraction_tissue": saturated_tissue,
            "zero_fraction_tissue": float(np.mean(pix == 0)) if len(pix) else None,
            "n_levels_tissue": len(np.unique(pix)) if len(pix) else None,
            "background": background,
            "background_spread": spread,
            "background_method": method,
            # The offset is the same everywhere, so it does not change the seam steps.
            "seam_size": seam_size(
                *background_map(image, inner & has_value, block_px, settings.seam_block_percentile),
                window_px=window_blocks,
            ),
        }
        if cell_means is not None and name in cell_means:
            values = cell_means[name].dropna().to_numpy()
            median, p99 = np.percentile(values, [50, 99]) if len(values) else (np.nan, np.nan)
            signal = float(p99 - median)
            # One intensity step is the smallest meaningful spread for integer images.
            noise = max(spread, 1.0 if integer else 0.0) if np.isfinite(spread) else np.nan
            row.update(
                cell_median=float(median),
                cell_p99=float(p99),
                cell_signal=signal,
                signal_fraction_of_range=signal / full_range if full_range else None,
                signal_over_background=(p99 - background) / noise if noise else None,
                seam_ratio=row["seam_size"] / signal if signal > 0 else float("inf"),
            )
        flags = []
        saturated = row["saturated_fraction_cells"]
        if saturated is None:
            saturated = saturated_tissue
        if saturated is not None and saturated > saturated_warn_fraction:
            flags.append("saturated")
        if row.get("signal_fraction_of_range") is not None and (
            row["signal_fraction_of_range"] < low_signal
        ):
            flags.append("low-signal")
        if row.get("seam_ratio") is not None and row["seam_ratio"] > settings.tiling_ratio_warn:
            flags.append("suspected tiling")
        row["flags"] = ", ".join(flags) or "fine"
        rows.append(row)
        result.maps[name] = _display(image)

    result.table = pd.DataFrame(rows).reindex(columns=CHANNEL_COLUMNS)
    result.tissue = _display(tissue.astype(np.float32)) > 0.5
    result.map_um = (
        level_um * (image.shape[1] / result.maps[channels[-1]].shape[1]) if channels else level_um
    )
    result.summary = {
        "low_signal_fraction": low_signal,
        "level": level,
        "level_um": level_um,
        "no_data_fraction": no_data,
        "cell_area_covered": covered,
        "background_method": method,
        "n_channels": len(channels),
        "n_fine": int((result.table["flags"] == "fine").sum()),
        "n_sampled_pixels": len(next(iter(samples.values()))) if samples else 0,
    }

    if cell_means is None:
        add("warn", "channels", "no quantification found; run anzu quantify for the cell "
            "signal and the tiling check")  # fmt: skip
    if no_data > settings.no_data_warn_fraction:
        add("warn", "no_data", f"{no_data:.1%} of the tissue has no protein data (all channels "
            f"zero; threshold {settings.no_data_warn_fraction:.1%})")  # fmt: skip
    for _, r in result.table.iterrows():
        if r["flags"] == "fine":
            continue
        reasons = []
        if "saturated" in r["flags"]:
            sat = r["saturated_fraction_cells"] if pd.notna(r["saturated_fraction_cells"]) else r[
                "saturated_fraction_tissue"]  # fmt: skip
            reasons.append(
                f"{sat:.1%} of pixels saturated (threshold {saturated_warn_fraction:.1%})"
            )
        if "low-signal" in r["flags"]:
            reasons.append(
                f"cell signal {r['cell_signal']:.3g} is {r['signal_fraction_of_range']:.2%} of the "
                f"range (threshold {low_signal:.2%} for {dtype} images)"
            )
        if "suspected tiling" in r["flags"]:
            reasons.append(
                f"seams are {r['seam_ratio']:.2f} times the cell signal "
                f"(threshold {settings.tiling_ratio_warn:.2f})"
            )
        add("warn", "channels", f"{r['channel']}: {r['flags']}: " + "; ".join(reasons))
    if len(result.table):
        add("pass", "channels", f"{result.summary['n_fine']} of {len(result.table)} channels "
            "have no flags")  # fmt: skip
    return result


def protein_level_matrix(matrix_px_to_um: np.ndarray, image: TiledImage, level: int) -> np.ndarray:
    """Matrix from the pixels of one pyramid level to reference µm.

    Parameters
    ----------
    matrix_px_to_um
        Level-0 placement matrix.
    image
        The protein image.
    level
        Pyramid level.

    Returns
    -------
    numpy.ndarray
        3 × 3 affine matrix.
    """
    scale_y, scale_x = image.downsample(level)
    return matrix_px_to_um @ np.diag([scale_x, scale_y, 1.0])
