"""Structures, stage 1: the tissue, stained region and unstained tissue masks.

A structure (for example an amyloid-beta plaque) is segmented from one stained channel, so
it can only be found where that channel was acquired. Before segmenting, anzu therefore
works out three masks per sample and structure name, all on one coarse grid on the
reference frame:

- **tissue**: from the reference DAPI (for Xenium the morphology image). Smoothed log
  intensity above an Otsu threshold, closed so that the tissue between nuclei is included,
  with small holes (vessel lumens, cracks) kept as tissue and large holes (ventricles,
  tears) and small specks left out.
- **stained region**: the tissue where the structure's channel was acquired. An Otsu
  threshold on the smoothed log intensity within the tissue splits it into a dim and a
  bright side. Otsu always splits, also when the whole section was acquired, so the dim
  side counts as unstained only when it looks like the slide off the tissue
  (``unstained_max_level``); the region then ends halfway between that background and the
  stained tissue (``edge_level``), is reduced to its largest connected part, and its holes
  are filled. See :func:`stained_region`.
- **unstained tissue**: tissue outside the stained region. For censoring distances (stage
  3) it is opened and small pieces are removed, which drops the thin slivers where the two
  masks differ along the tissue edge.

Grid: the masks have square pixels of ``factor`` reference pixels (``factor`` a whole
number, so ``structures.tissue.pixel_um`` is rounded). Mask pixel (row i, column j) covers
[j, j + 1) × [i, i + 1) times the mask pixel size in µm of the reference frame (origin at
the top left, x right, y down), like every other pixel in anzu. Images are read from the
pyramid level that fits and binned tile by tile; a whole-slide level 0 is never loaded.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import tifffile
from scipy import ndimage
from skimage.filters import gaussian, threshold_otsu
from skimage.morphology import disk, opening, remove_small_holes, remove_small_objects
from skimage.transform import AffineTransform, warp

from anzu.config import StructureSettings, TissueConfig
from anzu.geometry import invert_affine, matrix_pixel_size
from anzu.io.images import TiledImage

#: Channels of the mask file written per sample and structure name, in order. ``censor``
#: is everything that censors distances: the unstained tissue that censors and the
#: censoring structures (also given on their own as ``censoring_structures``).
MASK_CHANNELS: tuple[str, ...] = ("tissue", "stained_region", "unstained", "censor",
                                  "censoring_structures")  # fmt: skip


# ---- Reading images onto the mask grid ----------------------------------------------------


@dataclass(frozen=True)
class MaskGrid:
    """The grid of the masks of one sample, on the reference frame.

    Parameters
    ----------
    factor
        Mask pixel size in reference (level-0) pixels, a whole number.
    pixel_um
        Mask pixel size in µm (``factor`` times the reference pixel size).
    shape
        (height, width) of the masks in pixels: the reference image, rounded up.
    """

    factor: int
    pixel_um: float
    shape: tuple[int, int]

    @property
    def pixel_area_mm2(self) -> float:
        """Area of one mask pixel in mm²."""
        return self.pixel_um**2 / 1e6


def mask_grid(reference_pixel_um: float, reference_shape: tuple[int, int],
              target_um: float) -> MaskGrid:  # fmt: skip
    """Choose the mask grid: a whole number of reference pixels close to ``target_um``.

    Parameters
    ----------
    reference_pixel_um
        Pixel size of the reference image, in µm.
    reference_shape
        (height, width) of the reference image in pixels.
    target_um
        Wanted mask pixel size in µm (``structures.tissue.pixel_um``).

    Returns
    -------
    MaskGrid
        The grid.
    """
    factor = max(1, round(target_um / reference_pixel_um))
    h, w = reference_shape
    shape = (-(-h // factor), -(-w // factor))  # ceiling division: partial blocks count
    return MaskGrid(factor, factor * reference_pixel_um, shape)


def _level_for(image: TiledImage, factor: int) -> tuple[int, int]:
    """Pick the coarsest pyramid level whose downsampling divides ``factor``.

    Parameters
    ----------
    image
        The image.
    factor
        Wanted binning in level-0 pixels.

    Returns
    -------
    tuple of int
        The level and the remaining binning at that level (``factor`` divided by the
        level's downsampling).
    """
    best = (0, factor)
    for level in range(1, image.n_levels):
        dy, dx = image.downsample(level)
        d = round(dx)
        # Levels are normally whole halvings; a level whose size is not a whole fraction of
        # level 0 (beyond rounding of odd sizes) is skipped.
        if abs(dx - d) > 0.01 * d or abs(dy - d) > 0.01 * d or d < 1:
            continue
        if factor % d == 0:
            best = (level, factor // d)
    return best


def read_binned_window(image: TiledImage, channel: int, factor: int, y0: int, y1: int,
                       x0: int, x1: int) -> np.ndarray:  # fmt: skip
    """Read one channel binned by ``factor`` level-0 pixels, for a window of output pixels.

    The value of an output pixel is the mean of the level-0 pixels it covers (taken from the
    coarsest pyramid level that allows it, whose pixels are already means of level 0).
    Output pixel (i, j) covers level-0 rows ``i * factor`` to ``(i + 1) * factor`` and the
    same columns, so windows of one image line up with each other. Pixels that extend past
    the image edge are the mean of their pixels inside the image; pixels entirely outside it
    are NaN.

    Parameters
    ----------
    image
        The image.
    channel
        Channel index.
    factor
        Binning in level-0 pixels.
    y0, y1, x0, x1
        Window in output pixels (end exclusive; may extend past the image).

    Returns
    -------
    numpy.ndarray
        Float32 array of shape (y1 - y0, x1 - x0).
    """
    level, rest = _level_for(image, factor)
    h, w = image.level_shape(level)
    ly0, ly1, lx0, lx1 = y0 * rest, y1 * rest, x0 * rest, x1 * rest
    block = image.read(ly0, ly1, lx0, lx1, channel=channel, level=level).astype(np.float32)
    # TiledImage.read fills the outside with 0; mark it missing instead, so partial pixels
    # at the edge average only their real pixels.
    rows, cols = np.arange(ly0, ly1), np.arange(lx0, lx1)
    block[(rows < 0) | (rows >= h), :] = np.nan
    block[:, (cols < 0) | (cols >= w)] = np.nan
    if rest == 1:
        return block
    blocks = block.reshape(y1 - y0, rest, x1 - x0, rest)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN pixels outside the image
        return np.nanmean(blocks, axis=(1, 3)).astype(np.float32)


def read_binned(
    image: TiledImage,
    channel: int,
    factor: int,
    shape: tuple[int, int] | None = None,
    tile_px: int = 4096,
) -> np.ndarray:
    """Read one channel binned by ``factor`` level-0 pixels, tile by tile.

    See :func:`read_binned_window` for how pixels are binned.

    Parameters
    ----------
    image
        The image.
    channel
        Channel index.
    factor
        Binning in level-0 pixels.
    shape
        Output (height, width); by default the level-0 size divided by ``factor``, rounded
        up. Pixels beyond the image are NaN.
    tile_px
        Approximate tile side read at a time, in pixels of the pyramid level read.

    Returns
    -------
    numpy.ndarray
        Float32 image of the binned values.
    """
    h0, w0 = image.level_shape(0)
    if shape is None:
        shape = (-(-h0 // factor), -(-w0 // factor))
    _, rest = _level_for(image, factor)
    step = max(1, tile_px // rest)  # output pixels per tile
    out = np.empty(shape, np.float32)
    for y0 in range(0, shape[0], step):
        for x0 in range(0, shape[1], step):
            y1, x1 = min(y0 + step, shape[0]), min(x0 + step, shape[1])
            out[y0:y1, x0:x1] = read_binned_window(image, channel, factor, y0, y1, x0, x1)
    return out


def read_window_on_grid(image: TiledImage, channel: int, matrix_px_to_um: np.ndarray,
                        grid: MaskGrid, reference_pixel_um: float, y0: int, y1: int, x0: int,
                        x1: int) -> np.ndarray:  # fmt: skip
    """Read one channel of an image placed on the reference frame, for a window of a grid.

    An image on the reference grid is binned directly. Any other image is binned in its own
    pixels to about the grid's pixel size, then resampled onto the grid through the affine
    matrix (linear interpolation). Grid pixels outside the image are 0, so they count as not
    acquired.

    Parameters
    ----------
    image
        The image.
    channel
        Channel index.
    matrix_px_to_um
        3 × 3 matrix from image pixels (x, y) to µm of the reference frame.
    grid
        The grid (mask or segmentation grid).
    reference_pixel_um
        Pixel size of the reference image, in µm (to recognize an image on the reference
        grid).
    y0, y1, x0, x1
        Window in grid pixels (end exclusive).

    Returns
    -------
    numpy.ndarray
        Float32 array of shape (y1 - y0, x1 - x0).
    """
    on_grid = np.allclose(matrix_px_to_um, np.diag([reference_pixel_um, reference_pixel_um, 1]))
    if on_grid:
        window = read_binned_window(image, channel, grid.factor, y0, y1, x0, x1)
        return np.nan_to_num(window, nan=0.0)
    pixel_um = matrix_pixel_size(matrix_px_to_um)
    factor = max(1, round(grid.pixel_um / pixel_um))
    to_image = invert_affine(matrix_px_to_um)
    # The window's corners in µm, then in pixels of the image, give the part of the image to
    # read (in binned pixels, with a margin of two for the interpolation).
    p = grid.pixel_um
    corners = np.array([[x0 * p, x1 * p, x0 * p, x1 * p], [y0 * p, y0 * p, y1 * p, y1 * p],
                        [1, 1, 1, 1]])  # fmt: skip
    u, v = (to_image @ corners)[:2] / factor
    bx0, bx1 = int(np.floor(u.min())) - 2, int(np.ceil(u.max())) + 2
    by0, by1 = int(np.floor(v.min())) - 2, int(np.ceil(v.max())) + 2
    source = np.nan_to_num(read_binned_window(image, channel, factor, by0, by1, bx0, bx1),
                           nan=0.0)  # fmt: skip
    # Map each window pixel's index (column j, row i; skimage puts pixel centers at whole
    # numbers) to an index of the binned source window:
    #   window index -> µm:        x_um = (x0 + j + 0.5) * p
    #   µm -> image pixels:        inverse of matrix_px_to_um (pixel corners at whole numbers)
    #   image pixels -> binned:    u / factor - 0.5 for skimage's centered indices, minus the
    #                              window's origin bx0
    to_um = np.array([[p, 0, (x0 + 0.5) * p], [0, p, (y0 + 0.5) * p], [0, 0, 1]])
    to_binned = np.array([[1 / factor, 0, -0.5 - bx0], [0, 1 / factor, -0.5 - by0], [0, 0, 1]])
    mapping = to_binned @ to_image @ to_um
    resampled = warp(source, AffineTransform(matrix=mapping), output_shape=(y1 - y0, x1 - x0),
                     order=1, cval=0.0, preserve_range=True)  # fmt: skip
    return resampled.astype(np.float32)


def read_on_grid(image: TiledImage, channel: int, matrix_px_to_um: np.ndarray,
                 grid: MaskGrid, reference_pixel_um: float,
                 tile_px: int = 1024) -> np.ndarray:  # fmt: skip
    """Read one channel of an image placed on the reference frame, on a whole grid.

    See :func:`read_window_on_grid`. The grid is read in tiles, so an image without a pyramid
    is never read whole at full resolution.

    Parameters
    ----------
    image
        The image.
    channel
        Channel index.
    matrix_px_to_um
        3 × 3 matrix from image pixels (x, y) to µm of the reference frame.
    grid
        The mask grid.
    reference_pixel_um
        Pixel size of the reference image, in µm.
    tile_px
        Tile side in grid pixels.

    Returns
    -------
    numpy.ndarray
        Float32 image of the grid's shape.
    """
    h, w = grid.shape
    out = np.empty((h, w), np.float32)
    for y0 in range(0, h, tile_px):
        for x0 in range(0, w, tile_px):
            y1, x1 = min(y0 + tile_px, h), min(x0 + tile_px, w)
            out[y0:y1, x0:x1] = read_window_on_grid(image, channel, matrix_px_to_um, grid,
                                                    reference_pixel_um, y0, y1, x0, x1)  # fmt: skip
    return out


# ---- Masks --------------------------------------------------------------------------------


def _radius_px(um: float, pixel_um: float) -> int:
    """Radius in whole pixels (0 means no operation).

    Parameters
    ----------
    um
        Radius in µm.
    pixel_um
        Pixel size in µm.

    Returns
    -------
    int
        Radius in pixels.
    """
    return round(um / pixel_um)


def _area_px(um2: float, pixel_um: float) -> int:
    """Area in whole pixels.

    Parameters
    ----------
    um2
        Area in µm².
    pixel_um
        Pixel size in µm.

    Returns
    -------
    int
        Number of pixels.
    """
    return int(um2 / pixel_um**2)


def _smoothed_log(image: np.ndarray, sigma_um: float, pixel_um: float) -> np.ndarray:
    """Gaussian-smoothed log intensity.

    Parameters
    ----------
    image
        Intensities (missing values as 0).
    sigma_um
        Smoothing sigma in µm (0 for none).
    pixel_um
        Pixel size in µm.

    Returns
    -------
    numpy.ndarray
        ``log1p`` of the smoothed intensities.
    """
    data = np.nan_to_num(image.astype(np.float64), nan=0.0)
    if sigma_um > 0:
        data = gaussian(data, sigma=sigma_um / pixel_um, preserve_range=True)
    return np.log1p(np.clip(data, 0, None))


def close_mask(mask: np.ndarray, radius_px: int) -> np.ndarray:
    """Close a mask with a disk: fill gaps narrower than twice the radius.

    The same result as a dilation and an erosion with a disk, but with distance transforms,
    whose time does not grow with the radius (a disk of 25 µm on a whole section takes
    minutes the usual way, about a second like this).

    Parameters
    ----------
    mask
        Boolean mask.
    radius_px
        Radius of the disk in pixels.

    Returns
    -------
    numpy.ndarray
        The closed mask; contains the original mask.
    """
    if radius_px <= 0 or not mask.any():
        return mask.copy()
    grown = ndimage.distance_transform_edt(~mask) <= radius_px
    if grown.all():
        return grown
    # What lies outside the image is unknown, so the erosion does not start from its border:
    # a section cut off by the image keeps its tissue there.
    return ndimage.distance_transform_edt(grown) > radius_px


def tissue_mask(dapi: np.ndarray, pixel_um: float, settings: TissueConfig) -> np.ndarray:
    """Find the tissue in a binned reference DAPI image.

    Pixels that are exactly 0 or missing (outside the scanned area) are never tissue.

    Parameters
    ----------
    dapi
        Binned DAPI on the mask grid.
    pixel_um
        Mask pixel size in µm.
    settings
        Smoothing, closing, hole and minimum area settings (``structures.tissue``).

    Returns
    -------
    numpy.ndarray
        Boolean mask, True for tissue.
    """
    valid = np.isfinite(dapi) & (dapi > 0)
    if not valid.any():
        return np.zeros(dapi.shape, bool)
    smooth = _smoothed_log(dapi, settings.smooth_um, pixel_um)
    values = smooth[valid]
    if values.min() == values.max():
        mask = valid.copy()  # a uniform image: everything scanned is tissue
    else:
        mask = (smooth > threshold_otsu(values)) & valid
    radius = _radius_px(settings.close_um, pixel_um)
    mask = close_mask(mask, radius)
    # Holes up to keep_holes_below_um2 become tissue; larger ones stay out.
    mask = remove_small_holes(mask, max_size=_area_px(settings.keep_holes_below_um2, pixel_um))
    large = remove_small_objects(mask, max_size=_area_px(settings.min_area_um2, pixel_um))
    if large.any() or not mask.any():
        return large
    # Only small pieces, as in a small crop: keep the largest instead of finding no tissue.
    labels, _ = ndimage.label(mask)
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0  # the background
    return labels == sizes.argmax()


#: Distance (µm) over which the area between cells counts as tissue in
#: :func:`cell_covered_area`. Wider than the gaps between neighboring cells in sparse tissue
#: such as white matter, narrower than most tears.
CELL_AREA_RADIUS_UM: float = 50.0


def cell_covered_area(xy_um: np.ndarray, pixel_um: float, shape: tuple[int, int]) -> np.ndarray:
    """Find the area where cells lie: their centroids, with the gaps between them closed.

    This is a second estimate of where the tissue is, which does not use the nuclear stain's
    intensity. Gaps of up to twice :data:`CELL_AREA_RADIUS_UM` between cells are closed (a
    morphological closing), and the outer edge runs along the outermost cells.

    Parameters
    ----------
    xy_um
        Cell centroids, one row (x, y) per cell, in µm in the reference frame. Rows with NaN
        (cells without an outline) are left out.
    pixel_um
        Pixel size of the mask in µm.
    shape
        (height, width) of the mask in pixels.

    Returns
    -------
    numpy.ndarray
        Boolean mask of ``shape``.
    """
    xy = np.asarray(xy_um, dtype=np.float64).reshape(-1, 2)
    xy = xy[np.isfinite(xy).all(axis=1)]
    i = np.floor(xy[:, 1] / pixel_um).astype(np.int64)
    j = np.floor(xy[:, 0] / pixel_um).astype(np.int64)
    inside = (i >= 0) & (i < shape[0]) & (j >= 0) & (j < shape[1])
    points = np.zeros(shape, dtype=bool)
    points[i[inside], j[inside]] = True
    return close_mask(points, _radius_px(CELL_AREA_RADIUS_UM, pixel_um))


def check_tissue(
    dapi: np.ndarray,
    tissue: np.ndarray,
    pixel_um: float,
    xy_um: np.ndarray,
    settings: TissueConfig,
) -> tuple[str, str, float | None]:
    """Check that the tissue mask covers the area where the cells lie.

    A dim or uneven nuclear stain can leave only the dense layers or the single nuclei in the
    mask. The cells tell where there is tissue without depending on the threshold, so a mask
    that leaves out much of their area is too strict. When it is, wider closings are tried, so
    that the message can name a value that would be enough.

    Parameters
    ----------
    dapi
        The nuclear stain the mask was made from.
    tissue
        The tissue mask, of the same shape.
    pixel_um
        Pixel size of both in µm.
    xy_um
        Cell centroids (x, y) in µm in the reference frame.
    settings
        The settings the mask was made with (``structures.tissue``).

    Returns
    -------
    tuple
        Level (``"pass"`` or ``"warn"``), message, and the fraction of the cells' area that
        the mask covers (None without cells, with level ``"pass"`` and an empty message).
    """
    area = cell_covered_area(xy_um, pixel_um, tissue.shape)
    if not area.any():
        return "pass", "", None
    covered = float(tissue[area].mean())
    if covered >= settings.min_cell_area_covered:
        return "pass", f"the tissue found covers {covered:.0%} of the area where cells lie", covered
    message = (
        f"little or sparse tissue found: it covers only {covered:.0%} of the area where cells "
        f"lie (at least {settings.min_cell_area_covered:.0%} expected), so tissue is taken for "
        "background. "
    )
    # Twice and four times the current closing (at least 50 and 100 µm).
    best = covered
    for factor in (1, 2):
        close_um = factor * max(2 * settings.close_um, 50.0)
        wider = tissue_mask(dapi, pixel_um, settings.model_copy(update={"close_um": close_um}))
        best = float(wider[area].mean())
        if best >= settings.min_cell_area_covered:
            advice = (
                f"Set structures.tissue.close_um to {close_um:g} (now {settings.close_um:g}) for "
                f"a more tolerant mask, which covers {best:.0%}; gaps in the tissue narrower "
                f"than {2 * close_um:g} µm then count as tissue"
            )
            return "warn", message + advice, covered
    advice = (
        f"Raising structures.tissue.close_um to {close_um:g} would cover {best:.0%}, which is "
        "still too little: check that the nuclear channel is the right one and that its stain "
        "covers the whole section"
    )
    return "warn", message + advice, covered


@dataclass
class StainedRegion:
    """The stained region of one structure channel, and how it was found.

    Intensities are of the structure channel smoothed within the tissue (linear, not log).

    Parameters
    ----------
    mask
        Boolean mask on the mask grid: tissue where the channel was acquired.
    threshold
        Otsu threshold on the smoothed log intensity, which splits the tissue into a dim and
        a bright side (None when it could not be computed).
    background
        Median intensity off the tissue (0 when the image has no data there): the level of
        tissue where the channel was not acquired.
    dim, bright
        Median intensity of the dim and the bright side.
    dim_level
        Where the dim side lies between the background (0) and the bright side (1).
    split
        True when the dim side counted as unstained (``dim_level`` below
        ``unstained_max_level``); False when all tissue counts as stained.
    edge_threshold
        Intensity at which the stained region ends (``background + edge_level × (bright -
        background)``), when the dim side looks like the slide.
    bright_fraction
        Fraction of the tissue on the bright side of that edge, when the dim side looks like
        the slide. Below ``min_stained_fraction`` the split is not used.
    """

    mask: np.ndarray
    threshold: float | None = None
    background: float | None = None
    dim: float | None = None
    bright: float | None = None
    dim_level: float | None = None
    split: bool = False
    edge_threshold: float | None = None
    bright_fraction: float | None = None


def off_tissue_background(stain: np.ndarray, tissue: np.ndarray, pixel_um: float,
                          distance_um: float) -> float:  # fmt: skip
    """Median intensity of a channel away from the tissue, where the image has data.

    Tissue where the channel was not acquired looks like the slide next to the tissue, so
    this is the level the dim side is compared with. Pixels that are 0 (no data, for example
    outside the scanned area) are left out; without any data off the tissue it is 0.

    Parameters
    ----------
    stain
        The channel on the mask grid.
    tissue
        Tissue mask.
    pixel_um
        Mask pixel size in µm.
    distance_um
        Only pixels at least this far from the tissue count (away from tissue edges and
        their blur).

    Returns
    -------
    float
        The median, or 0.
    """
    radius = max(1, _radius_px(distance_um, pixel_um))
    near = ndimage.binary_dilation(tissue, iterations=radius)
    values = stain[~near & np.isfinite(stain) & (stain > 0)]
    return float(np.median(values)) if values.size else 0.0


def stained_region(stain: np.ndarray, tissue: np.ndarray, pixel_um: float,
                   settings: StructureSettings) -> StainedRegion:  # fmt: skip
    """Find the tissue where a structure channel was acquired.

    1. The channel is smoothed within the tissue, and an Otsu threshold on its log splits
       the tissue into a dim and a bright side.
    2. Otsu always splits, also when the whole section was acquired. The dim side counts as
       unstained only when it is close to the background off the tissue: tissue where the
       channel was not acquired looks like the slide. Its median must lie below
       ``unstained_max_level`` of the way from the background to the bright side.
    3. The region's edge is where the smoothed intensity crosses ``edge_level`` of the way
       from the background to the bright side (in linear intensity). At 0.5 this is the
       middle of the smoothed step, so the edge lies at the true boundary; Otsu on log
       intensity would put it about 1.6 smoothing sigmas into the unacquired tissue. Larger
       values move it into the stained tissue, so more cells near the boundary are censored.
    4. The largest connected part, with its holes filled (dark spots inside acquired tissue
       stay acquired).
    5. That part must cover at least ``min_stained_fraction`` of the tissue. A bright strip
       along the section's edge can be so much brighter than the rest that the rest looks
       close to the slide by comparison; then all tissue counts as stained.

    Parameters
    ----------
    stain
        The structure channel on the mask grid (0 where the image has no data).
    tissue
        Tissue mask on the same grid.
    pixel_um
        Mask pixel size in µm.
    settings
        The structure name's settings (smoothing, ``unstained_max_level``,
        ``min_stained_fraction``, ``edge_level``, ``background_distance_um``).

    Returns
    -------
    StainedRegion
        The region and the numbers behind it.
    """
    stain = np.nan_to_num(stain.astype(np.float64), nan=0.0)
    # Smooth within the tissue only (normalized convolution: the smoothed stain divided by
    # the smoothed tissue mask), so the background outside the tissue does not darken the
    # tissue edge and make it look unstained.
    sigma = settings.stained_smooth_um / pixel_um
    data = np.where(tissue, stain, 0.0)
    weight = tissue.astype(np.float64)
    if sigma > 0:
        data = gaussian(data, sigma=sigma, preserve_range=True)
        weight = gaussian(weight, sigma=sigma, preserve_range=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        smooth = np.clip(np.where(weight > 0, data / weight, 0.0), 0, None)
    log = np.log1p(smooth)
    values = log[tissue]
    if values.size == 0 or values.min() == values.max():
        return StainedRegion(tissue.copy())
    threshold = float(threshold_otsu(values))
    bright_side = log > threshold
    background = off_tissue_background(stain, tissue, pixel_um, settings.background_distance_um)
    dim = float(np.median(smooth[tissue & ~bright_side]))
    bright = float(np.median(smooth[tissue & bright_side]))
    span = bright - background
    level = (dim - background) / span if span > 0 else 1.0
    out = StainedRegion(tissue.copy(), threshold, background, dim, bright, float(level))
    if level >= settings.unstained_max_level:
        return out  # the threshold only splits acquired tissue: all of it is stained
    out.edge_threshold = background + settings.edge_level * span
    labels, n = ndimage.label((smooth > out.edge_threshold) & tissue)
    region = np.zeros_like(tissue)
    if n:
        sizes = np.bincount(labels.ravel())
        sizes[0] = 0
        region = ndimage.binary_fill_holes(labels == int(np.argmax(sizes))) & tissue
    out.bright_fraction = float(region.sum() / tissue.sum())
    if out.bright_fraction < settings.min_stained_fraction:
        return out  # too small to be where the stain was acquired: all tissue is stained
    out.split = True
    out.mask = region
    return out


def censor_mask(unstained: np.ndarray, pixel_um: float, settings: StructureSettings) -> np.ndarray:
    """Clean unstained tissue for censoring: open it and drop small pieces.

    Parameters
    ----------
    unstained
        Unstained tissue (tissue outside the stained region).
    pixel_um
        Mask pixel size in µm.
    settings
        ``unstained_opening_um`` and ``min_unstained_um2``.

    Returns
    -------
    numpy.ndarray
        Boolean mask of the unstained tissue used for censoring.
    """
    mask = unstained.copy()
    radius = _radius_px(settings.unstained_opening_um, pixel_um)
    if radius > 0:
        mask = opening(mask, disk(radius))
    return remove_small_objects(mask, max_size=_area_px(settings.min_unstained_um2, pixel_um))


@dataclass
class StructureMasks:
    """The masks of one sample and structure name.

    Parameters
    ----------
    sample_id
        Sample ID.
    name
        Structure name.
    grid
        The mask grid.
    tissue, stained, unstained, censor
        Boolean masks (see :data:`MASK_CHANNELS`). ``censor`` is what censors distances:
        after stage 2 it includes the censoring structures.
    region
        How the stained region was found (None for ready-made outlines).
    summary
        Areas and numbers for the report and tables.
    censoring_structures
        The censoring structures on the mask grid (see
        :mod:`anzu.structure_curation`), or None before stage 2.
    """

    sample_id: str
    name: str
    grid: MaskGrid
    tissue: np.ndarray
    stained: np.ndarray
    unstained: np.ndarray
    censor: np.ndarray
    region: StainedRegion | None = None
    summary: dict = field(default_factory=dict)
    censoring_structures: np.ndarray | None = None


def build_masks(
    sample_id: str,
    name: str,
    grid: MaskGrid,
    tissue: np.ndarray,
    stain: np.ndarray | None,
    settings: StructureSettings,
    stained_given: np.ndarray | None = None,
) -> StructureMasks:
    """Build the stained region, unstained tissue and censoring masks of one structure name.

    Parameters
    ----------
    sample_id
        Sample ID.
    name
        Structure name.
    grid
        The mask grid.
    tissue
        Tissue mask.
    stain
        The structure channel on the mask grid, or None for ready-made outlines (then all
        tissue counts as stained: there is no stain to tell otherwise).
    settings
        The structure name's settings.
    stained_given
        A stained region from a file (``stained_region``) on the mask grid, which replaces
        the one found in the stain; None to find it (or to use all tissue without a stain).

    Returns
    -------
    StructureMasks
        Masks and their areas.
    """
    region = None
    if stained_given is not None:
        stained = stained_given & tissue
    elif stain is None:
        stained = tissue.copy()
    else:
        region = stained_region(stain, tissue, grid.pixel_um, settings)
        stained = region.mask
    unstained = tissue & ~stained
    censor = censor_mask(unstained, grid.pixel_um, settings)
    area = grid.pixel_area_mm2
    tissue_mm2 = float(tissue.sum() * area)
    summary = {
        "mask_pixel_um": grid.pixel_um,
        "tissue_mm2": tissue_mm2,
        "stained_mm2": float(stained.sum() * area),
        "unstained_mm2": float(unstained.sum() * area),
        "unstained_fraction": float(unstained.sum() / tissue.sum()) if tissue.any() else None,
        "censor_mm2": float(censor.sum() * area),
        "stain_split": None if region is None else region.split,
        "bright_fraction": None if region is None else region.bright_fraction,
        "background": None if region is None else region.background,
        "dim": None if region is None else region.dim,
        "bright": None if region is None else region.bright,
        "dim_level": None if region is None else region.dim_level,
        "edge_threshold": None if region is None else region.edge_threshold,
        "stained_from_file": stained_given is not None,
    }
    return StructureMasks(sample_id, name, grid, tissue, stained, unstained, censor, region,
                          summary)  # fmt: skip


# ---- Mask files ---------------------------------------------------------------------------


def write_masks(path: Path, masks: StructureMasks) -> Path:
    """Write the masks as one OME-TIFF with a channel per mask (0 or 255).

    The pixel size is stored in the metadata, so the file opens at the right scale in Fiji,
    QuPath or napari; pixel (0, 0) is the top-left corner of the reference frame.

    Parameters
    ----------
    path
        Output file (``.ome.tif``).
    masks
        The masks.

    Returns
    -------
    Path
        The file written.
    """
    structures = masks.censoring_structures
    if structures is None:
        structures = np.zeros_like(masks.tissue)
    stack = np.stack([masks.tissue, masks.stained, masks.unstained, masks.censor, structures])
    stack = stack.astype(np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    metadata = {
        "axes": "CYX",
        "Channel": {"Name": list(MASK_CHANNELS)},
        "PhysicalSizeX": masks.grid.pixel_um,
        "PhysicalSizeXUnit": "µm",
        "PhysicalSizeY": masks.grid.pixel_um,
        "PhysicalSizeYUnit": "µm",
    }
    tifffile.imwrite(path, stack * 255, ome=True, metadata=metadata, compression="zlib",
                     photometric="minisblack")  # fmt: skip
    return path


def read_masks(path: Path) -> tuple[dict[str, np.ndarray], float]:
    """Read a mask file written by :func:`write_masks`.

    Parameters
    ----------
    path
        The mask file.

    Returns
    -------
    tuple
        The masks by name (boolean) and the mask pixel size in µm.

    Raises
    ------
    ValueError
        When the file does not have one channel per mask (:data:`MASK_CHANNELS`): the masks
        are read by their position, so another file would give wrong ones.
    """
    with tifffile.TiffFile(path) as tif:
        stack = tif.series[0].asarray()
        pixels = tifffile.xml2dict(tif.ome_metadata)["OME"]["Image"]["Pixels"]
    if stack.ndim != 3 or len(stack) != len(MASK_CHANNELS):
        raise ValueError(f"{path} holds an image of shape {stack.shape}, not the "
                         f"{len(MASK_CHANNELS)} channels of a mask file: "
                         f"{', '.join(MASK_CHANNELS)}")  # fmt: skip
    masks = {name: stack[i] > 0 for i, name in enumerate(MASK_CHANNELS)}
    return masks, float(pixels["PhysicalSizeX"])
