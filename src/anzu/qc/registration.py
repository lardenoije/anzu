"""Registration check: how well the protein image lines up with the Xenium image.

Both datasets contain a DAPI image of the same tissue section. If the protein image is
registered correctly, the two DAPI images show the same nuclei at the same positions. This
check measures the remaining offset across the whole section:

1. **Tissue mask.** A low-resolution level of the Xenium DAPI is thresholded (Otsu's method)
   to find the tissue.
2. **Tiles.** Square tiles (default 100 µm) are placed on a grid over the tissue; tiles that
   are mostly tissue are kept, and at most ``max_tiles`` are chosen at random (seeded).
3. **Per tile.** The Xenium DAPI tile is read at full resolution. The matching protein DAPI
   tile is read directly (image on the reference grid) or resampled onto the same pixels
   through the affine matrix (affine placement). Both are smoothed slightly, windowed, and
   compared by phase correlation with sub-pixel precision (scikit-image), which gives the
   shift that best aligns them. After correcting that shift, the Pearson correlation of the
   two tiles says whether the measurement can be trusted ("reliable").
4. **Summary.** Median and 90th percentile shift over reliable tiles, and an affine fit to
   all tile shifts. The affine fit separates a constant offset (translation) from leftover
   rotation or scaling, which shift tiles by different amounts depending on where they are.

Sign convention: a tile's offset (dx, dy) is where the protein content sits relative to the
Xenium content, in µm (x right, y down). An offset of (+1, 0) means the protein image shows
the tissue 1 µm to the right of where the Xenium image shows it.
"""

from __future__ import annotations

import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from skimage.filters import gaussian, threshold_otsu, window
from skimage.measure import block_reduce
from skimage.morphology import closing, disk, remove_small_holes, remove_small_objects
from skimage.registration import phase_cross_correlation
from skimage.transform import AffineTransform, warp

from anzu.config import RegistrationQcConfig
from anzu.findings import Finding
from anzu.geometry import apply_affine, invert_affine, scale_matrix
from anzu.io.images import TiledImage

#: Columns of the per-tile table.
TILE_COLUMNS: tuple[str, ...] = (
    "sample_id", "center_x_um", "center_y_um", "dx_um", "dy_um", "shift_um",
    "r_aligned", "r_unaligned", "reliable", "note",
)  # fmt: skip


@dataclass
class RegistrationResult:
    """Registration check of one sample.

    Parameters
    ----------
    sample_id
        Sample ID.
    tiles
        One row per tile (see ``TILE_COLUMNS``).
    summary
        Shift statistics and the affine fit.
    findings
        Pass, warn and fail messages.
    overview
        Low-resolution Xenium DAPI image, for figures.
    overview_pixel_um
        Pixel size of ``overview`` in µm.
    tissue
        Tissue mask at the overview resolution.
    """

    sample_id: str
    tiles: pd.DataFrame
    summary: dict
    findings: list[Finding] = field(default_factory=list)
    overview: np.ndarray | None = None
    overview_pixel_um: float | None = None
    tissue: np.ndarray | None = None


# ---- Tissue and tiles ---------------------------------------------------------------------


def tissue_mask(image: np.ndarray, pixel_um: float) -> np.ndarray:
    """Find the tissue in a low-resolution DAPI image.

    The image is smoothed, log-transformed and thresholded with Otsu's method; pixels that
    are exactly zero (outside the scanned area or cropped) never count as tissue. Small
    specks are removed and small holes filled.

    Parameters
    ----------
    image
        Low-resolution DAPI image.
    pixel_um
        Its pixel size in µm (sets the size of the clean-up operations).

    Returns
    -------
    numpy.ndarray
        Boolean mask, True for tissue.
    """
    # Work at 2 µm per pixel or coarser: finer adds nothing for finding tissue and makes the
    # clean-up operations slow. The result is scaled back to the input size at the end.
    factor = max(1, int(np.floor(2.0 / pixel_um)))
    if factor > 1:
        small = tissue_mask(
            block_reduce(image.astype(np.float64), (factor, factor), np.mean), pixel_um * factor
        )
        big = np.repeat(np.repeat(small, factor, axis=0), factor, axis=1)
        return big[: image.shape[0], : image.shape[1]]
    data = image.astype(np.float64)
    valid = data > 0
    if not valid.any():
        return np.zeros(image.shape, bool)
    smooth = np.log1p(gaussian(data, sigma=max(5 / pixel_um, 0.5), preserve_range=True))
    mask = (smooth > threshold_otsu(smooth[valid])) & valid
    radius = max(round(10 / pixel_um), 1)  # 10 µm
    mask = closing(mask, disk(radius))
    area = max(int((50 / pixel_um) ** 2), 1)  # 50 × 50 µm
    mask = remove_small_objects(mask, max_size=area)
    return remove_small_holes(mask, max_size=area)


def choose_tiles(
    mask: np.ndarray,
    mask_pixel_um: float,
    extent_um: tuple[float, float],
    settings: RegistrationQcConfig,
) -> np.ndarray:
    """Place tiles on a grid over the tissue and choose up to ``max_tiles`` of them.

    Parameters
    ----------
    mask
        Tissue mask at low resolution.
    mask_pixel_um
        Pixel size of the mask in µm.
    extent_um
        (width, height) of the reference image in µm.
    settings
        Tile size, minimum tissue fraction, maximum number and seed.

    Returns
    -------
    numpy.ndarray
        Tile centers (x, y) in µm, shape (n, 2).
    """
    tile = settings.tile_um
    width, height = extent_um
    xs = np.arange(tile / 2, width - tile / 2 + 1e-9, tile)
    ys = np.arange(tile / 2, height - tile / 2 + 1e-9, tile)
    if len(xs) == 0 or len(ys) == 0:
        return np.empty((0, 2))
    cx, cy = (a.ravel() for a in np.meshgrid(xs, ys))

    # Fraction of tissue inside each tile, from an integral image of the mask.
    integral = np.pad(mask.astype(np.float64).cumsum(0).cumsum(1), ((1, 0), (1, 0)))

    def box(v0: np.ndarray, v1: np.ndarray, limit: int) -> tuple[np.ndarray, np.ndarray]:
        lo = np.clip(np.floor(v0 / mask_pixel_um).astype(int), 0, limit)
        hi = np.clip(np.ceil(v1 / mask_pixel_um).astype(int), 0, limit)
        return lo, np.maximum(hi, lo + 1)

    r0, r1 = box(cy - tile / 2, cy + tile / 2, mask.shape[0])
    c0, c1 = box(cx - tile / 2, cx + tile / 2, mask.shape[1])
    r1, c1 = np.minimum(r1, mask.shape[0]), np.minimum(c1, mask.shape[1])
    total = integral[r1, c1] - integral[r0, c1] - integral[r1, c0] + integral[r0, c0]
    fraction = total / np.maximum((r1 - r0) * (c1 - c0), 1)
    keep = np.flatnonzero(fraction >= settings.min_tissue_fraction)
    if len(keep) > settings.max_tiles:
        rng = np.random.default_rng(settings.seed)
        keep = np.sort(rng.choice(keep, settings.max_tiles, replace=False))
    return np.column_stack([cx[keep], cy[keep]])


# ---- One tile -------------------------------------------------------------------------------


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    """Pearson correlation of two arrays (NaN if either is constant).

    Parameters
    ----------
    a, b
        Arrays of the same shape.

    Returns
    -------
    float
        Correlation coefficient.
    """
    a, b = a.ravel() - a.mean(), b.ravel() - b.mean()
    denominator = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / denominator) if denominator > 0 else float("nan")


def _translate(image: np.ndarray, shift_yx: np.ndarray) -> np.ndarray:
    """Move image content by a sub-pixel amount, with cubic interpolation.

    Parameters
    ----------
    image
        2D image.
    shift_yx
        (dy, dx) in pixels; positive moves content down and right.

    Returns
    -------
    numpy.ndarray
        Shifted image; pixels moved in from outside repeat the edge values.
    """
    # warp reads the input at (output position + translation): use minus the shift.
    inverse = AffineTransform(translation=(-shift_yx[1], -shift_yx[0]))
    return warp(image, inverse, order=3, mode="edge", preserve_range=True)


def _refine_shift(
    reference: np.ndarray, moving: np.ndarray, start: np.ndarray, max_iterations: int = 12
) -> tuple[np.ndarray, np.ndarray | None, tuple[slice, slice]]:
    """Refine a shift to sub-pixel precision by least squares (Gauss-Newton).

    Model: ``reference ≈ gain × moving shifted by s + offset``, fitted on the central part
    of the tile (away from the edges, where shifted content is missing). The gain and offset
    absorb brightness differences between the two DAPI stains. Each iteration linearizes the
    model around the current shift using the image gradient and solves for the update.

    Parameters
    ----------
    reference, moving
        Smoothed tiles of the same shape.
    start
        Starting shift (dy, dx) in pixels, for example from phase correlation.
    max_iterations
        Maximum number of updates.

    Returns
    -------
    tuple
        (shift (dy, dx) that moves ``moving`` onto ``reference``, the shifted moving tile or
        None if the fit did not converge, the central region used).
    """
    margin = int(np.ceil(np.abs(start).max())) + 5
    inner = (slice(margin, -margin), slice(margin, -margin))
    if 2 * margin >= min(reference.shape) - 8:
        return start, None, inner
    r = reference[inner].ravel()
    shift = start.copy()
    moved = _translate(moving, shift)
    m = moved[inner].ravel()
    gain, offset = np.polyfit(m, r, 1) if m.std() > 0 else (1.0, 0.0)
    for _ in range(max_iterations):
        gy, gx = np.gradient(moved)
        m = moved[inner].ravel()
        # Derivative of the shifted image with respect to the shift is minus its gradient.
        jacobian = np.column_stack(
            [-gain * gy[inner].ravel(), -gain * gx[inner].ravel(), m, np.ones_like(m)]
        )
        residual = r - (gain * m + offset)
        update, *_ = np.linalg.lstsq(jacobian, residual, rcond=None)
        shift += update[:2]
        gain += update[2]
        offset += update[3]
        if np.abs(shift - start).max() > 3:  # ran away from the integer estimate
            return start, None, inner
        moved = _translate(moving, shift)
        if np.abs(update[:2]).max() < 1e-4:
            break
    return shift, moved, inner


def measure_tile(
    reference: np.ndarray, moving: np.ndarray, pixel_um: float, settings: RegistrationQcConfig
) -> dict:
    """Measure the offset between two DAPI tiles of the same region.

    Parameters
    ----------
    reference
        Xenium DAPI tile.
    moving
        Protein DAPI tile on the same pixel grid.
    pixel_um
        Pixel size of the tiles in µm.
    settings
        Smoothing and reliability thresholds.

    Returns
    -------
    dict
        ``dx_um``, ``dy_um``, ``shift_um`` (offset of the protein content), ``r_aligned``
        and ``r_unaligned`` (Pearson correlation after and before correcting the offset),
        ``reliable`` and ``note``.
    """
    sigma = settings.smooth_um / pixel_um
    ref = (
        gaussian(reference.astype(np.float64), sigma=sigma)
        if sigma > 0
        else reference.astype(np.float64)
    )
    mov = (
        gaussian(moving.astype(np.float64), sigma=sigma) if sigma > 0 else moving.astype(np.float64)
    )
    result = {"dx_um": np.nan, "dy_um": np.nan, "shift_um": np.nan, "r_aligned": np.nan,
              "r_unaligned": _pearson(ref, mov), "reliable": False, "note": ""}  # fmt: skip
    if ref.std() == 0 or mov.std() == 0:
        result["note"] = "no signal in one image"
        return result
    # A protein image cropped smaller than the Xenium image is zero where the Xenium DAPI
    # still has signal; such a tile cannot be compared. Pixels that are zero in both images
    # (for example areas the instrument did not scan) do not count.
    if ((moving == 0) & (reference > 0)).mean() > 0.2:
        result["note"] = "protein tile partly empty (cropped or outside the image)"
        return result

    # Step 1, integer shift: phase correlation of the windowed tiles. Robust to large
    # offsets, but the window (the same pattern in both tiles) biases sub-pixel estimates
    # toward zero, so only the nearest whole pixel is used.
    hann = window("hann", ref.shape)
    coarse, _, _ = phase_cross_correlation((ref - ref.mean()) * hann, (mov - mov.mean()) * hann)
    # Step 2, sub-pixel shift: least-squares fit of shift, gain and offset (no window).
    shift, aligned, inner = _refine_shift(ref, mov, np.asarray(coarse, dtype=np.float64))
    # The shift moves `moving` onto `reference`; the protein content sits at minus the shift.
    dy, dx = -shift[0] * pixel_um, -shift[1] * pixel_um
    r_aligned = _pearson(ref[inner], aligned[inner]) if aligned is not None else np.nan
    distance = float(np.hypot(dx, dy))
    result.update(dx_um=dx, dy_um=dy, shift_um=distance, r_aligned=r_aligned)
    if distance > settings.max_shift_um:
        result["note"] = f"shift above {settings.max_shift_um} µm"
    elif not r_aligned >= settings.min_correlation:
        result["note"] = f"correlation after alignment below {settings.min_correlation}"
    else:
        result["reliable"] = True
    return result


def protein_tile(
    protein: TiledImage,
    channel: int,
    matrix_px_to_um: np.ndarray,
    reference_pixel_um: float,
    y0: int,
    x0: int,
    size: int,
) -> np.ndarray:
    """Read the protein DAPI covering a reference tile, on the reference tile's pixels.

    Parameters
    ----------
    protein
        Protein image.
    channel
        Index of the protein DAPI channel.
    matrix_px_to_um
        Affine matrix from protein pixels to reference µm.
    reference_pixel_um
        Reference pixel size in µm.
    y0, x0
        Top-left pixel of the reference tile (reference level-0 pixels).
    size
        Tile side in reference pixels.

    Returns
    -------
    numpy.ndarray
        Protein DAPI tile of shape (size, size), as float.
    """
    on_grid = np.allclose(matrix_px_to_um, scale_matrix(reference_pixel_um))
    if on_grid:
        return protein.read(y0, y0 + size, x0, x0 + size, channel=channel).astype(np.float64)

    # Reference tile pixel (column j, row i) has its center at (x0 + j + 0.5, y0 + i + 0.5)
    # reference pixels. Map those centers to protein pixel coordinates, read the protein
    # region that covers them, and interpolate (bilinear) at the mapped positions.
    to_protein = invert_affine(matrix_px_to_um) @ scale_matrix(reference_pixel_um)
    corners = np.array([[x0, y0], [x0 + size, y0], [x0, y0 + size], [x0 + size, y0 + size]], float)
    mapped = apply_affine(to_protein, corners)
    px0, py0 = np.floor(mapped.min(axis=0)).astype(int) - 2
    px1, py1 = np.ceil(mapped.max(axis=0)).astype(int) + 2
    patch = protein.read(py0, py1, px0, px1, channel=channel).astype(np.float64)
    # skimage puts pixel centers at integer coordinates: shift by 0.5 on both sides.
    out_to_patch = (
        np.array([[1, 0, -px0 - 0.5], [0, 1, -py0 - 0.5], [0, 0, 1]])
        @ to_protein
        @ np.array([[1, 0, x0 + 0.5], [0, 1, y0 + 0.5], [0, 0, 1]])
    )
    return warp(patch, AffineTransform(matrix=out_to_patch), output_shape=(size, size), order=1,
                preserve_range=True, mode="constant", cval=0)  # fmt: skip


# ---- Affine fit -------------------------------------------------------------------------------


def fit_affine(centers: np.ndarray, offsets: np.ndarray, extent_points: np.ndarray) -> dict | None:
    """Fit an affine transform to tile offsets, to separate translation from rotation and scale.

    Model: the protein content of a tile centered at ``c`` sits at ``c + d = A @ (c, 1)``.
    The fit uses least squares, drops tiles whose residual is more than three median
    absolute deviations (and at least 0.5 µm) from the fit, and fits again.

    Parameters
    ----------
    centers
        Tile centers (x, y) in µm, shape (n, 2).
    offsets
        Measured offsets (dx, dy) in µm, shape (n, 2).
    extent_points
        Points spanning the tissue (for example all candidate tile centers), used to report
        the largest displacement caused by the non-translation part of the fit.

    Returns
    -------
    dict or None
        Translation at the tissue center, rotation (degrees), scale, the largest
        displacement implied by rotation and scale within the tissue (µm), the median
        residual (µm) and the number of tiles used; None with fewer than 6 tiles.
    """
    if len(centers) < 6:
        return None
    center = extent_points.mean(axis=0)
    x = np.column_stack([centers - center, np.ones(len(centers))])
    y = centers + offsets - center
    used = np.ones(len(centers), bool)
    for _ in range(2):
        coef, *_ = np.linalg.lstsq(x[used], y[used], rcond=None)
        residual = np.linalg.norm(x @ coef - y, axis=1)
        mad = np.median(np.abs(residual[used] - np.median(residual[used])))
        used = residual <= max(np.median(residual[used]) + 3 * 1.4826 * mad, 0.5)
        if used.sum() < 6:
            used[:] = True
            break
    linear = coef[:2].T  # 2 × 2 matrix acting on (x, y) column vectors
    translation = coef[2]
    rotation = np.degrees(np.arctan2(linear[1, 0] - linear[0, 1], linear[0, 0] + linear[1, 1]))
    scale = float(np.sqrt(abs(np.linalg.det(linear))))
    spread = (extent_points - center) @ (linear - np.eye(2)).T
    return {
        "translation_dx_um": float(translation[0]),
        "translation_dy_um": float(translation[1]),
        "rotation_deg": float(rotation),
        "scale": scale,
        "max_rotation_scale_displacement_um": float(np.linalg.norm(spread, axis=1).max()),
        "residual_median_um": float(np.median(residual[used])),
        "n_tiles_used": int(used.sum()),
    }


# ---- One sample ----------------------------------------------------------------------------------


#: Per-process state of the tile workers (set by _init_worker).
_WORKER: dict = {}


def _init_worker(
    reference: TiledImage,
    protein: TiledImage,
    channel: int,
    matrix: np.ndarray,
    pixel_um: float,
    size: int,
    settings: RegistrationQcConfig,
) -> None:
    """Keep the images and settings for the tiles this worker process measures.

    Parameters
    ----------
    reference, protein
        The two images. They open their files on the first read in each process.
    channel
        Protein DAPI channel index.
    matrix
        Protein pixels to reference µm.
    pixel_um
        Reference pixel size in µm.
    size
        Tile side in reference pixels.
    settings
        Registration settings.
    """
    _WORKER.update(
        reference=reference, protein=protein, channel=channel,
        matrix=matrix, pixel_um=pixel_um, size=size, settings=settings,
    )  # fmt: skip


def _measure_center(center: np.ndarray) -> dict:
    """Read and compare the two DAPI tiles around one tile center (in a worker).

    Parameters
    ----------
    center
        Tile center (x, y) in µm.

    Returns
    -------
    dict
        The tile's row of the result table.
    """
    w = _WORKER
    ps, size = w["pixel_um"], w["size"]
    x0 = round(center[0] / ps) - size // 2
    y0 = round(center[1] / ps) - size // 2
    ref_tile = w["reference"].read(y0, y0 + size, x0, x0 + size)
    mov_tile = protein_tile(w["protein"], w["channel"], w["matrix"], ps, y0, x0, size)
    row = measure_tile(ref_tile, mov_tile, ps, w["settings"])
    # Report the true center of the tile that was read (after rounding to pixels).
    row["center_x_um"] = (x0 + size / 2) * ps
    row["center_y_um"] = (y0 + size / 2) * ps
    return row


def check_registration(
    sample_id: str,
    reference: TiledImage,
    reference_pixel_um: float,
    protein: TiledImage,
    protein_dapi_channel: int,
    matrix_px_to_um: np.ndarray,
    settings: RegistrationQcConfig,
) -> RegistrationResult:
    """Run the registration check for one sample.

    Parameters
    ----------
    sample_id
        Sample ID.
    reference
        Xenium DAPI image.
    reference_pixel_um
        Its level-0 pixel size in µm.
    protein
        Protein image.
    protein_dapi_channel
        Index of the protein DAPI channel.
    matrix_px_to_um
        Affine matrix from protein pixels to reference µm (from the placement check).
    settings
        Tile and threshold settings.

    Returns
    -------
    RegistrationResult
        Per-tile table, summary and findings.
    """
    findings: list[Finding] = []

    def add(level: str, message: str) -> None:
        findings.append(Finding(level, "registration", message, sample_id))

    # Tissue mask on an overview level of the reference DAPI.
    level = reference.overview_level(2048)
    overview = reference.read_level(level)
    overview_px = reference_pixel_um * reference.downsample(level)[1]
    # Work at 2 µm per pixel or coarser: finer adds nothing for finding tissue and makes the
    # clean-up operations slow (small images have no low-resolution levels).
    factor = max(1, int(np.floor(2.0 / overview_px)))
    if factor > 1:
        overview = block_reduce(overview.astype(np.float64), (factor, factor), np.mean)
        overview_px *= factor
    mask = tissue_mask(overview, overview_px)
    h0, w0 = reference.level_shape(0)
    extent = (w0 * reference_pixel_um, h0 * reference_pixel_um)
    centers = choose_tiles(mask, overview_px, extent, settings)
    all_centers = choose_tiles(
        mask, overview_px, extent, settings.model_copy(update={"max_tiles": 10**9})
    )
    size = round(settings.tile_um / reference_pixel_um)

    job = (
        reference, protein, protein_dapi_channel,
        matrix_px_to_um, reference_pixel_um, size, settings,
    )  # fmt: skip
    workers = settings.n_workers or os.cpu_count() or 1
    if workers > 1 and len(centers) >= 64:
        # Separate processes: tile reading does not run in parallel within one process
        # (zarr serializes it), and starting a process costs about a second, so this only
        # pays off for larger runs.
        context = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(
            workers, mp_context=context, initializer=_init_worker, initargs=job
        ) as pool:
            rows = list(
                pool.map(_measure_center, centers, chunksize=max(1, len(centers) // (4 * workers)))
            )
    else:
        _init_worker(*job)
        rows = [_measure_center(c) for c in centers]
    tiles = pd.DataFrame(rows, columns=[c for c in TILE_COLUMNS if c != "sample_id"])
    tiles.insert(0, "sample_id", sample_id)

    reliable = tiles[tiles["reliable"]]
    n, n_ok = len(tiles), len(reliable)
    summary: dict = {
        "n_tiles": n,
        "n_reliable": n_ok,
        "fraction_reliable": n_ok / n if n else 0.0,
        "tile_um": settings.tile_um,
        "median_shift_um": float(reliable["shift_um"].median()) if n_ok else None,
        "p90_shift_um": float(reliable["shift_um"].quantile(0.9)) if n_ok else None,
        "max_shift_um": float(reliable["shift_um"].max()) if n_ok else None,
        "mean_dx_um": float(reliable["dx_um"].mean()) if n_ok else None,
        "mean_dy_um": float(reliable["dy_um"].mean()) if n_ok else None,
        "median_r_aligned": float(reliable["r_aligned"].median()) if n_ok else None,
        "median_r_unaligned": float(tiles["r_unaligned"].median()) if n else None,
    }
    affine = fit_affine(
        reliable[["center_x_um", "center_y_um"]].to_numpy(),
        reliable[["dx_um", "dy_um"]].to_numpy(),
        all_centers if len(all_centers) else reliable[["center_x_um", "center_y_um"]].to_numpy(),
    )
    summary["affine"] = affine

    # Findings, with the thresholds used.
    if n == 0:
        add("fail", "no tissue tiles found; check the Xenium DAPI image")
    elif n_ok == 0:
        add("fail", f"none of {n} tiles gave a reliable measurement (the DAPI images do not match)")
    else:
        median, p90 = summary["median_shift_um"], summary["p90_shift_um"]
        text = (
            f"median offset {median:.2f} µm, 90th percentile {p90:.2f} µm over {n_ok} reliable "
            f"tiles of {settings.tile_um:g} µm (mean dx {summary['mean_dx_um']:+.2f}, "
            f"dy {summary['mean_dy_um']:+.2f} µm; warn above {settings.warn_median_um} µm, "
            f"fail above {settings.fail_median_um} µm)"
        )
        if median > settings.fail_median_um:
            add("fail", text)
        elif median > settings.warn_median_um:
            add("warn", text)
        else:
            add("pass", text)
        if p90 > settings.warn_p90_um:
            add(
                "warn",
                f"10% of tiles are offset by more than {p90:.2f} µm (warn above "
                f"{settings.warn_p90_um} µm): the registration is off locally",
            )
        fraction = summary["fraction_reliable"]
        add(
            "warn" if fraction < settings.min_reliable_fraction else "pass",
            f"{n_ok} of {n} tiles ({fraction:.0%}) gave a reliable measurement "
            f"(warn below {settings.min_reliable_fraction:.0%})",
        )
        if affine is not None:
            text = (
                f"affine fit: rotation {affine['rotation_deg']:+.4f}°, scale "
                f"{affine['scale']:.5f}; these move parts of the tissue by up to "
                f"{affine['max_rotation_scale_displacement_um']:.2f} µm "
                f"relative to the center (warn above {settings.warn_p90_um} µm)"
            )
            level_ = (
                "warn"
                if affine["max_rotation_scale_displacement_um"] > settings.warn_p90_um
                else "pass"
            )
            add(level_, text)

    return RegistrationResult(sample_id, tiles, summary, findings, overview, overview_px, mask)
