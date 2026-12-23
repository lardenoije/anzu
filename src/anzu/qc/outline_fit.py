"""Do cell outlines from a file belong to this image? A comparison with the nuclear stain.

Outlines read in the wrong units, or drawn on another version of the image (cropped, rotated,
downsampled), still cover pixels, so the measured intensities look plausible and nothing else
in a run would show the mistake. This check does: where the outlines are right, the nuclear
stain is bright where nuclei are drawn and dark around them.

In small windows spread over the cells, the nuclei are drawn as an image (1 inside, 0
outside) and compared with the nuclear stain by their correlation. Without nucleus outlines
the cells are drawn shrunk to half their width, because the nucleus normally lies in the
middle of its cell, and because whole cells in dense tissue leave no gaps to see. The
comparison is repeated with the drawing moved in every direction, up to
:data:`MAX_SHIFT_UM`, and averaged over the windows. For outlines that belong to the image the
correlation peaks at no shift. A peak elsewhere means displaced outlines, and no clear peak
means that they belong to something else.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import geopandas as gpd
import numpy as np
import shapely
from scipy.signal import fftconvolve

from anzu.geometry import polygon_centroids, rasterize_rings, rings_from_polygons
from anzu.io.images import TiledImage

#: Number of windows compared, and their side in µm.
N_WINDOWS: int = 40
WINDOW_UM: float = 100.0

#: The drawing is moved by up to this much in x and y, in µm.
MAX_SHIFT_UM: float = 15.0

#: Pixel size at which the comparison is made, in µm (or the image's own when larger).
COMPARE_UM: float = 0.5

#: Width of the shrunken cells relative to the cells, when there are no nucleus outlines.
CELL_CORE: float = 0.5


@dataclass(frozen=True)
class OutlineFit:
    """How well outlines follow the nuclear stain.

    Parameters
    ----------
    correlation
        Mean correlation between the drawn nuclei and the nuclear stain with the outlines
        where they are (about 0 for outlines that do not belong to the image), or None when
        nothing could be compared.
    best_correlation
        The highest mean correlation over all shifts.
    shift_um
        (x, y) shift of the outlines that gives it, in µm (x right, y down).
    n_windows
        Windows compared.
    used_nuclei
        True when nucleus outlines were drawn, False for shrunken cells.
    """

    correlation: float | None
    best_correlation: float | None
    shift_um: tuple[float, float] | None
    n_windows: int
    used_nuclei: bool

    @property
    def distance_um(self) -> float | None:
        """Length of the best shift, in µm."""
        return None if self.shift_um is None else float(np.hypot(*self.shift_um))

    def to_dict(self) -> dict:
        """Return the fit as plain values, for JSON files."""
        return asdict(self)

    @classmethod
    def from_dict(cls, values: dict) -> OutlineFit:
        """Rebuild a fit from :meth:`to_dict`.

        Parameters
        ----------
        values
            The plain values.

        Returns
        -------
        OutlineFit
            The fit.
        """
        shift = values["shift_um"]
        return cls(**{**values, "shift_um": None if shift is None else tuple(shift)})


def _correlation_map(stain: np.ndarray, drawn: np.ndarray, margin: int) -> np.ndarray | None:
    """Correlation between the stain and the drawing at every shift of up to ``margin`` pixels.

    Parameters
    ----------
    stain
        Nuclear stain of the window plus ``margin`` pixels on every side.
    drawn
        The drawn nuclei in the window (1 inside, 0 outside).
    margin
        Largest shift in pixels.

    Returns
    -------
    numpy.ndarray or None
        Pearson correlation per shift, shape (2 * margin + 1, 2 * margin + 1); entry
        (margin + dy, margin + dx) is for the drawing moved by (dx, dy) pixels. None when the
        drawing or the stain has no contrast.
    """
    n = drawn.size
    template = drawn - drawn.mean()
    # Sums of the stain, of its square and of its product with the drawing, for the window
    # under every shifted position of the drawing.
    ones = np.ones_like(template)
    product = fftconvolve(stain, template[::-1, ::-1], mode="valid")
    total = fftconvolve(stain, ones, mode="valid")
    squares = fftconvolve(stain * stain, ones, mode="valid")
    spread = squares - total * total / n  # n times the variance of the stain per position
    drawn_spread = float((template * template).sum())
    floor = 1e-6 * max(float(spread.max()), 1e-12)
    if drawn_spread == 0 or not (spread > floor).any():
        return None
    return np.where(spread > floor, product / np.sqrt(np.maximum(spread, floor) * drawn_spread), 0)


def measure_fit(image: TiledImage, pixel_um: float, cells: gpd.GeoDataFrame,
                nuclei: gpd.GeoDataFrame | None, seed: int = 0) -> OutlineFit:  # fmt: skip
    """Compare outlines with the nuclear stain of the image they were drawn on.

    Parameters
    ----------
    image
        The nuclear stain (a one-channel view).
    pixel_um
        Its pixel size in µm.
    cells, nuclei
        Outlines in µm from the image's top left corner; nuclei may be None.
    seed
        Seed for choosing the windows, so repeated checks agree.

    Returns
    -------
    OutlineFit
        Correlation where the outlines are, and the best one over all shifts.
    """
    geoms = (cells if nuclei is None else nuclei).geometry.to_numpy()
    geoms = geoms[~shapely.is_empty(geoms)]
    nothing = OutlineFit(None, None, None, 0, nuclei is not None)
    if len(geoms) == 0:
        return nothing
    centers = polygon_centroids(geoms)
    step = max(1, round(COMPARE_UM / pixel_um))  # image pixels per compared pixel
    size = round(WINDOW_UM / (step * pixel_um))
    margin = round(MAX_SHIFT_UM / (step * pixel_um))
    height, width = image.level_shape(0)
    tree = shapely.STRtree(geoms)
    rng = np.random.default_rng(seed)
    maps = []
    # Windows are centered on randomly chosen cells, so they lie in tissue, and dense regions
    # get more of them. Windows without contrast are replaced, up to a limit.
    for index in rng.permutation(len(geoms))[: 3 * N_WINDOWS]:
        col0, row0 = np.round(centers[index] / pixel_um).astype(int) - (size * step) // 2
        # A window that starts outside the image is moved inside it.
        col0 = int(np.clip(col0, 0, max(width - size * step, 0)))
        row0 = int(np.clip(row0, 0, max(height - size * step, 0)))
        pad = margin * step
        block = image.read(row0 - pad, row0 + size * step + pad, col0 - pad,
                           col0 + size * step + pad).astype(np.float64)  # fmt: skip
        side = size + 2 * margin
        stain = block.reshape(side, step, side, step).mean(axis=(1, 3))
        x0, y0 = col0 * pixel_um, row0 * pixel_um
        extent = size * step * pixel_um
        near = tree.query(shapely.box(x0, y0, x0 + extent, y0 + extent))
        xy, offsets = rings_from_polygons(geoms[near])
        if nuclei is None:
            middle = np.repeat(centers[near], np.diff(offsets), axis=0)
            xy = middle + CELL_CORE * (xy - middle)
        in_window = (xy - [x0, y0]) / (step * pixel_um)
        labels = rasterize_rings(in_window, offsets, np.arange(1, len(near) + 1), (size, size))
        result = _correlation_map(stain, (labels > 0).astype(np.float64), margin)
        if result is not None:
            maps.append(result)
        if len(maps) == N_WINDOWS:
            break
    if not maps:
        return nothing
    mean = np.mean(maps, axis=0)
    row, col = np.unravel_index(int(np.argmax(mean)), mean.shape)
    unit = step * pixel_um
    return OutlineFit(
        correlation=float(mean[margin, margin]),
        best_correlation=float(mean[row, col]),
        shift_um=(float((col - margin) * unit), float((row - margin) * unit)),
        n_windows=len(maps),
        used_nuclei=nuclei is not None,
    )
