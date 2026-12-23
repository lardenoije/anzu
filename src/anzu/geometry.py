"""Geometry: centroids, the pixel convention and coordinate transforms.

Coordinate frames used in anzu:

- **Reference frame (µm).** Micrometers, origin at the top-left corner of the reference
  (Xenium morphology) image, x to the right, y down. All coordinates anzu stores are in this
  frame unless a name ends in ``_px``.
- **Image pixel frame (px).** Pixel units of one image, origin at the top-left corner of
  pixel (0, 0). Pixel (row i, column j) covers [j, j+1) × [i, i+1) and has its center at
  (j + 0.5, i + 0.5). A pixel belongs to a cell if its center lies inside the cell polygon.

The link between a protein image's pixel frame and the reference frame is a 3 × 3 affine
matrix ``M`` acting on column vectors (x, y, 1):

    [x_um, y_um, 1]^T = M @ [x_px, y_px, 1]^T

For an image on the reference grid, ``M`` is a pure scaling by the pixel size.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import shapely


def polygon_centroids(polygons: Sequence[shapely.Geometry] | np.ndarray) -> np.ndarray:
    """Compute area-weighted polygon centroids.

    These are the true centroids of the polygons, not bounding-box centers or the average
    of the vertices.

    Parameters
    ----------
    polygons
        Shapely polygons (any coordinate frame).

    Returns
    -------
    numpy.ndarray
        Array of shape (n, 2) with (x, y) in the polygons' frame; NaN for empty geometries.
    """
    geoms = np.asarray(polygons, dtype=object)
    centroids = shapely.centroid(geoms)
    xy = np.full((len(geoms), 2), np.nan)
    valid = ~shapely.is_empty(centroids)
    xy[valid] = shapely.get_coordinates(centroids[valid])
    return xy


def scale_matrix(pixel_size_um: float) -> np.ndarray:
    """Affine matrix from pixels to µm for an image on the reference grid.

    Parameters
    ----------
    pixel_size_um
        Pixel size in µm per pixel.

    Returns
    -------
    numpy.ndarray
        3 × 3 matrix mapping (x_px, y_px, 1) to (x_um, y_um, 1).
    """
    return np.diag([pixel_size_um, pixel_size_um, 1.0])


def apply_affine(matrix: np.ndarray, xy: np.ndarray) -> np.ndarray:
    """Apply a 3 × 3 affine matrix to points.

    Parameters
    ----------
    matrix
        3 × 3 affine matrix acting on column vectors (x, y, 1).
    xy
        Points of shape (n, 2).

    Returns
    -------
    numpy.ndarray
        Transformed points of shape (n, 2).
    """
    xy = np.asarray(xy, dtype=np.float64)
    return xy @ matrix[:2, :2].T + matrix[:2, 2]


def invert_affine(matrix: np.ndarray) -> np.ndarray:
    """Invert a 3 × 3 affine matrix.

    Parameters
    ----------
    matrix
        Affine matrix (last row 0, 0, 1).

    Returns
    -------
    numpy.ndarray
        The inverse matrix, mapping back the other way.
    """
    return np.linalg.inv(matrix)


def transform_geometries(geometries: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """Apply an affine matrix to shapely geometries (for example cell outlines).

    Parameters
    ----------
    geometries
        Array of shapely geometries.
    matrix
        3 × 3 affine matrix.

    Returns
    -------
    numpy.ndarray
        Array of transformed geometries.
    """
    return shapely.transform(
        np.asarray(geometries, dtype=object), lambda c: apply_affine(matrix, c)
    )


def pixel_centers(rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
    """Pixel-frame coordinates of pixel centers.

    Parameters
    ----------
    rows, cols
        Row (i) and column (j) indices.

    Returns
    -------
    numpy.ndarray
        Array of shape (n, 2) with (x, y) = (j + 0.5, i + 0.5).
    """
    return np.column_stack([np.asarray(cols) + 0.5, np.asarray(rows) + 0.5])


def image_footprint(shape_yx: tuple[int, int], matrix: np.ndarray) -> shapely.Polygon:
    """Outline of an image in another frame.

    Parameters
    ----------
    shape_yx
        (height, width) of the image in pixels.
    matrix
        Affine matrix from the image's pixel frame to the target frame.

    Returns
    -------
    shapely.Polygon
        The image rectangle [0, width] × [0, height] in the target frame.
    """
    h, w = shape_yx
    corners = np.array([[0, 0], [w, 0], [w, h], [0, h]], dtype=np.float64)
    return shapely.Polygon(apply_affine(matrix, corners))


def read_affine_csv(
    path: Path, kind: str = "um", reference_pixel_size_um: float | None = None
) -> np.ndarray:
    """Read a 3 × 3 affine matrix and return it as protein pixels to reference µm.

    Parameters
    ----------
    path
        CSV file with three rows of three numbers, no header.
    kind
        ``"um"``: the file maps protein pixels to reference µm. ``"xenium_explorer"``: the
        file maps protein pixels to reference image pixels (Xenium Explorer's image
        alignment file), so it is multiplied by the reference pixel size.
    reference_pixel_size_um
        Pixel size of the reference image, needed for ``"xenium_explorer"``.

    Returns
    -------
    numpy.ndarray
        3 × 3 matrix mapping (x_px, y_px, 1) of the protein image to (x_um, y_um, 1).

    Raises
    ------
    ValueError
        If the file is not a valid affine matrix.
    """
    matrix = np.loadtxt(path, delimiter=",", dtype=np.float64, ndmin=2)
    if matrix.shape != (3, 3):
        raise ValueError(f"{path}: expected a 3 x 3 matrix, found shape {matrix.shape}")
    if not np.allclose(matrix[2], [0, 0, 1]):
        raise ValueError(f"{path}: the last row of an affine matrix must be 0, 0, 1")
    if abs(np.linalg.det(matrix[:2, :2])) < 1e-12:
        raise ValueError(f"{path}: the matrix is singular (it collapses the image)")
    if kind == "xenium_explorer":
        if reference_pixel_size_um is None:
            raise ValueError("the xenium_explorer format needs the reference pixel size")
        matrix = scale_matrix(reference_pixel_size_um) @ matrix
    elif kind != "um":
        raise ValueError(f"unknown transform format {kind!r}")
    return matrix


def matrix_pixel_size(matrix: np.ndarray) -> float:
    """Pixel size implied by an affine matrix (geometric mean of its two scale factors).

    Parameters
    ----------
    matrix
        Affine matrix from pixels to µm.

    Returns
    -------
    float
        Side length in µm of a pixel-sized square after transformation (square root of the
        area scaling).
    """
    return float(np.sqrt(abs(np.linalg.det(matrix[:2, :2]))))


def rings_from_polygons(polygons: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Flatten polygon outlines into one vertex array plus ring offsets.

    Only the exterior ring of each polygon is used (cell and nucleus outlines have no holes).
    Empty polygons give empty rings, so ring ``k`` always belongs to polygon ``k``.

    Parameters
    ----------
    polygons
        Array of shapely polygons (may contain empty polygons).

    Returns
    -------
    xy : numpy.ndarray
        All vertices, shape (n_vertices, 2), as (x, y) in the polygons' units.
    offsets : numpy.ndarray
        Ring ``k`` is ``xy[offsets[k]:offsets[k + 1]]``; length ``len(polygons) + 1``.
    """
    polygons = np.asarray(polygons, dtype=object)
    rings = shapely.get_exterior_ring(polygons)
    xy, owner = shapely.get_coordinates(rings, return_index=True)
    counts = np.bincount(owner, minlength=len(polygons))
    return xy, np.r_[0, np.cumsum(counts)].astype(np.int64)


def rasterize_rings(
    xy: np.ndarray,
    offsets: np.ndarray,
    labels: np.ndarray,
    shape: tuple[int, int],
) -> np.ndarray:
    """Draw polygon rings into a label image with the pixel-center rule.

    Pixel (row i, column j) gets the label of a ring when its center (j + 0.5, i + 0.5) lies
    inside the ring (even-odd rule). This is a vectorized scan-line algorithm: for every
    pixel row it finds where the ring's edges cross the line through the pixel centers,
    sorts the crossings, and fills the pixels between each pair. A center exactly on a left
    edge counts as inside and one exactly on a right edge as outside, so two outlines that
    share an edge never claim the same pixel.

    Several rings may share a label (they are then filled as one shape, so a ring inside
    another ring of the same label becomes a hole). Where rings of different labels overlap,
    the pixel gets the higher label.

    Parameters
    ----------
    xy
        Vertices (x, y) in pixel units of the output image, shape (n, 2). Rings may be
        closed (last vertex equal to the first) or open; the closing edge is added either way.
    offsets
        Ring ``k`` is ``xy[offsets[k]:offsets[k + 1]]``.
    labels
        Label of each ring, positive integers, length ``len(offsets) - 1``.
    shape
        (height, width) of the output image in pixels. Parts of rings outside it are cut off.

    Returns
    -------
    numpy.ndarray
        Label image of dtype int32, 0 where no ring covers the pixel center.
    """
    height, width = shape
    out = np.zeros(height * width, dtype=np.int32)
    xy = np.asarray(xy, dtype=np.float64)
    offsets = np.asarray(offsets, dtype=np.int64)
    labels = np.asarray(labels, dtype=np.int32)
    lengths = np.diff(offsets)
    if len(xy) == 0 or height == 0 or width == 0:
        return out.reshape(shape)

    # Edges: each vertex to the next vertex of its own ring, the last back to the first.
    ring_of_vertex = np.repeat(np.arange(len(lengths)), lengths)
    start = np.arange(len(xy))
    end = start + 1
    nonempty = lengths > 0
    end[offsets[1:][nonempty] - 1] = offsets[:-1][nonempty]
    x1, y1 = xy[start, 0], xy[start, 1]
    x2, y2 = xy[end, 0], xy[end, 1]
    edge_label = labels[ring_of_vertex]
    sloped = y1 != y2  # horizontal edges never cross a scan line
    x1, y1, x2, y2, edge_label = x1[sloped], y1[sloped], x2[sloped], y2[sloped], edge_label[sloped]

    # An edge crosses the scan line through row i's centers (y = i + 0.5) when
    # min(y1, y2) <= i + 0.5 < max(y1, y2). The half-open rule counts a vertex once, which
    # keeps the number of crossings per ring and row even.
    row_first = np.clip(np.ceil(np.minimum(y1, y2) - 0.5), 0, height).astype(np.int64)
    row_stop = np.clip(np.ceil(np.maximum(y1, y2) - 0.5), 0, height).astype(np.int64)
    n_rows = np.maximum(row_stop - row_first, 0)
    if n_rows.sum() == 0:
        return out.reshape(shape)
    edge = np.repeat(np.arange(len(n_rows)), n_rows)
    rows = row_first[edge] + np.arange(n_rows.sum()) - np.repeat(np.cumsum(n_rows) - n_rows, n_rows)
    yc = rows + 0.5
    xc = x1[edge] + (yc - y1[edge]) * (x2[edge] - x1[edge]) / (y2[edge] - y1[edge])
    lab = edge_label[edge]

    # Sort crossings by label, row and x; consecutive pairs then enclose the inside.
    order = np.lexsort((xc, rows, lab))
    xc, rows, lab = xc[order], rows[order], lab[order]
    if len(xc) % 2 or np.any(lab[0::2] != lab[1::2]) or np.any(rows[0::2] != rows[1::2]):
        raise ValueError("rings produced an odd number of crossings on a scan line")
    left, right, rows, lab = xc[0::2], xc[1::2], rows[0::2], lab[0::2]

    # Pixel j lies inside when left <= j + 0.5 < right.
    col_first = np.clip(np.ceil(left - 0.5), 0, width).astype(np.int64)
    col_stop = np.clip(np.ceil(right - 0.5), 0, width).astype(np.int64)
    n_cols = np.maximum(col_stop - col_first, 0)
    run = np.repeat(np.arange(len(n_cols)), n_cols)
    flat = (
        (rows * width + col_first)[run]
        + np.arange(n_cols.sum())
        - np.repeat(np.cumsum(n_cols) - n_cols, n_cols)
    )
    # Runs are in increasing label order, and numpy keeps the last write to a repeated
    # index, so overlapping pixels end up with the higher label.
    out[flat] = lab[run]
    return out.reshape(shape)
