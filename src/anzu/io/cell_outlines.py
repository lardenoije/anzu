"""Ready-made cell outlines: GeoJSON files (as QuPath exports cells) and label images.

Used for samples without transcriptomics, whose cells come from a segmentation made before
anzu. Whatever the file, the result has the form of :func:`anzu.io.xenium.read_boundaries`
(one row per outline, with ``cell_id``, ``degenerate`` and the polygon in µm), so every later
step treats the cells like Xenium's.

**GeoJSON.** QuPath writes each cell as a feature with an ``id`` (a unique text that stays the
same when the cells are exported again), the cell outline in ``geometry``, the nucleus in
``nucleusGeometry`` when there is one, and the kind of object in ``properties.objectType``
(``cell``, ``detection``, ``annotation``). Coordinates are pixels of the full-resolution
image, with the origin at the top left corner of the first pixel, the same convention as
anzu's. Plain GeoJSON from other programs works too.

**Label images.** Each cell is the set of pixels with its number. The outline follows the
pixel edges, so drawing it again with anzu's pixel-center rule gives back exactly the same
pixels.
"""

from __future__ import annotations

import gzip
import json
import re
import zipfile
from collections.abc import Iterator
from dataclasses import dataclass, field
from itertools import count
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely

from anzu.config import CellsConfig
from anzu.io.images import TiledImage

#: Object kinds that can be cells, best first. When a file has several kinds (for example the
#: cells and the annotation they were detected in), only the first kind present is used.
OBJECT_KINDS: tuple[str, ...] = ("cell", "detection", "other")

#: Feature IDs written by QuPath before 0.4: the same text for every object of a kind.
_OLD_QUPATH_IDS: dict[str, str] = {
    "PathCellObject": "cell", "PathDetectionObject": "detection",
    "PathAnnotationObject": "other",
}  # fmt: skip

#: Rows of a label image read at a time.
_STRIP_ROWS: int = 1024

#: Labels turned into polygons at a time (keeps the memory for the pixel rows small).
_LABELS_PER_CHUNK: int = 20_000


@dataclass
class OutlineSet:
    """Cell and nucleus outlines read from a file, in µm of the reference frame.

    Parameters
    ----------
    cells
        One row per cell, indexed by ``cell_id``, with columns ``cell_id``, ``degenerate``
        and ``geometry`` (µm; empty for outlines without area).
    nuclei
        One row per nucleus in the same form, with ``cell_id`` naming the cell it belongs
        to, or None without nuclei.
    ids_from_file
        True when the cell IDs come from the file, also when some cells have none there and
        got a new ID (``no_id_1`` and so on; a note says how many). False when the file has
        no IDs at all and the cells were numbered in file order.
    notes
        Things worth telling the user, in plain language.
    """

    cells: gpd.GeoDataFrame
    nuclei: gpd.GeoDataFrame | None
    ids_from_file: bool
    notes: list[str] = field(default_factory=list)


# ---- GeoJSON ------------------------------------------------------------------------------


def read_text(path: Path) -> str:
    """Read a GeoJSON file as text, also when it is compressed (``.gz`` or ``.zip``).

    Parameters
    ----------
    path
        The file. A ``.zip`` must hold one file, as QuPath writes it.

    Returns
    -------
    str
        The text.

    Raises
    ------
    ValueError
        If a ``.zip`` holds several files.
    """
    path = Path(path)
    if path.suffix.lower() == ".gz":
        with gzip.open(path, "rt", encoding="utf-8") as f:
            return f.read()
    if path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as archive:
            names = [n for n in archive.namelist()
                     if not n.endswith("/") and not n.startswith("__MACOSX")]  # fmt: skip
            if len(names) != 1:
                raise ValueError(f"{path.name} holds {len(names)} files; expected one GeoJSON file")
            return archive.read(names[0]).decode("utf-8")
    return path.read_text(encoding="utf-8")


def iter_features(text: str) -> Iterator[dict]:
    """Go through the features of a GeoJSON text one at a time.

    A QuPath export with measurements can be more than a gigabyte, of which anzu needs only
    the outlines. Decoding feature by feature keeps one feature in memory at a time instead
    of all of them.

    Parameters
    ----------
    text
        A FeatureCollection, a list of features (QuPath without the FeatureCollection
        option), or a single feature or geometry.

    Yields
    ------
    dict
        One feature; a bare geometry is wrapped into one.

    Raises
    ------
    ValueError
        If the text is not valid JSON (for example a file cut off during copying).
    """
    body = text.lstrip()
    start = None
    if body.startswith("["):
        start = 1
    elif body.startswith("{"):
        # The list of a FeatureCollection; the first "features" that is followed by a list.
        found = re.search(r'"features"\s*:\s*\[', body)
        start = None if found is None else found.end()
    if start is None:
        data = json.loads(body)
        if not isinstance(data, dict):
            raise ValueError("no GeoJSON features")
        yield data if data.get("type") == "Feature" else {"type": "Feature", "geometry": data}
        return
    decoder = json.JSONDecoder()
    separator = re.compile(r"[\s,]*")
    position = separator.match(body, start).end()
    while position < len(body) and body[position] != "]":
        feature, position = decoder.raw_decode(body, position)
        if isinstance(feature, dict):
            yield feature
        position = separator.match(body, position).end()
    if position >= len(body):
        raise ValueError("the list of features has no end; the file is probably incomplete")


def _outer_ring(geometry: dict | None) -> np.ndarray | None:
    """Return the outer ring of a GeoJSON polygon, or of the largest part of a MultiPolygon.

    Parameters
    ----------
    geometry
        A GeoJSON geometry.

    Returns
    -------
    numpy.ndarray or None
        Vertices (x, y) in the file's units, closed or not as in the file; None for other
        geometries (points, lines) and for a missing one.
    """
    if not geometry or not geometry.get("coordinates"):
        return None
    if geometry.get("type") == "Polygon":
        rings = [geometry["coordinates"][0]]
    elif geometry.get("type") == "MultiPolygon":
        rings = [part[0] for part in geometry["coordinates"] if part]
    else:
        return None
    arrays = [np.asarray(ring, dtype=np.float64)[:, :2] for ring in rings if len(ring)]
    if not arrays:
        return None
    return arrays[0] if len(arrays) == 1 else max(arrays, key=_ring_area)


def _ring_area(ring: np.ndarray) -> float:
    """Area enclosed by a ring (shoelace formula), in squared units of its coordinates."""
    x, y = ring[:, 0], ring[:, 1]
    return 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def polygons_from_rings(rings: list[np.ndarray | None], scale: float) -> np.ndarray:
    """Make polygons from rings, repairing crossing outlines and emptying those without area.

    Parameters
    ----------
    rings
        Vertices (x, y) per outline, or None for a missing one.
    scale
        Factor from the rings' units to µm.

    Returns
    -------
    numpy.ndarray
        One shapely polygon per ring, in µm. A ring with fewer than three distinct vertices
        or no area gives an empty polygon; an outline that crosses itself is repaired and
        its largest part kept.
    """
    geoms = np.full(len(rings), shapely.Polygon(), dtype=object)
    usable = [i for i, r in enumerate(rings) if r is not None and len(np.unique(r, axis=0)) >= 3]
    if usable:
        closed = [r if np.array_equal(r[0], r[-1]) else np.vstack([r, r[:1]])
                  for r in (rings[i] for i in usable)]  # fmt: skip
        ends = np.r_[0, np.cumsum([len(r) for r in closed])]
        geoms[usable] = shapely.from_ragged_array(
            shapely.GeometryType.POLYGON, np.concatenate(closed) * scale,
            offsets=(ends, np.arange(len(usable) + 1)),
        )  # fmt: skip
    for i in np.flatnonzero(~shapely.is_valid(geoms)):
        parts = [p for p in shapely.get_parts(shapely.make_valid(geoms[i]))
                 if p.geom_type in ("Polygon", "MultiPolygon")]  # fmt: skip
        parts = [q for p in parts for q in shapely.get_parts(p)]
        geoms[i] = (shapely.Polygon(max(parts, key=shapely.area).exterior) if parts
                    else shapely.Polygon())  # fmt: skip
    geoms[shapely.area(geoms) <= 0] = shapely.Polygon()
    return geoms


def _frame(cell_ids: np.ndarray, geoms: np.ndarray, by_cell: bool) -> gpd.GeoDataFrame:
    """Build the outline table that every cell source returns.

    Parameters
    ----------
    cell_ids
        The cell of each outline.
    geoms
        Polygons in µm (empty for outlines without area).
    by_cell
        Index the table by cell ID (for cell outlines).

    Returns
    -------
    geopandas.GeoDataFrame
        Columns ``cell_id``, ``degenerate`` and ``geometry``.
    """
    ids = np.asarray(cell_ids, dtype=object)
    table = gpd.GeoDataFrame({"cell_id": ids, "degenerate": shapely.is_empty(geoms)},
                             geometry=list(geoms))  # fmt: skip
    if by_cell:
        table.index = pd.Index(ids, name="cell_id")
    return table


def _is_blank(identifier: object) -> bool:
    """Whether an ID from a file is no ID: null, NaN, or text that is empty or only spaces.

    Parameters
    ----------
    identifier
        The value in the file. Text such as ``"nan"`` counts as an ID, because a program may
        have given that name on purpose.

    Returns
    -------
    bool
        True when there is no ID.
    """
    if isinstance(identifier, float) and np.isnan(identifier):
        return True
    return identifier is None or str(identifier).strip() == ""


def _fill_missing_ids(ids: list[str | None], taken: set[str]) -> tuple[list[str], list[str]]:
    """Give the cells without an ID a new one, and leave the other IDs as they are.

    The IDs in the file link the cells to the user's other data, so they must survive when
    a few cells have none. The new names cannot be mistaken for IDs of the file.

    Parameters
    ----------
    ids
        ID per cell in file order, None where the file has none.
    taken
        Names that the file uses and a new ID must not repeat.

    Returns
    -------
    tuple
        All IDs in the same order, and the new ones among them: ``no_id_1``, ``no_id_2`` and
        so on in file order, skipping names in ``taken``.
    """
    free = (name for k in count(1) if (name := f"no_id_{k}") not in taken)
    filled = [next(free) if i is None else i for i in ids]
    return filled, [new for old, new in zip(ids, filled, strict=True) if old is None]


def _kind_and_id(feature: dict) -> tuple[str, str | None]:
    """Kind of object and ID of a feature.

    Parameters
    ----------
    feature
        A GeoJSON feature.

    Returns
    -------
    tuple
        One of :data:`OBJECT_KINDS` (or QuPath's own name for kinds that are never cells,
        such as ``tmaCore``), and the feature's ``id`` or its ``cell_id`` property as text
        (None when both are missing or blank).
    """
    properties = feature.get("properties") or {}
    identifier = feature.get("id")
    kind = properties.get("objectType")
    if identifier in _OLD_QUPATH_IDS:
        kind, identifier = _OLD_QUPATH_IDS[identifier], None
    if _is_blank(identifier):
        identifier = properties.get("cell_id")
    if kind in (None, "annotation"):
        kind = "other"
    return kind, None if _is_blank(identifier) else str(identifier)


def read_geojson_outlines(path: Path, scale: float) -> OutlineSet:
    """Read cell outlines, and the nuclei of QuPath cells, from a GeoJSON file.

    Parameters
    ----------
    path
        The file (``.geojson``, ``.json``, or either in a ``.gz`` or ``.zip``).
    scale
        Factor from the file's coordinates to µm: the image's pixel size (µm per pixel), or
        1 for coordinates in µm.

    Returns
    -------
    OutlineSet
        Cells in file order, nuclei, and notes. Cells without an ID in a file that has IDs
        get a new one (``no_id_1`` and so on); without any IDs, cells are numbered from 1.

    Raises
    ------
    ValueError
        If the file is not valid GeoJSON or has no polygons.
    """
    by_kind: dict[str, list[tuple]] = {}
    try:
        for feature in iter_features(read_text(path)):
            ring = _outer_ring(feature.get("geometry"))
            if ring is None:
                continue
            kind, identifier = _kind_and_id(feature)
            nucleus = _outer_ring(feature.get("nucleusGeometry"))
            by_kind.setdefault(kind, []).append((identifier, ring, nucleus))
    except (ValueError, TypeError, IndexError, OSError) as err:
        raise ValueError(f"{Path(path).name} is not a readable GeoJSON file: {err}") from err
    used = next((k for k in OBJECT_KINDS if k in by_kind), None)
    if used is None:
        raise ValueError(f"{Path(path).name} has no polygons to use as cells")
    # Names used anywhere in the file, also by objects that are left out (such as annotations).
    taken = {r[0] for rows in by_kind.values() for r in rows if r[0] is not None}
    rows = by_kind.pop(used)
    notes = []
    if by_kind:
        left = sum(map(len, by_kind.values()))
        notes.append(f"{left:,} other object(s) in the file, such as annotations, are not cells "
                     "and are left out")  # fmt: skip
    ids = [r[0] for r in rows]
    from_file = any(i is not None for i in ids)
    if not from_file:
        ids = [str(k) for k in range(1, len(rows) + 1)]
        notes.append("the file has no cell IDs, so the cells are numbered in file order; the "
                     "numbers can change when the file is exported again")  # fmt: skip
    elif None in ids:
        ids, new = _fill_missing_ids(ids, taken)
        # First and last, not "to": a name in between can be an ID of the file.
        what = (f"has no ID in the file and got a new one ({new[0]})" if len(new) == 1
                else f"have no ID in the file and got new ones (first {new[0]}, last "
                f"{new[-1]})")  # fmt: skip
        notes.append(f"{len(new):,} of {len(ids):,} cells {what}; the other cells keep theirs. "
                     "The new IDs can change when the file is exported again")  # fmt: skip
    ids = np.asarray(ids, dtype=object)
    cells = _frame(ids, polygons_from_rings([r[1] for r in rows], scale), by_cell=True)
    nuclei = None
    has = np.asarray([r[2] is not None for r in rows])
    if has.any():
        rings = [r[2] for r in rows if r[2] is not None]
        nuclei = _frame(ids[has], polygons_from_rings(rings, scale), by_cell=False)
    return OutlineSet(cells, nuclei, from_file, notes)


# ---- Label images -------------------------------------------------------------------------


def label_runs(image: TiledImage) -> np.ndarray:
    """Describe a label image as horizontal runs of pixels with the same label.

    The image is read in strips of whole rows, so a run is never cut and the image is never
    in memory as a whole.

    Parameters
    ----------
    image
        Label image; 0 is background.

    Returns
    -------
    numpy.ndarray
        One row per run: label, row, first column, last column plus one (pixels).
    """
    height, width = image.level_shape(0)
    parts = []
    for y0 in range(0, height, _STRIP_ROWS):
        y1 = min(y0 + _STRIP_ROWS, height)
        block = image.read(y0, y1, 0, width)
        # A run starts in the first column and wherever the label changes along the row.
        change = np.ones(block.shape, dtype=bool)
        change[:, 1:] = block[:, 1:] != block[:, :-1]
        rows, cols = np.nonzero(change)
        labels = block[rows, cols].astype(np.int64)
        # It ends where the next run of the same row starts, or at the image's edge.
        stops = np.r_[cols[1:], 0]
        stops[np.r_[rows[1:] != rows[:-1], True]] = width
        keep = labels != 0
        parts.append(np.column_stack([labels, rows + y0, cols, stops])[keep])
    return np.concatenate(parts) if parts else np.zeros((0, 4), np.int64)


def read_mask_outlines(path: Path, pixel_um: float, shape: tuple[int, int]) -> tuple:
    """Turn a label image into outlines along the pixel edges.

    Parameters
    ----------
    path
        Label image (TIFF) with whole numbers; 0 is background.
    pixel_um
        Pixel size in µm.
    shape
        Expected (height, width) in pixels: that of the protein image.

    Returns
    -------
    tuple
        The labels in increasing order, one polygon (µm) per label, and how many labels
        consist of separate parts (only the largest part is kept).

    Raises
    ------
    ValueError
        If the image has another size, no whole numbers, or fewer than two labels.
    """
    image = TiledImage(Path(path))
    if image.level_shape(0) != tuple(shape):
        h, w = image.level_shape(0)
        raise ValueError(f"{Path(path).name} is {w} × {h} px but the protein image is "
                         f"{shape[1]} × {shape[0]} px; a mask must be on the protein image's "
                         "pixels")  # fmt: skip
    if not np.issubdtype(image.dtype, np.integer):
        raise ValueError(f"{Path(path).name} holds {image.dtype} values; a label image needs "
                         "whole numbers")  # fmt: skip
    runs = label_runs(image)
    runs = runs[np.argsort(runs[:, 0], kind="stable")]
    labels, first = np.unique(runs[:, 0], return_index=True)
    if len(labels) < 2:
        raise ValueError(f"{Path(path).name} has {len(labels)} label(s) besides 0; a label image "
                         "gives every cell its own number")  # fmt: skip
    ends = np.r_[first[1:], len(runs)]
    geoms = np.empty(len(labels), dtype=object)
    for a in range(0, len(labels), _LABELS_PER_CHUNK):
        b = min(a + _LABELS_PER_CHUNK, len(labels))
        part = runs[first[a] : ends[b - 1]]
        boxes = shapely.box(part[:, 2], part[:, 1], part[:, 3], part[:, 1] + 1)
        owner = np.repeat(np.arange(b - a), ends[a:b] - first[a:b])
        # Each label's rows of pixels, merged into one shape; simplify(0) then drops the
        # vertices in the middle of straight edges.
        stacks = shapely.multipolygons(boxes, indices=owner)
        geoms[a:b] = shapely.simplify(shapely.union_all(stacks[:, None], axis=1), 0)
    several = np.flatnonzero(shapely.get_type_id(geoms) == shapely.GeometryType.MULTIPOLYGON)
    for i in several:
        geoms[i] = max(shapely.get_parts(geoms[i]), key=shapely.area)
    # Cells have no holes in anzu (pixels enclosed by a cell count as part of it).
    geoms = shapely.polygons(shapely.get_exterior_ring(geoms))
    geoms = shapely.transform(geoms, lambda xy: xy * pixel_um)
    return labels, geoms, len(several)


# ---- Nuclei and cells ----------------------------------------------------------------------


def assign_nuclei(cells: gpd.GeoDataFrame, nuclei: np.ndarray) -> np.ndarray:
    """Find the cell each nucleus lies in.

    Parameters
    ----------
    cells
        Cell outlines (µm).
    nuclei
        Nucleus polygons (µm).

    Returns
    -------
    numpy.ndarray
        Position of the cell in ``cells`` for each nucleus, or -1 when its middle (a point
        that is certain to lie inside the nucleus) is in no cell.
    """
    owner = np.full(len(nuclei), -1, dtype=np.int64)
    tree = shapely.STRtree(cells.geometry.to_numpy())
    which, cell = tree.query(shapely.point_on_surface(nuclei), predicate="intersects")
    # Where cell outlines overlap, the first of them gets the nucleus: with the matches in
    # decreasing cell order, the last one written is the first cell.
    order = np.argsort(-cell, kind="stable")
    owner[which[order]] = cell[order]
    return owner


def read_outlines_for(config: CellsConfig, pixel_um: float, shape: tuple[int, int]) -> OutlineSet:
    """Read the cells of a sample from the files named in its ``cells`` section.

    Parameters
    ----------
    config
        The ``cells`` section.
    pixel_um
        Pixel size of the protein image in µm.
    shape
        (height, width) of the protein image in pixels.

    Returns
    -------
    OutlineSet
        Cells and nuclei in µm.

    Raises
    ------
    ValueError
        If a file is missing or cannot be used.
    """
    for path in config.paths:
        if not Path(path).is_file():
            raise ValueError(f"file not found: {path}")
    extra = None  # nuclei from a second file, not yet assigned to cells
    if config.polygons is not None:
        scale = pixel_um if config.units == "image_px" else 1.0
        result = read_geojson_outlines(config.polygons, scale)
        if config.nucleus_polygons is not None:
            extra = read_geojson_outlines(config.nucleus_polygons, scale).cells.geometry.to_numpy()
    else:
        labels, geoms, split = read_mask_outlines(config.mask, pixel_um, shape)
        notes = []
        if split:
            notes.append(f"{split:,} cells of the mask consist of separate parts; the largest "
                         "part is used")  # fmt: skip
        cells = _frame(labels.astype(str), geoms, by_cell=True)
        result = OutlineSet(cells, None, True, notes)
        if config.nucleus_mask is not None:
            _, extra, _ = read_mask_outlines(config.nucleus_mask, pixel_um, shape)
    if extra is not None:
        extra = extra[~shapely.is_empty(extra)]
        owner = assign_nuclei(result.cells, extra)
        outside = int((owner < 0).sum())
        if outside:
            result.notes.append(f"{outside:,} of {len(extra):,} nuclei lie in no cell and are "
                                "left out")  # fmt: skip
        ids = result.cells["cell_id"].to_numpy()[owner[owner >= 0]]
        result.nuclei = _frame(ids, extra[owner >= 0], by_cell=False)
    return result
