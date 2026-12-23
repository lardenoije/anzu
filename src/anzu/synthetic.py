"""Synthetic test data: a miniature Xenium output folder and a matching protein image.

anzu's standard tests use no real data. Instead, this module generates small datasets in
code, with fixed random seeds, whose correct answers are known:

- :func:`make_layout` places cells (polygons) and their nuclei on a jittered grid.
- :func:`write_xenium` writes a folder with the same files and schema as a Xenium Onboard
  Analysis (XOA) 2.0 or later output folder, readable by ``spatialdata_io.xenium``:
  ``experiment.xenium``, ``cells.zarr.zip``, ``cells.parquet``, ``cell_boundaries.parquet``,
  ``nucleus_boundaries.parquet``, ``transcripts.parquet``, ``cell_feature_matrix.h5`` and
  ``morphology_focus/morphology_focus_0000.ome.tif``.
- :func:`write_protein_image` writes a multichannel protein OME-TIFF (Open Microscopy
  Environment TIFF) on the same pixel grid, as an image registered to the Xenium DAPI would
  be. Each protein channel has one constant value per cell compartment, so the correct
  per-cell means are known exactly. Optional artifacts (a registration shift, 8-bit
  saturation, tiling, a cropped region) let tests check that anzu detects them.

Coordinate conventions (the same as everywhere in anzu):

- Micrometers (µm) in the reference frame: origin at the top-left corner of the reference
  image, x to the right, y down.
- Pixel (row i, column j) covers [j, j+1) × [i, i+1) in pixel units and has its center at
  (j + 0.5, i + 0.5). A pixel belongs to a cell if its center lies inside the cell polygon.
  Polygon vertices in µm divided by the pixel size (µm per pixel) give pixel units.

The pixel size used here (0.2125 µm, the size Xenium uses) is only a default for generating
synthetic data. anzu itself always reads pixel sizes from metadata.
"""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass, field
from pathlib import Path

import h5py  # installed with anndata; used to write the 10x HDF5 count matrix format
import numpy as np
import pandas as pd
import pyarrow as pa
import shapely
import tifffile
import zarr
from skimage.filters import gaussian

#: Default pixel size of the synthetic Xenium images, in µm per pixel.
DEFAULT_PIXEL_SIZE_UM: float = 0.2125

#: Default Xenium software version written to ``experiment.xenium``.
DEFAULT_XENIUM_VERSION: str = "xenium-3.1.0.4"


# ---- Cell types: what each synthetic cell expresses -------------------------------------


@dataclass(frozen=True)
class CellType:
    """Expression profile of one synthetic cell type.

    Parameters
    ----------
    name
        Cell type name.
    rna_means
        Mean transcript count per cell for the genes this type expresses. Genes not listed
        get the background rate of :func:`write_xenium`.
    protein_levels
        Intensity level (in 16-bit units, before per-cell variation) for the protein
        channels this type expresses. Channels not listed get the negative level of
        :func:`write_protein_image`.
    """

    name: str
    rna_means: dict[str, float]
    protein_levels: dict[str, float]


#: Four cell types with marker genes and matching proteins, so that RNA and protein agree
#: for the shared markers (PTPRC and CD45, CD68 and CD68, KRT8 and PanCK, VIM and Vimentin).
DEFAULT_CELL_TYPES: tuple[CellType, ...] = (
    CellType("epithelial", {"EPCAM": 8, "KRT8": 10}, {"PanCK": 5000}),
    CellType("macrophage", {"CD68": 8, "CD163": 6, "PTPRC": 4}, {"CD68": 4000, "CD45": 3000}),
    CellType("t_cell", {"CD3E": 8, "PTPRC": 6}, {"CD3": 4000, "CD45": 4000}),
    CellType("fibroblast", {"COL1A1": 10, "VIM": 8}, {"Vimentin": 4500}),
)

#: Gene panel of the synthetic Xenium dataset (MKI67 and ACTB are not type-specific).
DEFAULT_GENES: tuple[str, ...] = (
    "EPCAM", "KRT8", "CD68", "CD163", "PTPRC", "CD3E", "COL1A1", "VIM", "MKI67", "ACTB",
)  # fmt: skip

#: Control features, as in real Xenium panels: (feature name, feature type).
DEFAULT_CONTROLS: tuple[tuple[str, str], ...] = (
    ("NegControlProbe_00001", "Negative Control Probe"),
    ("NegControlProbe_00002", "Negative Control Probe"),
    ("NegControlCodeword_0001", "Negative Control Codeword"),
    ("UnassignedCodeword_0001", "Unassigned Codeword"),
)


@dataclass(frozen=True)
class ProteinChannel:
    """One channel of the synthetic protein image.

    Parameters
    ----------
    name
        Channel name, as written to the OME metadata.
    compartment
        Where the protein sits: ``"nucleus"`` (signal only in the nucleus), ``"cytoplasm"``
        (only outside the nucleus) or ``"cell"`` (the whole cell, the same value in both).
    """

    name: str
    compartment: str


#: Channels of the synthetic protein image. DAPI is handled separately (it copies the Xenium
#: DAPI image, so that registration can be checked). Ki67 is nuclear and positive in a random
#: subset of cells of every type.
DEFAULT_PROTEIN_CHANNELS: tuple[ProteinChannel, ...] = (
    ProteinChannel("CD45", "cell"),
    ProteinChannel("CD68", "cytoplasm"),
    ProteinChannel("CD3", "cell"),
    ProteinChannel("PanCK", "cytoplasm"),
    ProteinChannel("Vimentin", "cytoplasm"),
    ProteinChannel("Ki67", "nucleus"),
)


# ---- Layout -----------------------------------------------------------------------------


@dataclass(frozen=True)
class CellLayout:
    """Cells and nuclei of a synthetic tissue section, in µm.

    Parameters
    ----------
    cell_ids
        Xenium-style cell IDs (for example ``"aaabaaaa-1"``), one per cell.
    cell_types
        Cell type name per cell.
    cell_polygons_um
        Closed polygon per cell: an array of shape (n_vertices + 1, 2) holding (x, y) in µm,
        with the first vertex repeated at the end.
    nucleus_polygons_um
        Closed nucleus polygon per cell, or None for a cell without a nucleus.
    width_um, height_um
        Size of the imaged area in µm.
    """

    cell_ids: np.ndarray
    cell_types: np.ndarray
    cell_polygons_um: list[np.ndarray]
    nucleus_polygons_um: list[np.ndarray | None]
    width_um: float
    height_um: float

    @property
    def n_cells(self) -> int:
        """Number of cells."""
        return len(self.cell_ids)


def xenium_cell_ids(n_cells: int, dataset_suffix: int = 1, first_prefix: int = 65536) -> np.ndarray:
    """Make cell IDs in the Xenium string format.

    Xenium stores each cell ID as two unsigned 32-bit integers (a prefix and a dataset
    suffix). The prefix is written as 8 hexadecimal digits shifted to the letters a to p
    (0 becomes "a", 15 becomes "p"), followed by "-" and the suffix: "aaabaaaa-1".

    Parameters
    ----------
    n_cells
        Number of IDs.
    dataset_suffix
        The number after the dash. Two datasets generated with the same suffix and size get
        identical IDs, as two real Xenium runs can.
    first_prefix
        Prefix of the first cell; the others follow consecutively.

    Returns
    -------
    numpy.ndarray
        Array of strings, one ID per cell.
    """
    prefixes = np.arange(first_prefix, first_prefix + n_cells, dtype=np.uint64).astype(np.uint32)
    shifts = np.array([28, 24, 20, 16, 12, 8, 4, 0], dtype=np.uint32)
    nibbles = (prefixes[:, None] >> shifts) & 0xF  # 8 hexadecimal digits per prefix
    letters = (nibbles + ord("a")).astype(np.uint8).view("S8").ravel().astype("U8")
    return np.char.add(letters, f"-{dataset_suffix}")


def _star_polygon(
    center: np.ndarray, radius: float, n_vertices: int, jitter: float, rng: np.random.Generator
) -> np.ndarray:
    """Make a closed, star-shaped polygon around a center.

    Vertices sit at evenly spaced angles, with radii varying by up to ``jitter`` (as a
    fraction of the radius). Because every angle has exactly one vertex, the polygon never
    intersects itself.

    Parameters
    ----------
    center
        (x, y) of the center, in µm.
    radius
        Mean distance of the vertices from the center, in µm.
    n_vertices
        Number of distinct vertices.
    jitter
        Relative variation of the vertex radii (0.1 means ±10%).
    rng
        Random number generator.

    Returns
    -------
    numpy.ndarray
        Array of shape (n_vertices + 1, 2) with (x, y) in µm; the first vertex is repeated
        at the end, as in Xenium's boundary files.
    """
    angles = np.linspace(0, 2 * np.pi, n_vertices, endpoint=False)
    radii = radius * (1 + rng.uniform(-jitter, jitter, n_vertices))
    xy = center + np.column_stack([radii * np.cos(angles), radii * np.sin(angles)])
    return np.vstack([xy, xy[:1]])


def make_layout(
    n_rows: int = 8,
    n_cols: int = 8,
    spacing_um: float = 12.0,
    margin_um: float = 8.0,
    fraction_without_nucleus: float = 0.0,
    cell_types: tuple[CellType, ...] = DEFAULT_CELL_TYPES,
    dataset_suffix: int = 1,
    seed: int = 0,
) -> CellLayout:
    """Place cells and nuclei on a jittered grid.

    Each grid position gets one cell: a 12-sided star-shaped polygon with a radius of 33% to
    40% of the grid spacing, and a nucleus of about 45% of the cell radius near its center.
    These sizes guarantee that cells never overlap and nuclei always lie inside their cell.

    Parameters
    ----------
    n_rows, n_cols
        Grid size; the number of cells is ``n_rows * n_cols``.
    spacing_um
        Distance between grid positions, in µm.
    margin_um
        Empty border around the grid, in µm (so the image has background on all sides).
    fraction_without_nucleus
        Fraction of cells (chosen at random) that get no nucleus.
    cell_types
        Cell types to assign; each cell gets one at random.
    dataset_suffix
        Suffix of the Xenium cell IDs (see :func:`xenium_cell_ids`).
    seed
        Seed of the random number generator, so the layout is reproducible.

    Returns
    -------
    CellLayout
        The cells, nuclei and image size.
    """
    rng = np.random.default_rng(seed)
    n_cells = n_rows * n_cols
    cell_polygons, nucleus_polygons = [], []
    for row in range(n_rows):
        for col in range(n_cols):
            center = margin_um + (np.array([col, row]) + 0.5) * spacing_um
            center = center + rng.uniform(-0.03, 0.03, 2) * spacing_um
            radius = rng.uniform(0.33, 0.40) * spacing_um
            cell_polygons.append(_star_polygon(center, radius, 12, 0.1, rng))
            nucleus_center = center + rng.uniform(-0.1, 0.1, 2) * radius
            nucleus_polygons.append(_star_polygon(nucleus_center, 0.45 * radius, 10, 0.1, rng))
    without = rng.random(n_cells) < fraction_without_nucleus
    nucleus_polygons = [None if w else p for w, p in zip(without, nucleus_polygons, strict=True)]
    type_names = np.array([t.name for t in cell_types])
    return CellLayout(
        cell_ids=xenium_cell_ids(n_cells, dataset_suffix),
        cell_types=type_names[rng.integers(0, len(cell_types), n_cells)],
        cell_polygons_um=cell_polygons,
        nucleus_polygons_um=nucleus_polygons,
        width_um=2 * margin_um + n_cols * spacing_um,
        height_um=2 * margin_um + n_rows * spacing_um,
    )


# ---- Rasterization (the generator's own reference implementation) -------------------------


def rasterize(polygons_px: list[np.ndarray | None], shape: tuple[int, int]) -> np.ndarray:
    """Rasterize polygons into a label image with the pixel-center rule.

    Pixel (row i, column j) gets label k + 1 if its center (j + 0.5, i + 0.5) lies strictly
    inside polygon k; 0 means background. This is a slow but simple reference used only to
    generate test data. It uses shapely's point-in-polygon test and does not share code with
    anzu's own rasterizer, so the two can be checked against each other.

    Parameters
    ----------
    polygons_px
        Polygons in pixel units, as (x, y) arrays; None entries are skipped (their label is
        not used).
    shape
        (height, width) of the label image, in pixels.

    Returns
    -------
    numpy.ndarray
        Label image of dtype uint32.
    """
    labels = np.zeros(shape, dtype=np.uint32)
    for k, poly in enumerate(polygons_px):
        if poly is None:
            continue
        x0, y0 = np.floor(poly.min(axis=0)).astype(int)
        x1, y1 = np.ceil(poly.max(axis=0)).astype(int)
        x0, y0 = max(x0, 0), max(y0, 0)
        x1, y1 = min(x1, shape[1]), min(y1, shape[0])
        cols, rows = np.meshgrid(np.arange(x0, x1), np.arange(y0, y1))
        inside = shapely.contains_xy(shapely.Polygon(poly), cols + 0.5, rows + 0.5)
        labels[rows[inside], cols[inside]] = k + 1
    return labels


# ---- Image writing --------------------------------------------------------------------------


def _downsample2(image: np.ndarray) -> np.ndarray:
    """Halve the width and height of a (channels, y, x) image by averaging 2 × 2 blocks.

    Parameters
    ----------
    image
        Image of shape (c, y, x).

    Returns
    -------
    numpy.ndarray
        Image of shape (c, y // 2, x // 2), same dtype.
    """
    c, h, w = image.shape
    cropped = image[:, : h // 2 * 2, : w // 2 * 2].astype(np.float64)
    blocks = cropped.reshape(c, h // 2, 2, w // 2, 2).mean(axis=(2, 4))
    return np.round(blocks).astype(image.dtype)


def write_ome_tiff(
    path: Path,
    image: np.ndarray,
    channel_names: list[str],
    pixel_size_um: float,
    tile_px: int = 256,
    min_level_px: int = 64,
) -> None:
    """Write a tiled, pyramidal OME-TIFF, the layout anzu expects from real data.

    Level 0 holds the full resolution; each further level (stored as a sub-resolution of
    level 0) halves the width and height, until the image is smaller than ``min_level_px``.

    Parameters
    ----------
    path
        Output file, normally ending in ``.ome.tif``.
    image
        Image of shape (channels, y, x).
    channel_names
        One name per channel, written to the OME metadata.
    pixel_size_um
        Size of a level-0 pixel, in µm (written as PhysicalSizeX and PhysicalSizeY).
    tile_px
        Tile width and height in pixels (a multiple of 16).
    min_level_px
        Stop adding pyramid levels when the smaller side drops below this size.
    """
    levels = [image]
    while min(levels[-1].shape[1:]) // 2 >= min_level_px:
        levels.append(_downsample2(levels[-1]))
    metadata = {
        "axes": "CYX",
        "Channel": {"Name": list(channel_names)},
        "PhysicalSizeX": pixel_size_um,
        "PhysicalSizeXUnit": "µm",
        "PhysicalSizeY": pixel_size_um,
        "PhysicalSizeYUnit": "µm",
    }
    options = {"tile": (tile_px, tile_px), "compression": "zlib", "photometric": "minisblack"}
    path.parent.mkdir(parents=True, exist_ok=True)
    with tifffile.TiffWriter(path, bigtiff=True, ome=True) as tif:
        tif.write(levels[0], subifds=len(levels) - 1, metadata=metadata, **options)
        for level in levels[1:]:
            tif.write(level, subfiletype=1, metadata=None, **options)


# ---- Xenium folder ------------------------------------------------------------------------


@dataclass
class XeniumTruth:
    """What :func:`write_xenium` wrote, for tests to compare against.

    Parameters
    ----------
    path
        The Xenium output folder.
    layout
        Cells and nuclei in µm.
    pixel_size_um
        Pixel size of the morphology image, in µm per pixel.
    cell_labels, nucleus_labels
        Label images (cell k has label k + 1; nucleus labels follow the order of the cells
        that have a nucleus), shape (height, width).
    dapi
        The morphology DAPI image, shape (height, width), uint16.
    counts
        Transcript counts per cell (rows, in cell order) and feature (columns), counting only
        transcripts with quality value (qv) of 20 or more, as Xenium does.
    centroids_um
        Polygon centroid (x, y) of each cell, in µm.
    """

    path: Path
    layout: CellLayout
    pixel_size_um: float
    cell_labels: np.ndarray
    nucleus_labels: np.ndarray
    dapi: np.ndarray
    counts: pd.DataFrame
    centroids_um: np.ndarray = field(repr=False)

    @property
    def image_shape(self) -> tuple[int, int]:
        """(height, width) of the morphology image, in pixels."""
        return self.dapi.shape


def _sample_points_in_polygon(
    polygon: shapely.Polygon, n: int, rng: np.random.Generator
) -> np.ndarray:
    """Draw points uniformly inside a polygon by rejection sampling.

    Parameters
    ----------
    polygon
        The polygon, in µm.
    n
        Number of points.
    rng
        Random number generator.

    Returns
    -------
    numpy.ndarray
        Array of shape (n, 2) with (x, y) in µm.
    """
    x0, y0, x1, y1 = polygon.bounds
    points = np.empty((0, 2))
    while len(points) < n:
        candidates = rng.uniform([x0, y0], [x1, y1], size=(2 * n + 10, 2))
        keep = shapely.contains_xy(polygon, candidates[:, 0], candidates[:, 1])
        points = np.vstack([points, candidates[keep]])
    return points[:n]


def _make_dapi(
    nucleus_labels: np.ndarray, rng: np.random.Generator, background: float = 150.0
) -> np.ndarray:
    """Make a textured DAPI image from nucleus labels.

    Nuclei get a per-nucleus brightness plus fine texture (chromatin-like noise), the
    background gets smooth low-level noise, and everything is blurred slightly. The texture
    matters: registration quality control (QC) compares DAPI images by their fine structure.

    Parameters
    ----------
    nucleus_labels
        Nucleus label image (0 is background).
    rng
        Random number generator.
    background
        Mean background intensity.

    Returns
    -------
    numpy.ndarray
        uint16 image with the same shape as ``nucleus_labels``.
    """
    n_nuclei = int(nucleus_labels.max())
    brightness = np.concatenate([[0.0], 2500 * rng.lognormal(0, 0.25, n_nuclei)])
    texture = gaussian(rng.normal(0, 1, nucleus_labels.shape), sigma=1.5)
    texture /= texture.std()
    image = brightness[nucleus_labels] * (1 + 0.25 * texture) * (nucleus_labels > 0)
    smooth_noise = gaussian(rng.normal(0, 1, nucleus_labels.shape), sigma=4)
    image += background * (1 + 2 * smooth_noise / smooth_noise.std() * 0.1)
    image = gaussian(image, sigma=0.8, preserve_range=True)
    return np.clip(np.round(image), 0, 65535).astype(np.uint16)


def _write_10x_h5(path: Path, counts: pd.DataFrame, feature_types: dict[str, str]) -> None:
    """Write a cell-by-feature count table in the 10x Genomics HDF5 matrix format.

    The format stores the matrix as features × cells in compressed sparse column (CSC)
    layout: for each cell (column), the row indices and values of its non-zero counts.

    Parameters
    ----------
    path
        Output ``.h5`` file.
    counts
        Counts with cells as rows (index = cell IDs) and features as columns.
    feature_types
        Feature type per feature name (for example "Gene Expression").
    """
    matrix = counts.to_numpy().T  # features × cells
    data, indices, indptr = [], [], [0]
    for col in range(matrix.shape[1]):
        nonzero = np.flatnonzero(matrix[:, col])
        indices.append(nonzero)
        data.append(matrix[nonzero, col])
        indptr.append(indptr[-1] + len(nonzero))
    names = np.array(counts.columns, dtype="S")
    with h5py.File(path, "w") as f:
        group = f.create_group("matrix")
        group["barcodes"] = np.array(counts.index, dtype="S")
        group["data"] = np.concatenate(data).astype(np.uint32)
        group["indices"] = np.concatenate(indices).astype(np.int64)
        group["indptr"] = np.array(indptr, dtype=np.int64)
        group["shape"] = np.array(matrix.shape, dtype=np.int32)
        features = group.create_group("features")
        features["id"] = names
        features["name"] = names
        features["feature_type"] = np.array([feature_types[n] for n in counts.columns], dtype="S")
        features["genome"] = np.array([b"Unknown"] * len(names))
        features["_all_tag_keys"] = np.array([b"genome"])


def _write_cells_zarr(
    path: Path,
    layout: CellLayout,
    summary: np.ndarray,
    cell_labels: np.ndarray,
    nucleus_labels: np.ndarray,
    has_nucleus: np.ndarray,
    dataset_suffix: int,
) -> None:
    """Write ``cells.zarr.zip`` in the XOA 2.0 or later layout.

    Contents: ``cell_id`` (prefix and suffix per cell), ``cell_summary`` (one row per cell),
    ``masks/0`` and ``masks/1`` (nucleus and cell label images) and
    ``polygon_sets/{0,1}/cell_index`` (the cell that owns each nucleus or cell polygon).
    Real XOA writes zarr format 2, so this does too.

    Parameters
    ----------
    path
        Output ``cells.zarr.zip``.
    layout
        Cells and nuclei.
    summary
        Array of shape (n_cells, 8) for ``cell_summary``.
    cell_labels, nucleus_labels
        Label images.
    has_nucleus
        Boolean per cell.
    dataset_suffix
        Suffix of the cell IDs.
    """
    prefixes = np.array([_prefix_from_id(cid) for cid in layout.cell_ids], dtype=np.uint32)
    cell_id = np.column_stack([prefixes, np.full(layout.n_cells, dataset_suffix, np.uint32)])
    store = zarr.storage.ZipStore(path, mode="w")
    root = zarr.open_group(store, mode="w", zarr_format=2)
    root.create_array("cell_id", data=cell_id)
    # Attributes are passed at creation: a zip archive cannot overwrite entries afterwards.
    column_names = [
        "cell_centroid_x", "cell_centroid_y", "cell_area", "nucleus_centroid_x",
        "nucleus_centroid_y", "nucleus_area", "z_level", "nucleus_count",
    ]  # fmt: skip
    root.create_array("cell_summary", data=summary, attributes={"column_names": column_names})
    masks = root.create_group("masks")
    masks.create_array("0", data=nucleus_labels, chunks=(256, 256))
    masks.create_array("1", data=cell_labels, chunks=(256, 256))
    polygon_sets = root.create_group("polygon_sets")
    polygon_sets.create_group("0").create_array(
        "cell_index", data=np.flatnonzero(has_nucleus).astype(np.uint32)
    )
    polygon_sets.create_group("1").create_array(
        "cell_index", data=np.arange(layout.n_cells, dtype=np.uint32)
    )
    store.close()


def _prefix_from_id(cell_id: str) -> int:
    """Convert the letter part of a Xenium cell ID back to its integer prefix.

    Parameters
    ----------
    cell_id
        ID such as "aaabaaaa-1".

    Returns
    -------
    int
        The 32-bit prefix.
    """
    letters = cell_id.split("-")[0]
    return int("".join(f"{ord(c) - ord('a'):x}" for c in letters), 16)


def _boundaries_table(
    cell_ids: np.ndarray, polygons: list[np.ndarray | None], cell_id_type: pd.ArrowDtype | str
) -> pd.DataFrame:
    """Build a Xenium boundary table: one row per polygon vertex.

    Parameters
    ----------
    cell_ids
        Owning cell ID per polygon.
    polygons
        Closed polygons in µm (None entries are skipped).
    cell_id_type
        Column type for the cell IDs.

    Returns
    -------
    pandas.DataFrame
        Columns ``cell_id``, ``vertex_x``, ``vertex_y`` (µm) and ``label_id`` (the polygon's
        position + 1, matching the label images).
    """
    rows = []
    label = 0
    for cid, poly in zip(cell_ids, polygons, strict=True):
        if poly is None:
            continue
        label += 1
        rows.append(
            pd.DataFrame(
                {
                    "cell_id": cid,
                    "vertex_x": poly[:, 0].astype(np.float32),
                    "vertex_y": poly[:, 1].astype(np.float32),
                    "label_id": np.uint32(label),
                }
            )
        )
    table = pd.concat(rows, ignore_index=True)
    table["cell_id"] = table["cell_id"].astype(cell_id_type)
    return table


def write_xenium(
    layout: CellLayout,
    path: Path,
    pixel_size_um: float = DEFAULT_PIXEL_SIZE_UM,
    genes: tuple[str, ...] = DEFAULT_GENES,
    cell_types: tuple[CellType, ...] = DEFAULT_CELL_TYPES,
    background_rate: float = 0.3,
    n_unassigned: int = 200,
    version: str = DEFAULT_XENIUM_VERSION,
    run_name: str = "synthetic_run",
    seed: int = 0,
) -> XeniumTruth:
    """Write a miniature Xenium output folder for a layout.

    Transcripts are drawn per cell: each gene's count is Poisson-distributed with the cell
    type's mean (or ``background_rate`` for genes the type does not express), and each
    transcript gets a random position inside the cell. Five percent of transcripts get a
    low quality value (qv 10) and are therefore left out of the count matrix, as in real
    Xenium output. Control probes and unassigned codewords are added at low rates, and
    ``n_unassigned`` transcripts are placed outside cells.

    Parameters
    ----------
    layout
        Cells and nuclei, from :func:`make_layout`.
    path
        Output folder (created if needed).
    pixel_size_um
        Pixel size of the morphology image, in µm per pixel.
    genes
        Gene panel.
    cell_types
        Cell type definitions (must include every type in the layout).
    background_rate
        Mean count per cell for genes a cell type does not express.
    n_unassigned
        Number of transcripts outside any cell.
    version
        Software version written to ``experiment.xenium`` (``analysis_sw_version``).
    run_name
        Run name written to ``experiment.xenium``.
    seed
        Seed of the random number generator.

    Returns
    -------
    XeniumTruth
        Everything written, for comparison in tests.
    """
    rng = np.random.default_rng(seed)
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    types = {t.name: t for t in cell_types}
    n = layout.n_cells
    has_nucleus = np.array([p is not None for p in layout.nucleus_polygons_um])

    # Images: label masks with the pixel-center rule, and a DAPI image from the nuclei.
    shape = (
        int(np.ceil(layout.height_um / pixel_size_um)),
        int(np.ceil(layout.width_um / pixel_size_um)),
    )
    to_px = [p / pixel_size_um for p in layout.cell_polygons_um]
    cell_labels = rasterize(to_px, shape)
    nucleus_px = [p / pixel_size_um for p in layout.nucleus_polygons_um if p is not None]
    nucleus_labels = rasterize(nucleus_px, shape)
    dapi = _make_dapi(nucleus_labels, rng)
    write_ome_tiff(
        path / "morphology_focus" / "morphology_focus_0000.ome.tif",
        dapi[None],
        ["DAPI"],
        pixel_size_um,
    )

    # Transcripts.
    cell_shapes = [shapely.Polygon(p) for p in layout.cell_polygons_um]
    nucleus_shapes = [
        shapely.Polygon(p) if p is not None else None for p in layout.nucleus_polygons_um
    ]
    control_names = [name for name, _ in DEFAULT_CONTROLS]
    records = []
    for k in range(n):
        means = {g: types[layout.cell_types[k]].rna_means.get(g, background_rate) for g in genes}
        means |= {c: 0.1 for c in control_names}
        for feature, mean in means.items():
            count = rng.poisson(mean)
            if count == 0:
                continue
            xy = _sample_points_in_polygon(cell_shapes[k], count, rng)
            nucleus = nucleus_shapes[k]
            in_nucleus = (
                shapely.contains_xy(nucleus, xy[:, 0], xy[:, 1])
                if nucleus is not None
                else np.zeros(count, bool)
            )
            records.append(
                pd.DataFrame(
                    {
                        "cell_id": layout.cell_ids[k],
                        "overlaps_nucleus": in_nucleus.astype(np.uint8),
                        "feature_name": feature,
                        "x_location": xy[:, 0],
                        "y_location": xy[:, 1],
                    }
                )
            )
    outside = rng.uniform([0, 0], [layout.width_um, layout.height_um], size=(n_unassigned, 2))
    union = shapely.union_all(cell_shapes)
    outside = outside[~shapely.contains_xy(union, outside[:, 0], outside[:, 1])]
    records.append(
        pd.DataFrame(
            {
                "cell_id": "UNASSIGNED",
                "overlaps_nucleus": np.uint8(0),
                "feature_name": rng.choice(list(genes), len(outside)),
                "x_location": outside[:, 0],
                "y_location": outside[:, 1],
            }
        )
    )
    transcripts = pd.concat(records, ignore_index=True)
    n_tx = len(transcripts)
    transcripts["z_location"] = rng.uniform(10, 20, n_tx)
    transcripts["qv"] = np.where(rng.random(n_tx) < 0.05, 10.0, 40.0).astype(np.float32)
    transcripts["transcript_id"] = np.arange(1, n_tx + 1, dtype=np.uint64) + 281474976710656
    transcripts["fov_name"] = "A1"
    transcripts["nucleus_distance"] = np.float32(0)
    feature_types = dict.fromkeys(genes, "Gene Expression") | dict(DEFAULT_CONTROLS)
    transcripts = transcripts[
        ["transcript_id", "cell_id", "overlaps_nucleus", "feature_name", "x_location",
         "y_location", "z_location", "qv", "fov_name", "nucleus_distance"]
    ]  # fmt: skip
    string = pd.ArrowDtype(pa.string())  # Xenium stores IDs and names as Arrow strings
    transcripts["cell_id"] = transcripts["cell_id"].astype(string)
    transcripts["feature_name"] = transcripts["feature_name"].astype(string)
    transcripts.to_parquet(path / "transcripts.parquet", index=False)

    # Count matrix: transcripts in cells with qv >= 20, cells in layout order.
    features = list(genes) + control_names
    good = transcripts[(transcripts["qv"] >= 20) & (transcripts["cell_id"] != "UNASSIGNED")]
    counts = (
        pd.crosstab(good["cell_id"].astype(str), good["feature_name"].astype(str))
        .reindex(index=layout.cell_ids, columns=features, fill_value=0)
        .astype(np.int64)
    )
    counts.index.name = None
    counts.columns.name = None
    _write_10x_h5(path / "cell_feature_matrix.h5", counts, feature_types)

    # Cell table and summary. Centroids are true polygon centroids.
    centroids = np.array([[s.centroid.x, s.centroid.y] for s in cell_shapes])
    cell_area = np.array([s.area for s in cell_shapes])
    nucleus_area = np.array([s.area if s is not None else np.nan for s in nucleus_shapes])
    nucleus_centroids = np.array(
        [
            [s.centroid.x, s.centroid.y] if s is not None else [np.nan, np.nan]
            for s in nucleus_shapes
        ]
    )
    by_type = {
        t: counts.columns[[feature_types[c] == t for c in counts.columns]]
        for t in set(feature_types.values())
    }
    cells = pd.DataFrame(
        {
            "cell_id": pd.array(layout.cell_ids, dtype=string),
            "x_centroid": centroids[:, 0],
            "y_centroid": centroids[:, 1],
            "transcript_counts": counts[by_type["Gene Expression"]].sum(axis=1).to_numpy(),
            "control_probe_counts": counts[by_type["Negative Control Probe"]]
            .sum(axis=1)
            .to_numpy(),
            "genomic_control_counts": 0,
            "control_codeword_counts": counts[by_type["Negative Control Codeword"]]
            .sum(axis=1)
            .to_numpy(),
            "unassigned_codeword_counts": counts[by_type["Unassigned Codeword"]]
            .sum(axis=1)
            .to_numpy(),
            "deprecated_codeword_counts": 0,
            "total_counts": counts.sum(axis=1).to_numpy(),
            "cell_area": cell_area,
            "nucleus_area": nucleus_area,
            "nucleus_count": has_nucleus.astype(np.uint32),
            "segmentation_method": "Segmented by nucleus expansion of 5.0µm",
        }
    )
    cells.to_parquet(path / "cells.parquet", index=False)
    summary = np.column_stack(
        [centroids, cell_area, nucleus_centroids, nucleus_area, np.zeros(n), has_nucleus]
    ).astype(np.float64)

    _boundaries_table(layout.cell_ids, layout.cell_polygons_um, string).to_parquet(
        path / "cell_boundaries.parquet", index=False
    )
    _boundaries_table(layout.cell_ids, layout.nucleus_polygons_um, string).to_parquet(
        path / "nucleus_boundaries.parquet", index=False
    )
    dataset_suffix = int(str(layout.cell_ids[0]).split("-")[1])
    _write_cells_zarr(
        path / "cells.zarr.zip", layout, summary, cell_labels, nucleus_labels, has_nucleus,
        dataset_suffix,
    )  # fmt: skip

    specs = {
        "major_version": 6,
        "minor_version": 0,
        "run_name": run_name,
        "region_name": "synthetic_region",
        "preservation_method": "ffpe",
        "num_cells": n,
        "transcripts_per_cell": float(counts.sum(axis=1).mean()),
        "panel_name": "synthetic panel",
        "panel_num_targets_predesigned": len(genes),
        "pixel_size": pixel_size_um,
        "analysis_sw_version": version,
        "instrument_sw_version": "synthetic",
    }
    (path / "experiment.xenium").write_text(json.dumps(specs, indent=2), encoding="utf-8")

    return XeniumTruth(
        path=path,
        layout=layout,
        pixel_size_um=pixel_size_um,
        cell_labels=cell_labels,
        nucleus_labels=nucleus_labels,
        dapi=dapi,
        counts=counts,
        centroids_um=centroids,
    )


# ---- Protein image --------------------------------------------------------------------------


@dataclass
class ProteinTruth:
    """What :func:`write_protein_image` wrote, for tests to compare against.

    Parameters
    ----------
    path
        The OME-TIFF file.
    channel_names
        All channels in file order; DAPI first.
    values_nucleus, values_cytoplasm
        Intensity painted into each cell's nucleus and cytoplasm (cell minus nucleus), per
        cell (rows, layout order) and protein channel (columns, without DAPI). These are the
        exact per-compartment means when the image has no shift, noise or artifacts.
    expected_cell_mean
        Exact whole-cell mean per cell and protein channel under the same conditions,
        weighted by the number of nucleus and cytoplasm pixels of each cell.
    shift_px
        (dy, dx) shift applied to the whole image, in pixels (positive moves content down
        and to the right).
    """

    path: Path
    channel_names: list[str]
    values_nucleus: pd.DataFrame
    values_cytoplasm: pd.DataFrame
    expected_cell_mean: pd.DataFrame
    shift_px: tuple[float, float]


def fourier_shift(image: np.ndarray, shift_px: tuple[float, float]) -> np.ndarray:
    """Shift a 2D image by a (possibly sub-pixel) amount, using the Fourier shift theorem.

    The image is treated as periodic, so content leaving one edge re-enters at the opposite
    edge. Integer shifts are exact (up to rounding); sub-pixel shifts interpolate smoothly.

    Parameters
    ----------
    image
        2D image.
    shift_px
        (dy, dx) in pixels; positive values move content down and to the right.

    Returns
    -------
    numpy.ndarray
        Shifted image as float64.
    """
    dy, dx = shift_px
    ky = np.fft.fftfreq(image.shape[0])[:, None]
    kx = np.fft.fftfreq(image.shape[1])[None, :]
    phase = np.exp(-2j * np.pi * (ky * dy + kx * dx))
    return np.real(np.fft.ifft2(np.fft.fft2(image) * phase))


def write_protein_image(
    xenium: XeniumTruth,
    path: Path,
    channels: tuple[ProteinChannel, ...] = DEFAULT_PROTEIN_CHANNELS,
    cell_types: tuple[CellType, ...] = DEFAULT_CELL_TYPES,
    shift_px: tuple[float, float] = (0.0, 0.0),
    dtype: str = "uint16",
    background: float = 200.0,
    negative_level: float = 400.0,
    ki67_fraction: float = 0.2,
    cell_variation: float = 0.2,
    noise_sd: float = 0.0,
    saturate_channel: str | None = None,
    tiling: dict | None = None,
    tile_offsets: dict | None = None,
    crop_px: tuple[int, int, int, int] | None = None,
    seed: int = 0,
) -> ProteinTruth:
    """Write a protein OME-TIFF on the Xenium pixel grid, as a registered image would be.

    Channel 0 is DAPI (a copy of the Xenium DAPI). Every other channel is painted with one
    constant value per cell compartment: the cell type's level (or ``negative_level``)
    times a per-cell random factor, placed in the nucleus, the cytoplasm or both, depending
    on the channel's compartment. Ki67 is positive in a random ``ki67_fraction`` of cells.

    Parameters
    ----------
    xenium
        The Xenium dataset this image belongs to.
    path
        Output ``.ome.tif`` file.
    channels
        Protein channels (DAPI is added in front).
    cell_types
        Cell type definitions with their protein levels.
    shift_px
        (dy, dx) registration error in pixels, applied to all channels.
    dtype
        ``"uint16"`` (values as painted) or ``"uint8"`` (values divided by 32 and clipped at
        255, as an 8-bit export would be).
    background
        Intensity outside cells.
    negative_level
        Level of a channel in cells that do not express it.
    ki67_fraction
        Fraction of cells positive for Ki67.
    cell_variation
        Standard deviation of the per-cell log-normal factor (0 for identical cells of a type).
    noise_sd
        Standard deviation of Gaussian pixel noise (0 for none).
    saturate_channel
        Name of a channel to multiply by 20 before clipping, so it saturates.
    tiling
        Tiling artifact: ``{"channel": name, "period_px": int, "amplitude": float}``. Each
        acquisition tile of ``period_px`` pixels gets a brightness fall-off toward its edges
        of up to ``amplitude`` (a fraction), as uneven illumination causes.
    tile_offsets
        Stitching artifact: ``{"channel": name, "period_px": int, "amplitude": float}``.
        Each acquisition tile of ``period_px`` pixels gets its own background, a random
        value between 0 and ``amplitude`` (intensity units) added to every pixel, so the
        stitched image shows brightness steps at tile edges.
    crop_px
        (row0, col0, row1, col1) region set to zero in all channels, as cropping during
        registration leaves behind.
    seed
        Seed of the random number generator.

    Returns
    -------
    ProteinTruth
        The painted values and exact expected means.
    """
    rng = np.random.default_rng(seed)
    layout = xenium.layout
    n = layout.n_cells
    types = {t.name: t for t in cell_types}
    names = [c.name for c in channels]

    # Per-cell levels: type level (or negative) times a log-normal per-cell factor.
    level = np.array(
        [[types[t].protein_levels.get(c, negative_level) for c in names] for t in layout.cell_types]
    )
    if "Ki67" in names:
        positive = rng.random(n) < ki67_fraction
        level[:, names.index("Ki67")] = np.where(positive, 3500.0, negative_level)
    level = np.round(level * rng.lognormal(0, cell_variation, level.shape))

    compartments = np.array([c.compartment for c in channels])
    in_nucleus = np.isin(compartments, ["nucleus", "cell"])
    in_cytoplasm = np.isin(compartments, ["cytoplasm", "cell"])
    values_nucleus = np.where(in_nucleus, level, background)
    values_cytoplasm = np.where(in_cytoplasm, level, background)

    # Pixel maps: which cell each pixel belongs to, and whether it is in that cell's nucleus.
    cell_labels = xenium.cell_labels.astype(np.int64)
    in_nucleus_px = xenium.nucleus_labels > 0
    cell_index = cell_labels - 1  # -1 for background

    image = np.full((len(channels), *xenium.image_shape), background, dtype=np.float64)
    inside = cell_index >= 0
    for c in range(len(channels)):
        nucleus_mask = inside & in_nucleus_px
        cytoplasm_mask = inside & ~in_nucleus_px
        image[c][nucleus_mask] = values_nucleus[cell_index[nucleus_mask], c]
        image[c][cytoplasm_mask] = values_cytoplasm[cell_index[cytoplasm_mask], c]

    # Exact whole-cell means, weighted by pixel counts per compartment.
    n_cell_px = np.bincount(cell_index[inside], minlength=n)
    n_nucleus_px = np.bincount(cell_index[inside & in_nucleus_px], minlength=n)
    n_cytoplasm_px = n_cell_px - n_nucleus_px
    with np.errstate(invalid="ignore"):
        cell_mean = (
            values_nucleus * n_nucleus_px[:, None] + values_cytoplasm * n_cytoplasm_px[:, None]
        ) / n_cell_px[:, None]
    # A cell without nucleus pixels has no nucleus value (missing, not zero).
    values_nucleus[n_nucleus_px == 0] = np.nan

    # Optional artifacts, in the order they arise: tiling at acquisition, then saturation
    # and noise, then the registration shift, then cropping during export.
    if tiling is not None:
        c = names.index(tiling["channel"])
        period = tiling["period_px"]
        rows = (np.arange(image.shape[1]) % period) / period - 0.5  # -0.5 to 0.5 per tile
        cols = (np.arange(image.shape[2]) % period) / period - 0.5
        falloff = 1 - tiling["amplitude"] * 2 * (rows[:, None] ** 2 + cols[None, :] ** 2)
        image[c] *= falloff
    if tile_offsets is not None:
        c = names.index(tile_offsets["channel"])
        period = tile_offsets["period_px"]
        n_ty = -(-image.shape[1] // period)
        n_tx = -(-image.shape[2] // period)
        offsets = rng.uniform(0, tile_offsets["amplitude"], (n_ty, n_tx))
        tile_row = np.arange(image.shape[1]) // period
        tile_col = np.arange(image.shape[2]) // period
        image[c] += offsets[tile_row[:, None], tile_col[None, :]]
    if saturate_channel is not None:
        image[names.index(saturate_channel)] *= 20
    if noise_sd > 0:
        image += rng.normal(0, noise_sd, image.shape)

    dapi = xenium.dapi.astype(np.float64)
    stack = np.concatenate([dapi[None], image])
    if shift_px != (0.0, 0.0):
        stack = np.stack([fourier_shift(plane, shift_px) for plane in stack])
    if crop_px is not None:
        r0, c0, r1, c1 = crop_px
        stack[:, r0:r1, c0:c1] = 0
    if dtype == "uint8":
        stack = stack / 32
        out = np.clip(np.round(stack), 0, 255).astype(np.uint8)
    elif dtype == "uint16":
        out = np.clip(np.round(stack), 0, 65535).astype(np.uint16)
    else:
        raise ValueError(f"dtype must be 'uint8' or 'uint16', not {dtype!r}")

    channel_names = ["DAPI", *names]
    write_ome_tiff(Path(path), out, channel_names, xenium.pixel_size_um)

    index = pd.Index(layout.cell_ids, name="cell_id")
    return ProteinTruth(
        path=Path(path),
        channel_names=channel_names,
        values_nucleus=pd.DataFrame(values_nucleus, index=index, columns=names),
        values_cytoplasm=pd.DataFrame(values_cytoplasm, index=index, columns=names),
        expected_cell_mean=pd.DataFrame(cell_mean, index=index, columns=names),
        shift_px=shift_px,
    )


# ---- Structure image ----------------------------------------------------------------------


@dataclass
class StructureTruth:
    """What :func:`write_structure_image` wrote, for tests to compare against.

    Parameters
    ----------
    path
        The OME-TIFF file.
    channel_names
        Channels in file order: ``DAPI`` and the structure channel.
    pixel_size_um
        Pixel size of the image, in µm.
    tissue
        Where the stain was painted (the tissue), on the Xenium pixel grid.
    unstained_from_x_um
        x in µm from which the stain was not acquired (the stain channel is 0 there), or
        None when it covers the whole image.
    disks_um
        Bright disks (x, y, radius) in µm, the structures.
    transform
        CSV file with the 3 × 3 matrix from image pixels to µm, when the image is binned
        (affine placement); None for an image on the Xenium grid.
    """

    path: Path
    channel_names: list[str]
    pixel_size_um: float
    tissue: np.ndarray
    unstained_from_x_um: float | None
    disks_um: list[tuple[float, float, float]]
    transform: Path | None = None


def write_structure_image(
    xenium: XeniumTruth,
    path: Path,
    channel: str = "Abeta",
    tissue_level: float = 300.0,
    disk_level: float = 3000.0,
    disks_um: list[tuple[float, float, float]] | None = None,
    unstained_from_x_um: float | None = None,
    noise_sd: float = 20.0,
    bin_factor: int = 1,
    seed: int = 0,
) -> StructureTruth:
    """Write a structure image (DAPI plus one stained channel) for a synthetic section.

    The stain is ``tissue_level`` over the tissue (the area of the cells, slightly smoothed,
    as tissue autofluorescence would be), ``disk_level`` inside each disk, and 0 outside the
    tissue and right of ``unstained_from_x_um`` (where the channel was not acquired). The DAPI
    channel is the Xenium DAPI, so the registration check finds no offset.

    Parameters
    ----------
    xenium
        The Xenium dataset the image belongs to.
    path
        Output ``.ome.tif`` file.
    channel
        Name of the stained channel.
    tissue_level
        Stain intensity of tissue without structures.
    disk_level
        Stain intensity inside the disks.
    disks_um
        Disks as (x, y, radius) in µm; none by default.
    unstained_from_x_um
        Leave the stain at 0 from this x (µm) to the right edge; None for none.
    noise_sd
        Standard deviation of Gaussian noise on the stain in tissue.
    bin_factor
        1 writes the image on the Xenium grid. Larger values bin it by this factor and
        write a transform (``<path stem>_transform.csv``, µm format) for affine placement.
    seed
        Random seed for the noise.

    Returns
    -------
    StructureTruth
        What was written.
    """
    rng = np.random.default_rng(seed)
    px = xenium.pixel_size_um
    h, w = xenium.image_shape
    # Tissue: the cells, smoothed over about 3 µm so the gaps between them are included.
    tissue = gaussian((xenium.cell_labels > 0).astype(float), sigma=3.0 / px) > 0.2
    stain = np.where(tissue, tissue_level + rng.normal(0, noise_sd, (h, w)), 0.0)
    rows, cols = np.mgrid[0:h, 0:w]
    centers_x, centers_y = (cols + 0.5) * px, (rows + 0.5) * px  # pixel centers in µm
    disks = list(disks_um or [])
    for x, y, r in disks:
        stain[((centers_x - x) ** 2 + (centers_y - y) ** 2 <= r**2) & tissue] = disk_level
    if unstained_from_x_um is not None:
        stain[:, centers_x[0] >= unstained_from_x_um] = 0.0
    stack = np.stack([xenium.dapi.astype(np.float64), np.clip(stain, 0, None)])
    transform = None
    if bin_factor > 1:
        # Bin by whole blocks (the image's own grid then has pixels bin_factor times larger),
        # and record the matrix from these pixels to µm of the reference frame.
        hh, ww = h // bin_factor * bin_factor, w // bin_factor * bin_factor
        stack = stack[:, :hh, :ww].reshape(2, hh // bin_factor, bin_factor, ww // bin_factor,
                                           bin_factor).mean(axis=(2, 4))  # fmt: skip
        transform = Path(path).with_name(Path(path).name.split(".")[0] + "_transform.csv")
        scale = px * bin_factor
        np.savetxt(transform, np.array([[scale, 0, 0], [0, scale, 0], [0, 0, 1]]), delimiter=",")
    out = np.clip(np.round(stack), 0, 65535).astype(np.uint16)
    names = ["DAPI", channel]
    write_ome_tiff(Path(path), out, names, px * bin_factor)
    return StructureTruth(Path(path), names, px * bin_factor, tissue, unstained_from_x_um, disks,
                          transform)  # fmt: skip


def write_cell_outlines(
    layout: CellLayout,
    path: Path,
    pixel_size_um: float = DEFAULT_PIXEL_SIZE_UM,
    nuclei: bool = True,
    ids: bool = True,
    offset_um: tuple[float, float] = (0.0, 0.0),
) -> Path:
    """Write the cells of a layout as GeoJSON, in the form QuPath exports cells.

    One feature per cell, with a unique ``id``, the cell outline in ``geometry``, the nucleus
    in ``nucleusGeometry`` and ``objectType`` ``cell``. Coordinates are image pixels with two
    decimals, as in QuPath's own export. The file also has one annotation around all cells,
    as there normally is in QuPath (the region the cells were detected in).

    Parameters
    ----------
    layout
        Cells and nuclei in µm.
    path
        Output ``.geojson`` file.
    pixel_size_um
        Pixel size of the image the outlines belong to, in µm.
    nuclei
        Write the nuclei.
    ids
        Write the cell IDs (the layout's own, so tests can compare cells by ID).
    offset_um
        (x, y) added to every outline, in µm, to make outlines that do not fit.

    Returns
    -------
    Path
        The file.
    """

    def polygon(vertices_um: np.ndarray) -> dict:
        """GeoJSON polygon in image pixels for vertices in µm."""
        xy = np.round((vertices_um + np.asarray(offset_um)) / pixel_size_um, 2)
        return {"type": "Polygon", "coordinates": [xy.tolist()]}

    width, height = layout.width_um, layout.height_um
    region = np.array([[0, 0], [width, 0], [width, height], [0, height], [0, 0]], dtype=float)
    features = [{"type": "Feature", "id": "region", "geometry": polygon(region),
                 "properties": {"objectType": "annotation"}}]  # fmt: skip
    for cell_id, cell, nucleus in zip(
        layout.cell_ids, layout.cell_polygons_um, layout.nucleus_polygons_um, strict=True
    ):
        feature: dict = {"type": "Feature"}
        if ids:
            feature["id"] = str(cell_id)
        feature["geometry"] = polygon(cell)
        if nuclei and nucleus is not None:
            feature["nucleusGeometry"] = polygon(nucleus)
        feature["properties"] = {"objectType": "cell"}
        features.append(feature)
    collection = {"type": "FeatureCollection", "features": features}
    Path(path).write_text(json.dumps(collection), encoding="utf-8")
    return Path(path)


# ---- Worked example ------------------------------------------------------------------------

#: Header of the example configuration written by :func:`write_example`.
_EXAMPLE_HEADER = """\
# anzu example: two synthetic sections (generated by `anzu example`, not real data).
# Run it with:  anzu run anzu.yaml
# Relative paths are resolved against this file's folder. Settings that differ from the
# defaults are there because the synthetic sections are small (about 300 µm across).
"""


def write_example(folder: Path, protein_only: bool = False) -> Path:
    """Write two small synthetic sections and a ready-to-run configuration.

    This is the worked example of the README: it lets a new user try every step of anzu in
    about a minute, without downloading data. Each section is a miniature Xenium output
    folder (24 × 24 cells, about 300 µm across) with a protein OME-TIFF on its pixel grid.
    The second section's protein image is shifted by a fraction of a pixel, so the
    registration check has something to measure.

    Parameters
    ----------
    folder
        Folder to write into (created if needed). It gets ``xenium_S1/``, ``xenium_S2/``,
        ``protein_S1.ome.tif``, ``protein_S2.ome.tif`` and ``anzu.yaml``; outputs of
        ``anzu run`` go to ``anzu_output/`` in the same folder.
    protein_only
        Write the sections without transcriptomics: each has a protein image and the cells
        as a GeoJSON file in the form of a QuPath export (``cells_S1.geojson``), and no
        Xenium folder.

    Returns
    -------
    Path
        The configuration file.
    """
    import yaml  # PyYAML, a core dependency; imported here to keep module import light

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    samples = []
    for sample_id, seed, shift in (("S1", 11, (0.0, 0.0)), ("S2", 12, (0.3, -0.4))):
        layout = make_layout(n_rows=24, n_cols=24, seed=seed)
        xenium = write_xenium(layout, folder / f"xenium_{sample_id}", seed=seed)
        write_protein_image(xenium, folder / f"protein_{sample_id}.ome.tif", shift_px=shift,
                            noise_sd=20.0, seed=seed)  # fmt: skip
        sample = {"id": sample_id}
        if protein_only:
            # The Xenium folder was needed to paint the image; the example does not keep it.
            shutil.rmtree(xenium.path)
            cells = write_cell_outlines(layout, folder / f"cells_{sample_id}.geojson")
            sample["cells"] = {"polygons": cells.name}
        else:
            sample["transcriptomics"] = {"type": "xenium", "path": xenium.path.name}
        sample["protein"] = {"image": f"protein_{sample_id}.ome.tif", "nuclear_channel": "DAPI"}
        samples.append(sample)
    config = {
        "project": "anzu example (synthetic data)",
        "output_dir": "anzu_output",
        "samples": samples,
        "marker_pairs": [
            {"gene": "PTPRC", "protein": "CD45"},
            {"gene": "CD68", "protein": "CD68"},
            {"gene": "CD3E", "protein": "CD3"},
        ],
        # Small sections: finer overview images, fewer sampled tiles and fewer principal
        # components than the defaults, which are set for whole slides and large panels.
        "qc": {"channels": {"overview_um": 0.5, "n_sample_tiles": 5}},
        "integration": {"n_pcs_rna": 8, "n_pcs_protein": 4},
        "export": {"formats": ["spatialdata"]},
    }
    if protein_only:
        del config["marker_pairs"]  # pairs compare a gene with a protein
        del config["integration"]["n_pcs_rna"]
    path = folder / "anzu.yaml"
    path.write_text(_EXAMPLE_HEADER + yaml.safe_dump(config, sort_keys=False),
                    encoding="utf-8")  # fmt: skip
    return path
