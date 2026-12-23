"""Xenium output folders: metadata and cells.

Reading goes through ``spatialdata_io.xenium`` (scverse), which knows the file formats of
every Xenium Onboard Analysis (XOA) and Xenium Ranger version. anzu adds two things: a fast
metadata-only inspection (no data loaded), and a reader limited to what anzu needs (the cell
table and the cell and nucleus outlines), which skips images and transcripts.

Units: Xenium stores outlines and centroids in µm in the reference frame (origin at the
top-left corner of the morphology image, x right, y down), which is anzu's reference frame.
"""

from __future__ import annotations

import json
import warnings
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import shapely
import tifffile
from anndata import AnnData

#: Files that must exist in a Xenium output folder (one of each group).
_REQUIRED: dict[str, tuple[str, ...]] = {
    "specifications": ("experiment.xenium",),
    "cell table": ("cells.parquet", "cells.csv.gz"),
    "cell outlines": ("cell_boundaries.parquet", "cell_boundaries.csv.gz"),
    "count matrix": ("cell_feature_matrix.h5", "cell_feature_matrix", "cell_feature_matrix.tar.gz"),
}

#: Optional files, reported when missing.
_OPTIONAL: dict[str, tuple[str, ...]] = {
    "nucleus outlines": ("nucleus_boundaries.parquet", "nucleus_boundaries.csv.gz"),
    "transcripts": ("transcripts.parquet", "transcripts.csv.gz"),
}

#: Candidate locations of the DAPI morphology image, newest format first.
_MORPHOLOGY_CANDIDATES: tuple[str, ...] = (
    "morphology_focus/ch0000_dapi.ome.tif",  # XOA 4 and later
    "morphology_focus/morphology_focus_0000.ome.tif",  # XOA 2 and 3
    "morphology_focus.ome.tif",  # XOA 1
    "morphology_mip.ome.tif",  # XOA 1 maximum intensity projection
)


@dataclass
class XeniumInfo:
    """Metadata of a Xenium output folder, read without loading data.

    Parameters
    ----------
    path
        The output folder.
    software_version
        Analysis software version (Xenium Ranger's when the data was re-segmented).
    resegmented
        True if Xenium Ranger re-segmented the data.
    pixel_size_um
        Pixel size of the morphology images, in µm per pixel.
    n_cells
        Number of cells according to ``experiment.xenium``.
    morphology_image
        Path of the DAPI morphology image.
    image_shape
        (height, width) of the morphology image in pixels.
    image_dtype
        Data type of the morphology image.
    missing_optional
        Optional files that are absent.
    warnings
        Problems found.
    """

    path: Path
    software_version: str
    resegmented: bool
    pixel_size_um: float
    n_cells: int | None
    morphology_image: Path
    image_shape: tuple[int, int]
    image_dtype: str
    missing_optional: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def extent_um(self) -> tuple[float, float]:
        """(width, height) of the morphology image in µm."""
        return (self.image_shape[1] * self.pixel_size_um, self.image_shape[0] * self.pixel_size_um)


def _first_existing(folder: Path, names: tuple[str, ...]) -> Path | None:
    """Return the first of several candidate files that exists.

    Parameters
    ----------
    folder
        Folder to look in.
    names
        Candidate names, relative to the folder.

    Returns
    -------
    Path or None
        The first existing path, or None.
    """
    return next((folder / n for n in names if (folder / n).exists()), None)


def inspect_xenium(path: Path) -> XeniumInfo:
    """Read the metadata of a Xenium output folder, without loading data.

    Parameters
    ----------
    path
        Xenium output folder.

    Returns
    -------
    XeniumInfo
        Metadata and warnings.

    Raises
    ------
    FileNotFoundError
        If the folder or a required file is missing.
    """
    path = Path(path)
    if not path.is_dir():
        raise FileNotFoundError(f"Xenium folder not found: {path}")
    missing = [what for what, names in _REQUIRED.items() if _first_existing(path, names) is None]
    if missing:
        raise FileNotFoundError(f"{path} is missing required Xenium files: {', '.join(missing)}")
    missing_optional = [w for w, names in _OPTIONAL.items() if _first_existing(path, names) is None]

    specs = json.loads((path / "experiment.xenium").read_text(encoding="utf-8"))
    ranger = specs.get("xenium_ranger") or {}
    version = ranger.get("version") or specs.get("analysis_sw_version", "unknown")
    if "pixel_size" not in specs:
        raise ValueError(f"{path / 'experiment.xenium'} has no pixel_size")

    image = _first_existing(path, _MORPHOLOGY_CANDIDATES)
    if image is None:
        raise FileNotFoundError(f"{path} has no DAPI morphology image")
    with tifffile.TiffFile(image) as tif:
        series = tif.series[0]
        shape = series.shape[-2:]
        dtype = str(series.dtype)

    return XeniumInfo(
        path=path,
        software_version=str(version),
        resegmented=bool(ranger),
        pixel_size_um=float(specs["pixel_size"]),
        n_cells=specs.get("num_cells"),
        morphology_image=image,
        image_shape=(int(shape[0]), int(shape[1])),
        image_dtype=dtype,
        missing_optional=missing_optional,
    )


@dataclass
class XeniumCells:
    """The parts of a Xenium dataset that anzu's cell checks need.

    Parameters
    ----------
    table
        Cells × genes counts, with the cell table in ``obs`` (``cell_id``, areas, counts) and
        the platform's centroids in ``obsm["spatial"]`` (µm).
    cell_boundaries
        Cell outlines in µm, indexed by ``cell_id``, with a ``degenerate`` column.
    nucleus_boundaries
        Nucleus outlines in µm with ``cell_id`` and ``degenerate`` columns, or None if absent.
    """

    table: AnnData
    cell_boundaries: gpd.GeoDataFrame
    nucleus_boundaries: gpd.GeoDataFrame | None


def read_boundaries(path: Path, kind: str = "cell") -> gpd.GeoDataFrame:
    """Read cell or nucleus outlines from a Xenium output folder, tolerating bad polygons.

    Xenium stores outlines as one row per vertex (``cell_id``, ``vertex_x``, ``vertex_y`` in
    µm, and from XOA 2.0 on a ``label_id`` per polygon), with each ring closed (the first
    vertex repeated at the end). anzu reads these files itself instead of through
    spatialdata-io, because a single degenerate outline (fewer than three distinct
    vertices, as Xenium Ranger writes for cells of one or two pixels) makes the
    spatialdata-io reader stop. Such outlines become empty geometries and are reported by
    the QC instead.

    Parameters
    ----------
    path
        Xenium output folder.
    kind
        ``"cell"`` or ``"nucleus"``.

    Returns
    -------
    geopandas.GeoDataFrame
        One row per polygon in file order, with columns ``cell_id`` (the owning cell),
        ``geometry`` (µm; empty for degenerate outlines) and ``degenerate`` (bool). For cell
        outlines the index is ``cell_id``.
    """
    names = (f"{kind}_boundaries.parquet", f"{kind}_boundaries.csv.gz")
    file = _first_existing(Path(path), names)
    if file is None:
        raise FileNotFoundError(f"{path} has no {kind} outlines")
    if file.suffix == ".parquet":
        columns = pq.read_schema(file).names
        wanted = [c for c in ("cell_id", "vertex_x", "vertex_y", "label_id") if c in columns]
        table = pq.read_table(file, columns=wanted).to_pandas()
    else:
        table = pd.read_csv(file)
    group_key = "label_id" if "label_id" in table.columns else "cell_id"

    # Rows of one polygon are contiguous: find where the group key changes.
    keys = table[group_key].to_numpy()
    starts = np.flatnonzero(np.r_[True, keys[1:] != keys[:-1]])
    ends = np.r_[starts[1:], len(keys)]
    n_vertices = ends - starts
    if len(np.unique(keys[starts])) != len(starts):
        raise ValueError(f"{file}: rows of one polygon are not contiguous")

    xy = table[["vertex_x", "vertex_y"]].to_numpy(dtype=np.float64)
    # A valid closed ring needs at least 4 coordinates (3 distinct vertices plus the closure).
    usable = n_vertices >= 4
    geoms = np.full(len(starts), shapely.Polygon(), dtype=object)
    if usable.any():
        ring_offsets = np.r_[0, np.cumsum(n_vertices[usable])]
        vertex_rows = np.concatenate(
            [np.arange(a, b) for a, b in zip(starts[usable], ends[usable], strict=True)]
        )
        geoms[usable] = shapely.from_ragged_array(
            shapely.GeometryType.POLYGON,
            xy[vertex_rows],
            offsets=(ring_offsets, np.arange(usable.sum() + 1)),
        )
    # Outlines with enough vertices but no area (all vertices on a line) are degenerate too.
    degenerate = ~usable | (shapely.area(geoms) <= 0)
    geoms[degenerate] = shapely.Polygon()
    cell_ids = table["cell_id"].astype(str).to_numpy()[starts]
    frame = gpd.GeoDataFrame({"cell_id": cell_ids, "degenerate": degenerate}, geometry=list(geoms))
    if kind == "cell":
        frame.index = pd.Index(cell_ids, name="cell_id")
    return frame


def read_xenium_cells(path: Path, nuclei: bool = True) -> XeniumCells:
    """Read the cell table and outlines of a Xenium output folder.

    The count table and cell metadata come from spatialdata-io; the outlines from
    :func:`read_boundaries`. Images, label images and transcripts are skipped, which keeps
    this fast and small even for whole sections.

    Parameters
    ----------
    path
        Xenium output folder.
    nuclei
        Also read nucleus outlines (if present).

    Returns
    -------
    XeniumCells
        Table and outlines, in µm.
    """
    from spatialdata_io import xenium  # slow import, only when needed

    path = Path(path)
    with warnings.catch_warnings():
        # The table normally annotates the cell label image, which anzu does not load here.
        warnings.filterwarnings("ignore", message="The table is annotating", category=UserWarning)
        # Deprecation notices inside spatialdata-io that users cannot act on.
        warnings.filterwarnings("ignore", category=FutureWarning, module="spatialdata_io")
        sdata = xenium(
            path,
            cells_boundaries=False,
            nucleus_boundaries=False,
            cells_labels=False,
            nucleus_labels=False,
            transcripts=False,
            morphology_mip=False,
            morphology_focus=False,
            aligned_images=False,
            cells_table=True,
        )
    table = sdata["table"]
    table.obs["cell_id"] = table.obs["cell_id"].astype(str)
    has_nuclei = nuclei and _first_existing(path, _OPTIONAL["nucleus outlines"]) is not None
    return XeniumCells(
        table=table,
        cell_boundaries=read_boundaries(path, "cell"),
        nucleus_boundaries=read_boundaries(path, "nucleus") if has_nuclei else None,
    )


def platform_centroids(table: AnnData) -> np.ndarray:
    """Return the platform's own cell centroids, in µm.

    Parameters
    ----------
    table
        Table from :func:`read_xenium_cells`.

    Returns
    -------
    numpy.ndarray
        Array of shape (n_cells, 2) with (x, y) in µm, in table order.
    """
    return np.asarray(table.obsm["spatial"], dtype=np.float64)


def read_gene_counts(path: Path, genes: list[str]) -> pd.DataFrame:
    """Read the counts of a few genes for every cell from ``cell_feature_matrix.h5``.

    Reads the 10x Genomics HDF5 matrix directly and keeps only the requested genes, which
    is much faster than loading the whole table when only marker genes are needed.

    Parameters
    ----------
    path
        Xenium output folder.
    genes
        Gene names, as in the panel.

    Returns
    -------
    pandas.DataFrame
        Cells (index ``cell_id``, in file order) by the requested genes that are in the
        panel (columns, in the order given), integer counts. Genes not in the panel are
        left out; compare the columns with ``genes`` to find them.
    """
    import h5py  # installed with anndata

    with h5py.File(Path(path) / "cell_feature_matrix.h5", "r") as f:
        m = f["matrix"]
        names = [n.decode() for n in m["features/name"][:]]
        genes = [g for g in genes if g in names]
        barcodes = [b.decode() for b in m["barcodes"][:]]
        # Stored as features × cells, compressed by column (one column per cell).
        data, indices, indptr = m["data"][:], m["indices"][:], m["indptr"][:]
    wanted = {names.index(g): k for k, g in enumerate(genes)}
    cell_of_entry = np.repeat(np.arange(len(barcodes)), np.diff(indptr))
    keep = np.isin(indices, list(wanted))
    out = np.zeros((len(barcodes), len(genes)), dtype=np.int64)
    columns = np.array([wanted[i] for i in indices[keep]], dtype=np.int64)
    np.add.at(out, (cell_of_entry[keep], columns), data[keep])
    return pd.DataFrame(out, index=pd.Index(barcodes, name="cell_id"), columns=list(genes))


def read_split_counts(
    path: Path, genes: list[str], min_qv: float = 20.0
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Count transcripts of a few genes per cell, split into nuclear and cytoplasmic.

    Xenium marks every transcript with ``overlaps_nucleus`` (1 when it lies inside the
    cell's nucleus outline). Only the rows of the requested genes with a quality value of
    at least ``min_qv`` that are assigned to a cell are read, using a Parquet filter, so
    whole sections stay fast.

    Parameters
    ----------
    path
        Xenium output folder.
    genes
        Gene names.
    min_qv
        Lowest quality value counted (Xenium's count matrix uses 20).

    Returns
    -------
    tuple of pandas.DataFrame
        Nuclear and cytoplasmic counts: cells (index ``cell_id``, only cells with at least
        one transcript) by genes. Cells missing from a table have zero counts.
    """
    import pyarrow.dataset as ds

    file = Path(path) / "transcripts.parquet"
    if not file.is_file():
        raise FileNotFoundError(f"{path} has no transcripts.parquet")
    condition = ds.field("feature_name").isin(genes) & (ds.field("qv") >= min_qv)
    table = (
        ds.dataset(file)
        .to_table(columns=["cell_id", "feature_name", "overlaps_nucleus"], filter=condition)
        .to_pandas()
    )
    table["cell_id"] = table["cell_id"].astype(str)
    table = table[table["cell_id"] != "UNASSIGNED"]
    table["feature_name"] = pd.Categorical(table["feature_name"].astype(str), categories=genes)
    nuclear = table["overlaps_nucleus"].astype(bool)
    split = []
    for part in (table[nuclear], table[~nuclear]):
        counts = pd.crosstab(part["cell_id"], part["feature_name"], dropna=False)
        split.append(counts.reindex(columns=genes, fill_value=0).rename_axis("cell_id"))
    return split[0], split[1]


def read_gene_names(path: Path) -> list[str]:
    """Names of the panel's genes, from ``cell_feature_matrix.h5``.

    Only features of type "Gene Expression" are returned: control probes and codewords
    (negative controls, unassigned and deprecated codewords) are left out.

    Parameters
    ----------
    path
        Xenium output folder.

    Returns
    -------
    list of str
        Gene names in file order.
    """
    import h5py  # installed with anndata

    with h5py.File(Path(path) / "cell_feature_matrix.h5", "r") as f:
        features = f["matrix/features"]
        names = [n.decode() for n in features["name"][:]]
        types = [t.decode() for t in features["feature_type"][:]]
    return [n for n, t in zip(names, types, strict=True) if t == "Gene Expression"]


def transcript_batches(
    path: Path, genes: list[str], min_qv: float = 20.0, batch_rows: int = 2_000_000
) -> Iterator[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Read the transcripts of the given genes in batches, with their positions.

    Only rows of the requested genes with a quality value of at least ``min_qv`` are read
    (a Parquet filter), in batches, so a whole section never has to fit in memory.
    Transcripts outside cells are included: the positions alone are used.

    Parameters
    ----------
    path
        Xenium output folder.
    genes
        Gene names.
    min_qv
        Lowest quality value read (Xenium's count matrix uses 20).
    batch_rows
        Rows per batch (about 30 MB of memory per million rows).

    Yields
    ------
    tuple of numpy.ndarray
        Gene index into ``genes`` (int32), and x and y in µm of the reference frame
        (Xenium's own coordinates, which the reference frame uses).
    """
    import pyarrow.dataset as ds

    file = Path(path) / "transcripts.parquet"
    if not file.is_file():
        raise FileNotFoundError(f"{path} has no transcripts.parquet")
    condition = ds.field("feature_name").isin(genes) & (ds.field("qv") >= min_qv)
    scanner = ds.dataset(file).scanner(
        columns=["feature_name", "x_location", "y_location"], filter=condition,
        batch_size=batch_rows,
    )  # fmt: skip
    for batch in scanner.to_batches():
        if not batch.num_rows:
            continue
        names = batch.column("feature_name")
        # Older files store gene names as bytes; pandas categories keep this fast.
        codes = pd.Categorical(names.to_pandas().astype(str), categories=genes).codes
        x = batch.column("x_location").to_numpy(zero_copy_only=False).astype(np.float64)
        y = batch.column("y_location").to_numpy(zero_copy_only=False).astype(np.float64)
        keep = codes >= 0
        yield codes[keep].astype(np.int32), x[keep], y[keep]


# ---- Xenium Protein ------------------------------------------------------------------------

#: Value 10x adds to every pixel of a Xenium Protein image after subtracting the
#: autofluorescence background, so that pixels darker than the background keep a positive
#: value (Xenium Onboard Analysis 4.0 and later). Subtracting it gives intensities above the
#: background, which can be negative.
XENIUM_PROTEIN_OFFSET: float = 100.0


def read_protein_panel(path: Path) -> list[str] | None:
    """Read the protein names of a Xenium Protein run from ``protein_panel.json``.

    Only runs with Xenium Protein (Xenium Onboard Analysis 4.0 and later) have this file.
    Their protein images are stored in the morphology image next to DAPI and the cell
    boundary stains, and only the protein channels are background-subtracted (see
    :data:`XENIUM_PROTEIN_OFFSET`); this list says which channels those are.

    Parameters
    ----------
    path
        Xenium output folder.

    Returns
    -------
    list of str or None
        The proteins' short names (for example ``PD-1``), as used for the morphology image
        channels, or None if the folder has no protein panel.
    """
    panel = Path(path) / "protein_panel.json"
    if not panel.is_file():
        return None
    payload = json.loads(panel.read_text(encoding="utf-8")).get("payload", {})
    targets = payload.get("panel", {}).get("targets", [])
    return [str(t["short_name"]) for t in targets if t.get("short_name")]
