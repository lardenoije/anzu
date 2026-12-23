"""Exports: a Seurat object for R and a SpatialData store for Python.

Both exports start from the outputs of ``anzu integrate`` (``anzu.h5mu``) and the outlines
table of ``anzu qc`` (``tables/boundaries.parquet``). They contain the cells that pass every
filter, with every clustering, embedding and neighbor graph; they compute nothing new, so
the numbers are the same in Python and R.

**Seurat** (``anzu_seurat.rds``). anzu writes one ``.h5ad`` file per modality and the
outlines (``export/seurat/``), and the bundled R script ``anzu_to_seurat.R`` reads them with
anndataR (Bioconductor) and builds the Seurat object (Seurat 5 or 6). When R is not found,
the inputs are still written and the R command is printed, so the object can be built on
another machine.

**SpatialData** (``anzu_spatialdata.zarr``). One coordinate system per sample, named after
the sample, in µm in the reference frame (origin top-left, x right, y down):

- tables ``rna`` and ``protein`` (AnnData, one row per cell, cell metadata in ``obs``);
- shapes ``<sample>_cells`` and ``<sample>_nuclei`` (outlines), and ``<sample>_<name>``
  for the kept outlines of each structure name (``structures/<name>.geojson``);
- optionally images ``<sample>_dapi`` (Xenium DAPI; not for samples without transcriptomics)
  and ``<sample>_protein`` (every protein channel), placed with the same transforms anzu used
  for quantification.

Images are left out by default (``export.images: none``) to keep the export small. A
SpatialData store cannot refer to an image file outside it, so ``lowres`` writes a reduced
copy (about ``export.image_um`` per pixel, from the images' own pyramid levels) and
``copy`` writes them at full resolution. docs/exports.md shows how to add full-resolution
images to an export after loading it.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import time
import warnings
from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path

import numpy as np
import pandas as pd

from anzu.config import Config
from anzu.findings import Finding, worst_level
from anzu.geometry import matrix_pixel_size, scale_matrix
from anzu.io.images import TiledImage
from anzu.outlines import read_outlines
from anzu.outputs import (
    folder,
    has_finished,
    mark_damaged,
    mark_unfinished,
    read_json,
    read_run,
    record_step,
    write_json,
)
from anzu.sources import sources_for
from anzu.structure_distances import DamagedFileError, reading, stored_distances
from anzu.structure_files import (
    RUN_STRUCTURES,
    StructureFileError,
    current_file,
    output_names,
    read_record,
)

#: Embeddings of the whole object (both modalities) that are copied into the exports, with
#: the name and key they get in Seurat.
JOINT_EMBEDDINGS: dict[str, tuple[str, str]] = {
    "X_umap_wnn": ("wnn_umap", "wnnUMAP_"),
    "X_umap_concat": ("concat_umap", "concatUMAP_"),
    "X_concat_pca": ("concat_pca", "concatPC_"),
    "X_mofa": ("mofa", "MOFA_"),
}


@dataclass
class ExportRun:
    """Result of one export.

    Parameters
    ----------
    path
        The written export (``anzu_seurat.rds`` or ``anzu_spatialdata.zarr``), or None if it
        was not written.
    summary
        What was written, for the report.
    findings
        Problems and results.
    """

    path: Path | None
    summary: dict = field(default_factory=dict)
    findings: list[Finding] = field(default_factory=list)


def clean_name(name: str) -> str:
    """Column name that works in R, Zarr and HDF5: ``rna:leiden`` becomes ``rna_leiden``.

    Parameters
    ----------
    name
        A column name of the MuData cell table.

    Returns
    -------
    str
        The name with ``:`` replaced by ``_``.
    """
    return str(name).replace(":", "_")


def cell_metadata(mdata: object) -> pd.DataFrame:
    """Return the cell table of a MuData object, with names every export target accepts.

    Parameters
    ----------
    mdata
        The MuData object read from ``anzu.h5mu``.

    Returns
    -------
    pandas.DataFrame
        One row per cell (index: cell key): sample, cell ID, QC values, centroids and every
        clustering (``rna_leiden``, ``protein_leiden``, ``leiden_refined``, ``joint_cluster``
        and so on). Cluster columns are categorical with labels in cluster order.
    """
    from anzu.labels import cluster_sort_key

    obs = mdata.obs.copy()
    obs.columns = [clean_name(c) for c in obs.columns]
    # Per-modality columns (each modality's own Leiden clusters, the RNA size factor):
    # mudata 0.4 does not copy them into the shared table, so add them with the modality
    # as prefix ("rna_leiden"), unless they are already there.
    for name, mod in mdata.mod.items():
        for column in mod.obs.columns:
            target = f"{name}_{column}"
            if column not in obs.columns and target not in obs.columns:
                obs[target] = mod.obs[column].reindex(obs.index)
    for column in obs.columns:
        if "leiden" in column or column == "joint_cluster":
            # Cells outside a clustering (for example the joint clustering, when some
            # samples have no protein image) have no cluster: they stay missing rather
            # than becoming a "nan" category.
            values = obs[column].astype(object)
            values = values.map(lambda v: str(v) if pd.notna(v) else np.nan)
            labels = sorted(values.dropna().unique(), key=cluster_sort_key)
            obs[column] = pd.Categorical(values, categories=labels)
    return obs


def modality_tables(mdata: object) -> dict[str, object]:
    """One AnnData per modality, each with the full cell table and the joint embeddings.

    Parameters
    ----------
    mdata
        The MuData object.

    Returns
    -------
    dict
        One AnnData per modality the run has: ``{"rna": AnnData, "protein": AnnData}``,
        each with its own cells (they differ when only some samples have a protein image).
        ``rna``: ``X`` normalized, ``layers["counts"]``. ``protein``: ``X`` normalized,
        ``layers["raw"]`` (the raw mean of each channel in the compartment it was normalized
        from) and ``layers["mean_<compartment>"]``. Both carry the modality's PCA, UMAP and
        neighbor graphs, and the joint embeddings of :data:`JOINT_EMBEDDINGS` (RNA table
        only, with rows of NaN for cells outside the joint clustering).
    """
    meta = cell_metadata(mdata)
    out = {}
    for name in ("rna", "protein"):
        if name not in mdata.mod:
            continue
        mod = mdata[name]
        table = mod.copy()
        table.obs = meta.loc[table.obs_names].copy()
        info = {k: str(v) for k, v in mdata.uns.get("anzu", {}).items()}
        table.uns = {"anzu": {"modality": name, **info}}
        for key in list(table.obsm):
            if key not in ("X_pca", "X_umap"):
                del table.obsm[key]
        for key in list(table.obsp):
            if key not in ("connectivities", "distances"):
                del table.obsp[key]
        out[name] = table
    if "protein" in out:
        protein = out["protein"]
        where = protein.var["compartment"].astype(str).to_numpy()
        raw = np.empty(protein.shape, dtype=np.float32)
        for j, comp in enumerate(where):
            raw[:, j] = np.asarray(protein.layers[f"mean_{comp}"])[:, j]
        protein.layers["raw"] = raw
    if "rna" in out:
        # The joint embeddings cover all cells of the MuData object; take the RNA table's
        # rows (the same cells, in the same order, when every sample has RNA).
        rows = mdata.obs_names.get_indexer(out["rna"].obs_names)
        for key in JOINT_EMBEDDINGS:
            if key in mdata.obsm:
                out["rna"].obsm[key] = np.asarray(mdata.obsm[key])[rows]
        if "wnn_connectivities" in mdata.obsp:
            out["rna"].obsp["wnn_connectivities"] = mdata.obsp["wnn_connectivities"][rows][:, rows]
    return out


def _load(config: Config) -> tuple[object | None, list[Finding]]:
    """Read ``anzu.h5mu`` and check that the outlines table exists.

    Parameters
    ----------
    config
        The configuration.

    Returns
    -------
    tuple
        The MuData object (None if an input is missing or damaged) and findings.
    """
    import mudata as md

    output_dir = Path(config.output_dir)
    missing = [n for n in ("anzu.h5mu", "tables/boundaries.parquet")
               if not (output_dir / n).is_file()]  # fmt: skip
    if missing:
        return None, [Finding("fail", "export", f"missing {', '.join(missing)}; run anzu qc "
                              "and anzu integrate (or anzu run) first")]  # fmt: skip
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="var_names are not unique")
        path = output_dir / "anzu.h5mu"
        try:
            stored_distances(path)  # for an empty file mudata gives an error of another kind
            with reading(path):
                return md.read_h5mu(path), []
        except DamagedFileError as err:
            mark_damaged(config, "integrate")  # the plan of anzu run did not see it
            return None, [Finding("fail", "export", f"{err}; anzu integrate makes it "
                                  "again (the next anzu run does this)")]  # fmt: skip


def _outlines(output_dir: Path, sample_id: str, kind: str, keep: pd.Index) -> object:
    """Usable outlines of one sample and kind, for the cells in the export.

    Parameters
    ----------
    output_dir
        Output folder.
    sample_id
        Sample ID.
    kind
        ``"cell"`` or ``"nucleus"``.
    keep
        Cell keys in the export.

    Returns
    -------
    geopandas.GeoDataFrame
        Outlines without degenerate ones, only for cells in ``keep``.
    """
    frame = read_outlines(output_dir / "tables" / "boundaries.parquet", sample_id, kind)
    return frame[~frame["degenerate"] & frame["cell_key"].isin(keep)]


# ---- SpatialData ------------------------------------------------------------------------


def _level_for(image: TiledImage, pixel_um: float, target_um: float) -> int:
    """Pyramid level whose pixel size is closest to the target (on a log scale).

    Parameters
    ----------
    image
        The image.
    pixel_um
        Pixel size of level 0, in µm.
    target_um
        Wanted pixel size, in µm.

    Returns
    -------
    int
        Level index.
    """
    sizes = [pixel_um * np.mean(image.downsample(level)) for level in range(image.n_levels)]
    return int(np.argmin([abs(np.log(s / target_um)) for s in sizes]))


def _image_element(image: TiledImage, matrix: np.ndarray, channels: list[str] | None,
                   sample_id: str, mode: str, target_um: float) -> tuple[object, dict]:  # fmt: skip
    """Build a SpatialData image element for one image, placed in the sample's µm frame.

    Parameters
    ----------
    image
        The image (all channels are exported, or only the first for the Xenium DAPI).
    matrix
        3 × 3 affine matrix from level-0 pixels to µm in the reference frame.
    channels
        Channel names to export (in file order), or None for the first channel only.
    sample_id
        Coordinate system name.
    mode
        ``"lowres"`` (one pyramid level, read into memory) or ``"copy"`` (level 0, read
        lazily, written with a new pyramid).
    target_um
        Pixel size wanted for ``lowres``.

    Returns
    -------
    tuple
        The image element and a summary (level, pixel size, shape).
    """
    import dask.array as da
    from spatialdata.models import Image2DModel
    from spatialdata.transformations import Affine

    pixel_um = matrix_pixel_size(matrix)
    level = _level_for(image, pixel_um, target_um) if mode == "lowres" else 0
    dy, dx = image.downsample(level)
    # Pixels of this level are dx by dy level-0 pixels; the placement maps level-0 pixels.
    transform = Affine(matrix @ np.diag([dx, dy, 1.0]), input_axes=("x", "y"),
                       output_axes=("x", "y"))  # fmt: skip
    names = channels if channels is not None else ["DAPI"]
    indices = list(range(len(names)))
    if mode == "lowres":
        data = np.stack([image.read_level(level, channel=i) for i in indices])
        element = Image2DModel.parse(data, dims=("c", "y", "x"), c_coords=names,
                                     transformations={sample_id: transform})  # fmt: skip
    else:
        array = da.from_zarr(image._array(0))  # lazy: read tile by tile while writing
        axes = image.levels[0][0]
        order = [axes.index("Y"), axes.index("X")]
        others = [i for i, a in enumerate(axes) if a not in "YX"]
        array = array.transpose(others + order)
        array = array.reshape((-1, *array.shape[-2:]))[indices]
        h, w = array.shape[-2:]
        n_scales = max(0, int(np.floor(np.log2(max(h, w) / 1024))))
        element = Image2DModel.parse(array, dims=("c", "y", "x"), c_coords=names,
                                     transformations={sample_id: transform},
                                     scale_factors=[2] * n_scales or None,
                                     chunks=(1, 4096, 4096))  # fmt: skip
    h, w = image.level_shape(level)
    return element, {"level": level, "pixel_um": round(pixel_um * float(np.mean((dy, dx))), 3),
                     "shape": [len(names), h, w]}  # fmt: skip


def _structure_shapes(
    config: Config, samples: list[str]
) -> tuple[dict[tuple[str, str], object], list[Finding]]:
    """Read the kept structure outlines of the structures step, per sample and name.

    Parameters
    ----------
    config
        The configuration (its structure names, and the output folder).
    samples
        Samples in the export.

    Returns
    -------
    tuple
        GeoDataFrames (µm, indexed by structure ID, with ``structure_id``, ``area_um2`` and
        ``vessel_like``) by (sample ID, structure name), and findings. Samples without kept
        structures of a name are left out; a warning names those that the last run of the
        structures step did not analyze (for example added to the configuration since).

    Raises
    ------
    StructureFileError
        When the structures step has not finished, or anzu's current outlines are missing or
        cannot be told from an edited file.
    """
    import geopandas as gpd
    from shapely.geometry import shape

    exported = [s for s in config.samples if s.id in samples]
    names = dict.fromkeys(e.name for s in exported for e in s.structures)
    if names and not has_finished(config.output_dir, "structures"):
        raise StructureFileError("the structures step has not finished")
    out = {}
    findings = []
    for name in names:
        path = current_file(config.output_dir, f"structures/{name}.geojson")
        # Read after current_file, which gives an error when there is no record.
        written = read_record(config.output_dir)["current"]
        for sample in exported:
            if (any(e.name == name for e in sample.structures) and (path is None
                    or output_names(name, sample.id)["labels"] not in written)):  # fmt: skip
                findings.append(Finding("warn", "export", f"{name}: left out: no outlines from "
                                        "the structures step", sample.id))  # fmt: skip
        if path is None:
            continue
        features = json.loads(path.read_text())["features"]
        for sid in samples:
            rows = [f for f in features if f["properties"]["sample_id"] == sid]
            if not rows:
                continue
            ids = [f["properties"]["structure_id"] for f in rows]
            frame = gpd.GeoDataFrame(
                {
                    "structure_id": ids,
                    "area_um2": [f["properties"]["area_um2"] for f in rows],
                    "vessel_like": [bool(f["properties"].get("vessel_like")) for f in rows],
                },
                geometry=[shape(f["geometry"]) for f in rows],
                index=pd.Index(ids),
            )
            out[(sid, name)] = frame
    return out, findings


def export_spatialdata(config: Config, inputs: list | None = None) -> ExportRun:
    """Write ``anzu_spatialdata.zarr`` (tables, outlines and optionally images).

    Parameters
    ----------
    config
        The configuration (``export.images`` and ``export.image_um``).
    inputs
        Inspection results (needed for images), or None to inspect again.

    Returns
    -------
    ExportRun
        The store's path, a summary and findings.
    """
    import geopandas as gpd
    from spatialdata import SpatialData
    from spatialdata.models import ShapesModel, TableModel
    from spatialdata.transformations import Identity

    output_dir = Path(config.output_dir)
    mdata, findings = _load(config)
    if mdata is None:
        return ExportRun(None, {}, findings)
    tables = modality_tables(mdata)
    sample_of = mdata.obs["sample_id"].astype(str)
    samples = list(dict.fromkeys(sample_of))
    try:
        structure_shapes, left_out = _structure_shapes(config, samples)
    except StructureFileError as err:
        # Stop before the store is replaced by one without these outlines.
        findings.append(Finding("fail", "export", f"structure outlines: {err}. "
                                f"{RUN_STRUCTURES}"))  # fmt: skip
        return ExportRun(None, {}, findings)
    findings += left_out
    shapes, images, summary = {}, {}, {"samples": {}, "images": config.export.images}
    for sid in samples:
        keep = mdata.obs_names[(sample_of == sid).to_numpy()]
        counts = {}
        for kind, suffix in (("cell", "cells"), ("nucleus", "nuclei")):
            frame = _outlines(output_dir, sid, kind, keep)
            if frame.empty:
                continue
            frame = gpd.GeoDataFrame(frame[["cell_key", "geometry"]].reset_index(drop=True))
            if kind == "cell":
                frame = frame.set_index("cell_key", drop=False).rename_axis(None)
            shapes[f"{sid}_{suffix}"] = ShapesModel.parse(frame, transformations={sid: Identity()})
            counts[f"n_{suffix}"] = len(frame)
        summary["samples"][sid] = counts
    for (sid, name), frame in structure_shapes.items():
        shapes[f"{sid}_{name}"] = ShapesModel.parse(frame, transformations={sid: Identity()})
        summary["samples"][sid][f"n_{name}"] = len(frame)
    if config.export.images != "none":
        from anzu.steps import run_inspect  # imported here: steps imports this module

        by_id = {i.sample_id: i for i in (inputs or run_inspect(config, record=False))}
        # Images are read from the original files, which may be missing now (a drive that is
        # not connected). Do not replace a store that has them by one that does not.
        no_images = [s for s in samples if s in by_id and not by_id[s].usable]
        store = output_dir / "anzu_spatialdata.zarr" / "images"
        lost = [s for s in no_images
                if (store / f"{s}_dapi").exists() or (store / f"{s}_protein").exists()]  # fmt: skip
        if lost:
            findings.append(Finding(
                "fail", "export", f"the images of {', '.join(lost)} are missing or cannot be used "
                "(see Inputs), and the earlier SpatialData export has them, so it is kept. Make "
                "the images available (for example, connect the drive) and export again, or set "
                "export.images to none"))  # fmt: skip
            return ExportRun(None, {}, findings)
        for sid in no_images:
            findings.append(Finding("warn", "export", "SpatialData export without images: the "
                                    "inputs cannot be used (see Inputs)", sid))  # fmt: skip
        for sample in config.samples:
            info = by_id.get(sample.id)
            if sample.id not in samples or info is None or not info.usable:
                continue
            src = sources_for(sample, info)
            if src.frame.source != "protein":  # else the stain is a channel of the next one
                element, meta = _image_element(src.frame.nuclear_image(),
                                               scale_matrix(src.frame.pixel_size_um), None,
                                               sample.id, config.export.images,
                                               config.export.image_um)  # fmt: skip
                images[f"{sample.id}_dapi"] = element
                summary["samples"][sample.id]["dapi"] = meta
            if src.protein is None:
                continue
            element, meta = _image_element(src.protein.image(), src.protein.matrix,
                                           src.protein.channel_names, sample.id,
                                           config.export.images,
                                           config.export.image_um)  # fmt: skip
            images[f"{sample.id}_protein"] = element
            summary["samples"][sample.id]["protein"] = meta
    for name, table in tables.items():
        # Each table row is a cell of one sample's cell outlines (the region it annotates).
        # A modality's table annotates the samples that have that modality.
        table_samples = set(table.obs["sample_id"].astype(str))
        table.obs["region"] = pd.Categorical(table.obs["sample_id"].astype(str) + "_cells")
        table.obs["instance_key"] = table.obs_names.astype(str)
        regions = [f"{s}_cells" for s in samples
                   if f"{s}_cells" in shapes and s in table_samples]  # fmt: skip
        tables[name] = TableModel.parse(table, region=regions, region_key="region",
                                        instance_key="instance_key")  # fmt: skip
    sdata = SpatialData(images=images, shapes=shapes, tables=tables)
    path = output_dir / "anzu_spatialdata.zarr"
    partial = output_dir / "anzu_spatialdata.zarr.partial"
    shutil.rmtree(partial, ignore_errors=True)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=UserWarning, module="spatialdata")
        sdata.write(partial)
    # From here on the results change, until run_export records the export.
    mark_unfinished(config, "export-spatialdata")
    shutil.rmtree(path, ignore_errors=True)
    partial.rename(path)
    summary["path"] = str(path)
    findings.append(Finding("pass", "export", (
        f"SpatialData export with {len(samples)} sample(s), {mdata.n_obs:,} cells, "
        f"images: {config.export.images}")))  # fmt: skip
    return ExportRun(path, summary, findings)


def add_images(
    sdata: object,
    config_path: Path | str,
    samples: list[str] | None = None,
    which: tuple[str, ...] = ("dapi", "protein"),
) -> list[str]:
    """Add full-resolution images to a loaded SpatialData export, without copying them.

    The images are read lazily from the original files (the Xenium DAPI and the protein
    image named in the configuration) and placed with the same transforms anzu used for
    quantification, so they line up with the outlines. Nothing is copied until the element
    is written: ``sdata.write_element(name)`` stores it in the Zarr store (large for whole
    slides).

    Parameters
    ----------
    sdata
        SpatialData object, for example from ``spatialdata.read_zarr("anzu_spatialdata.zarr")``.
    config_path
        The anzu configuration file of the run.
    samples
        Sample IDs to add images for; all samples in the export when None.
    which
        ``"dapi"`` (Xenium DAPI; samples without transcriptomics get none, their nuclear
        stain is a channel of the protein image), ``"protein"`` (every protein channel;
        samples without a protein image get none), or both.

    Returns
    -------
    list of str
        Names of the added image elements (``<sample>_dapi``, ``<sample>_protein``).
    """
    from anzu.config import load_config
    from anzu.inputs import inspect_inputs

    config = load_config(config_path)
    by_id = {i.sample_id: i for i in inspect_inputs(config)}
    wanted = samples or [s.id for s in config.samples]
    added = []
    for sample in config.samples:
        info = by_id.get(sample.id)
        if sample.id not in wanted or info is None or not info.usable:
            continue
        src = sources_for(sample, info)
        if "dapi" in which and src.frame.source != "protein":
            element, _ = _image_element(src.frame.nuclear_image(),
                                        scale_matrix(src.frame.pixel_size_um), None,
                                        sample.id, "copy", 0.0)  # fmt: skip
            sdata.images[f"{sample.id}_dapi"] = element
            added.append(f"{sample.id}_dapi")
        if "protein" in which and src.protein is not None:
            element, _ = _image_element(src.protein.image(), src.protein.matrix,
                                        src.protein.channel_names, sample.id, "copy",
                                        0.0)  # fmt: skip
            sdata.images[f"{sample.id}_protein"] = element
            added.append(f"{sample.id}_protein")
    return added


# ---- Seurat -----------------------------------------------------------------------------


def r_script() -> Path:
    """Location of the bundled R script ``anzu_to_seurat.R``.

    Returns
    -------
    Path
        The script inside the installed package, or in the source tree's ``r/`` folder when
        anzu runs from a source checkout.
    """
    packaged = resources.files("anzu") / "r" / "anzu_to_seurat.R"
    if packaged.is_file():
        return Path(str(packaged))
    return Path(__file__).resolve().parents[2] / "r" / "anzu_to_seurat.R"


def write_outlines_h5(path: Path, outlines: pd.DataFrame, cells: pd.Index) -> None:
    """Write outlines as vertex tables in HDF5, the form Seurat's segmentations take.

    One group per kind (``cell``, ``nucleus``), each with datasets ``cell`` (position of the
    cell in ``cells``, 1-based for R), ``x`` and ``y`` (µm), one row per vertex. Rings are
    closed (the first vertex is repeated at the end). Only the largest nucleus of each cell
    is kept, because a Seurat segmentation holds one polygon per cell.

    Parameters
    ----------
    path
        Output file.
    outlines
        Rows of the outlines table (cell keys and polygons in µm).
    cells
        Cell keys in the order of the exported tables.
    """
    import h5py
    import shapely

    position = pd.Series(np.arange(1, len(cells) + 1), index=cells)
    with h5py.File(path, "w") as h5:
        for kind in ("cell", "nucleus"):
            frame = outlines[outlines["kind"] == kind]
            if kind == "nucleus" and not frame.empty:
                area = shapely.area(frame.geometry.to_numpy())
                frame = frame.assign(_area=area).sort_values("_area", ascending=False)
                frame = frame.drop_duplicates("cell_key")
            rings = shapely.get_exterior_ring(frame.geometry.to_numpy())
            coords, index = shapely.get_coordinates(rings, return_index=True)
            group = h5.create_group(kind)
            group.create_dataset("cell", data=position.loc[frame["cell_key"]].to_numpy()[index]
                                 .astype(np.int32), compression="gzip")  # fmt: skip
            group.create_dataset("x", data=coords[:, 0].astype(np.float32), compression="gzip")
            group.create_dataset("y", data=coords[:, 1].astype(np.float32), compression="gzip")


def export_seurat(config: Config) -> ExportRun:
    """Write the Seurat export's inputs and build ``anzu_seurat.rds`` with R if available.

    Writes ``export/seurat/rna.h5ad`` and ``protein.h5ad`` (those the run has),
    ``outlines.h5`` and a copy of the R script, then runs
    ``<export.rscript> anzu_to_seurat.R export/seurat anzu_seurat.rds``.

    Parameters
    ----------
    config
        The configuration.

    Returns
    -------
    ExportRun
        The ``.rds`` path (None if R was not run or failed), a summary and findings.
    """
    output_dir = Path(config.output_dir)
    mdata, findings = _load(config)
    if mdata is None:
        return ExportRun(None, {}, findings)
    target = folder(output_dir, "export/seurat")
    tables = modality_tables(mdata)
    # From here on the results change, until run_export records the export.
    mark_unfinished(config, "export-seurat")
    import anndata as ad

    # With pandas 3, anndata writes text columns as "nullable string" arrays, which
    # anndataR 1.0 cannot read yet (the cell table would be lost). Plain string arrays hold
    # the same values and every reader supports them.
    # A table left by an earlier run with other modalities would end up in the object.
    for name in {"rna", "protein"} - set(tables):
        (target / f"{name}.h5ad").unlink(missing_ok=True)
    with ad.settings.override(allow_write_nullable_strings=False):
        for name, table in tables.items():
            table.write_h5ad(target / f"{name}.h5ad", compression="gzip")
    # The cell order of the Seurat object, which the outlines refer to: the RNA table's cells,
    # then those of samples without transcriptomics. The R script builds the same order.
    cells = pd.Index(list(dict.fromkeys(c for t in tables.values() for c in t.obs_names)))
    samples = list(dict.fromkeys(mdata.obs["sample_id"].astype(str)))
    outlines = pd.concat([pd.concat([_outlines(output_dir, s, "cell", cells),
                                     _outlines(output_dir, s, "nucleus", cells)])
                          for s in samples], ignore_index=True)  # fmt: skip
    write_outlines_h5(target / "outlines.h5", outlines, cells)
    script = target / "anzu_to_seurat.R"
    shutil.copyfile(r_script(), script)
    rds = output_dir / "anzu_seurat.rds"
    cmd = [config.export.rscript, str(script), str(target), str(rds)]
    summary = {"inputs": str(target), "command": " ".join(cmd), "n_cells": len(cells)}
    if shutil.which(config.export.rscript) is None:
        findings.append(Finding("warn", "export", (
            f"{config.export.rscript} not found, so the Seurat object was not built; the "
            f"inputs are in {target}. Build it in R with: {' '.join(cmd)}")))  # fmt: skip
        return ExportRun(None, summary, findings)
    t0 = time.perf_counter()
    done = subprocess.run(cmd, capture_output=True, text=True)
    summary["r_seconds"] = round(time.perf_counter() - t0, 1)
    if done.returncode != 0:
        tail = "\n".join((done.stderr or done.stdout).strip().splitlines()[-8:])
        findings.append(Finding("fail", "export", (
            f"the R script stopped (exit code {done.returncode}); its last messages: {tail}. "
            f"Rerun in R with: {' '.join(cmd)}")))  # fmt: skip
        return ExportRun(None, summary, findings)
    summary["path"] = str(rds)
    findings.append(Finding("pass", "export", (
        f"Seurat object with {len(cells):,} cells written to {rds.name} "
        f"({summary['r_seconds']} s in R)")))  # fmt: skip
    return ExportRun(rds, summary, findings)


def run_export(config: Config, to: str) -> ExportRun:
    """Run one export, record it in run.json and the report.

    Parameters
    ----------
    config
        The configuration.
    to
        ``"seurat"`` or ``"spatialdata"``.

    Returns
    -------
    ExportRun
        The export's result.
    """
    from anzu.report.builder import build_report

    start = time.perf_counter()
    # The export marks itself in run.json only after it has read anzu.h5mu (and, for
    # SpatialData, written the new store). Reading run.json first stops it at an
    # unreadable file before that work, as run_inspect does for the other steps.
    read_run(config.output_dir)
    result = export_seurat(config) if to == "seurat" else export_spatialdata(config)
    # An export that stopped early, with a failed check, has not marked itself yet.
    mark_unfinished(config, f"export-{to}")
    results_path = folder(config.output_dir, "results") / "export.json"
    results = read_json(results_path) or {"exports": {}, "findings": [], "figures": []}
    results["exports"][to] = result.summary
    # Keep the other export's findings; replace this one's.
    results["findings"] = [f for f in results["findings"] if f.get("export") != to] + [
        {**f.to_dict(), "export": to} for f in result.findings
    ]
    write_json(results_path, results)
    record_step(config, f"export-{to}", time.perf_counter() - start, worst_level(result.findings))
    build_report(config.output_dir, config.project)
    return result
