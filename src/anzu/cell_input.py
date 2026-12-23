"""Cells from a file, for samples without transcriptomics: read once, checked, and kept.

Reading the outlines of a whole section from GeoJSON or a label image takes seconds to a
minute, and every step starts by inspecting the inputs. So the first inspection reads the
file, compares the outlines with the image (:mod:`anzu.qc.outline_fit`) and writes both
results to ``cells/`` in the output folder: ``<sample>.parquet`` (the outlines in µm, in the
layout of :mod:`anzu.outlines`) and ``<sample>.json`` (counts and the comparison). Later
steps read those, as long as the outline files, the image and the settings about them are
unchanged.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely

from anzu import __version__
from anzu.config import IdsQcConfig, SampleConfig
from anzu.findings import Finding
from anzu.geometry import scale_matrix
from anzu.ids import duplicated_ids
from anzu.io.cell_outlines import read_outlines_for
from anzu.io.images import TiledImage
from anzu.io.protein import ProteinImageInfo
from anzu.outlines import OutlineWriter, outline_table, read_outlines
from anzu.outputs import file_identity, folder, read_json, write_json
from anzu.qc.ids import protein_coverage
from anzu.qc.outline_fit import OutlineFit, measure_fit


@dataclass
class CellFileInfo:
    """What was read from a sample's cell outline files.

    Parameters
    ----------
    path
        The outlines in anzu's own form (``cells/<sample>.parquet``, µm).
    file
        Name of the file the cells come from.
    kind
        ``"polygons"`` or ``"mask"``.
    n_cells, n_nuclei
        Number of cells, and of nuclei (None without nuclei).
    n_degenerate
        Cells whose outline has no area.
    n_outside
        Cells partly or fully outside the image.
    duplicated
        Up to three cell IDs that occur more than once.
    ids_from_file
        Whether the cell IDs come from the file (also when some cells had none there and got
        a new ID); False when the file has no IDs and the cells were numbered.
    fit
        Comparison of the outlines with the nuclear stain.
    fit_other_units
        The same with the coordinates read in the other unit, when the outlines do not fit
        as configured; otherwise None.
    notes
        Remarks from reading the file.
    """

    path: str
    file: str
    kind: str
    n_cells: int
    n_nuclei: int | None
    n_degenerate: int
    n_outside: int
    duplicated: list[str]
    ids_from_file: bool
    fit: OutlineFit
    fit_other_units: OutlineFit | None = None
    notes: list[str] = field(default_factory=list)

    @classmethod
    def from_dict(cls, values: dict) -> CellFileInfo:
        """Rebuild the information from its JSON form.

        Parameters
        ----------
        values
            Output of ``dataclasses.asdict``.

        Returns
        -------
        CellFileInfo
            The information.
        """
        other = values["fit_other_units"]
        return cls(**{**values, "fit": OutlineFit.from_dict(values["fit"]),
                      "fit_other_units": None if other is None
                      else OutlineFit.from_dict(other)})  # fmt: skip


def read_cells(sample: SampleConfig, protein: ProteinImageInfo, output_dir: Path) -> CellFileInfo:
    """Read and compare a sample's cell outlines, or reuse an earlier result.

    Parameters
    ----------
    sample
        The sample's configuration, with a ``cells`` section.
    protein
        Metadata of its protein image, with a pixel size and the nuclear channel.
    output_dir
        The run's output folder.

    Returns
    -------
    CellFileInfo
        Counts, comparison and the path of the outlines.

    Raises
    ------
    ValueError
        If a file is missing or cannot be used.
    """
    config = sample.cells
    pixel_um = float(protein.pixel_size_um)
    channel = protein.channel_names.index(sample.protein.nuclear_channel)
    key = hashlib.sha256(
        json.dumps([
            __version__, config.model_dump(mode="json"), pixel_um, channel,
            [file_identity(p) for p in (*config.paths, Path(protein.path))],
        ]).encode()
    ).hexdigest()[:16]  # fmt: skip
    target = folder(output_dir, "cells")
    table_path, info_path = target / f"{sample.id}.parquet", target / f"{sample.id}.json"
    known = read_json(info_path)
    if known is not None and known["key"] == key and table_path.is_file():
        return CellFileInfo.from_dict(known["info"])

    shape = tuple(protein.shape[1:])
    outlines = read_outlines_for(config, pixel_um, shape)
    image = TiledImage(protein.path, only_channel=channel)
    fit = measure_fit(image, pixel_um, outlines.cells, outlines.nuclei)
    other = None
    if config.polygons is not None and (fit.correlation is None or fit.correlation < 0.2):
        # The likeliest mistake: pixels read as µm or the reverse. Try the other unit, so
        # the message can say so.
        factor = 1 / pixel_um if config.units == "image_px" else pixel_um
        other = measure_fit(image, pixel_um, _scaled(outlines.cells, factor),
                            _scaled(outlines.nuclei, factor))  # fmt: skip
    geoms = outlines.cells.geometry.to_numpy()
    usable = geoms[~shapely.is_empty(geoms)]
    coverage = protein_coverage(usable, scale_matrix(pixel_um), shape)
    with OutlineWriter(table_path) as writer:
        writer.add(outline_table(sample.id, outlines.cells, outlines.nuclei))
    source = config.polygons if config.polygons is not None else config.mask
    info = CellFileInfo(
        path=str(table_path),
        file=Path(source).name,
        kind="polygons" if config.polygons is not None else "mask",
        n_cells=len(geoms),
        n_nuclei=None if outlines.nuclei is None else len(outlines.nuclei),
        n_degenerate=len(geoms) - len(usable),
        n_outside=int((coverage != "inside").sum()),
        duplicated=duplicated_ids(outlines.cells["cell_id"])[:3],
        ids_from_file=outlines.ids_from_file,
        fit=fit,
        fit_other_units=other,
        notes=outlines.notes,
    )
    write_json(info_path, {"key": key, "info": asdict(info)})
    return info


def _scaled(table: gpd.GeoDataFrame | None, factor: float) -> gpd.GeoDataFrame | None:
    """Copy of an outline table with all coordinates multiplied by a factor."""
    if table is None:
        return None
    geoms = shapely.transform(table.geometry.to_numpy(), lambda xy: xy * factor)
    return gpd.GeoDataFrame({"cell_id": table["cell_id"].to_numpy()}, geometry=geoms)


def cell_findings(info: CellFileInfo, sample: SampleConfig, settings: IdsQcConfig) -> list[Finding]:
    """Judge what was read: whether the IDs are unique and the outlines belong to the image.

    Parameters
    ----------
    info
        What was read.
    sample
        The sample's configuration.
    settings
        Thresholds (``qc.ids``).

    Returns
    -------
    list of Finding
        Findings with the check ``"cells"``; a ``fail`` means the cells cannot be used.
    """
    out: list[Finding] = []

    def add(level: str, message: str) -> None:
        out.append(Finding(level, "cells", message, sample.id))

    nuclei = ("no nuclei, so only whole cells are measured" if info.n_nuclei is None
              else f"{info.n_nuclei:,} nuclei")  # fmt: skip
    add("pass", f"{info.n_cells:,} cells read from {info.file} ({nuclei})")
    for note in info.notes:
        add("info", note)
    if info.duplicated:
        add("fail", f"cell IDs occur more than once (first: {', '.join(info.duplicated)}); every "
            "cell needs its own ID")  # fmt: skip

    fit = info.fit
    if settings.outline_fit_min_correlation <= -1:
        add("info", "the outlines were not checked against the nuclear stain "
            "(qc.ids.outline_fit_min_correlation: -1)")  # fmt: skip
        return out
    what = "nuclei" if fit.used_nuclei else "centers of the cells"
    stain = f"the nuclear stain ({sample.protein.nuclear_channel})"
    hint = _unit_hint(info, sample)
    minimum = settings.outline_fit_min_correlation
    if fit.correlation is None:
        add("fail", f"the cell outlines cannot be compared with {stain}: they lie where the image "
            f"has no signal or outside it. {hint}")  # fmt: skip
        return out
    score = f"correlation {fit.correlation:.2f}, at least {minimum:g} expected"
    # A better position only means something when the outlines do follow the stain there.
    moved = fit.distance_um if fit.best_correlation >= max(minimum, 0.1) else 0.0
    dx, dy = fit.shift_um
    move = (f"they would fit best after moving them {dx:+.1f} µm in x (right) and {dy:+.1f} µm "
            f"in y (down), where the correlation is {fit.best_correlation:.2f}")  # fmt: skip
    if fit.correlation < minimum:
        add("fail", f"the cell outlines do not follow {stain} of the protein image ({score}). "
            + (f"As they are, {move}. " if moved > settings.outline_shift_warn_um else "")
            + hint)  # fmt: skip
    elif moved > settings.outline_shift_fail_um:
        add("fail", f"the cell outlines are displaced: {move} (fail above "
            f"{settings.outline_shift_fail_um:g} µm). Were they drawn on this version of the "
            "image?")  # fmt: skip
    elif moved > settings.outline_shift_warn_um:
        add("warn", f"the cell outlines may be displaced: {move} (warn above "
            f"{settings.outline_shift_warn_um:g} µm)")  # fmt: skip
    else:
        add("pass", f"the {what} follow {stain} of the protein image ({score})")
    return out


def _unit_hint(info: CellFileInfo, sample: SampleConfig) -> str:
    """Advice for outlines that do not fit: the other unit when that fits, else what to check.

    Parameters
    ----------
    info
        What was read.
    sample
        The sample's configuration.

    Returns
    -------
    str
        One or two sentences.
    """
    other = info.fit_other_units
    if other is not None and other.correlation is not None and other.correlation >= 0.2:
        right = "um" if sample.cells.units == "image_px" else "image_px"
        return (f"They do fit (correlation {other.correlation:.2f}) when the coordinates are read "
                f"as {right}: set cells.units to {right}.")  # fmt: skip
    units = " and cells.units" if info.kind == "polygons" else ""
    return (f"Check that they were drawn on this image, at full resolution and not cropped or "
            f"rotated, and check protein.nuclear_channel{units}.")  # fmt: skip


def load_outlines(info: CellFileInfo, kind: str) -> gpd.GeoDataFrame:
    """Load the outlines kept by :func:`read_cells`, in the form every cell source returns.

    Parameters
    ----------
    info
        What was read.
    kind
        ``"cell"`` or ``"nucleus"``.

    Returns
    -------
    geopandas.GeoDataFrame
        Columns ``cell_id``, ``degenerate`` and ``geometry`` (µm); cell outlines are indexed
        by ``cell_id``.
    """
    table = read_outlines(Path(info.path), kind=kind)
    table = table[["cell_id", "degenerate", "geometry"]].reset_index(drop=True)
    table["cell_id"] = np.asarray(table["cell_id"], dtype=object)
    if kind == "cell":
        table.index = pd.Index(table["cell_id"], name="cell_id")
    return table
