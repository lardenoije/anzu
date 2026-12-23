"""Cell identity and coordinate checks.

These checks target the errors found in the proof of concept: joining cells on a modified
ID, and coordinates that were bounding-box corners or centers instead of polygon centroids.
For every sample they build the cell table (one row per cell, keyed by ``cell_key``) and
check:

- duplicate cell IDs within the sample (would make keys ambiguous);
- cells in the count table without an outline, and outlines without a table row;
- the distance between the platform's centroids and anzu's polygon centroids (expected to be
  near zero; a systematic offset means a coordinate or ID error);
- cells partly or fully outside the protein image (cannot be quantified fully), for samples
  with a protein image.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import shapely

from anzu.config import IdsQcConfig
from anzu.findings import Finding
from anzu.geometry import invert_affine, polygon_centroids, transform_geometries
from anzu.ids import duplicated_ids, make_cell_keys

if TYPE_CHECKING:
    from anzu.sources import CellData

#: ``protein_coverage`` of the cells of a sample without a protein image.
NO_PROTEIN = "no protein image"

#: Columns of the cell table, in order.
CELL_TABLE_COLUMNS: tuple[str, ...] = (
    "sample_id", "cell_id", "cell_key", "centroid_x_um", "centroid_y_um",
    "platform_centroid_x_um", "platform_centroid_y_um", "centroid_offset_um", "cell_area_um2",
    "n_nuclei", "has_outline", "protein_coverage",
)  # fmt: skip


@dataclass
class IdCheckResult:
    """Cell table and summary for one sample.

    Parameters
    ----------
    sample_id
        Sample ID.
    cells
        The cell table (see ``CELL_TABLE_COLUMNS``).
    summary
        Counts and offset statistics.
    findings
        Pass, warn and fail messages.
    """

    sample_id: str
    cells: pd.DataFrame
    summary: dict
    findings: list[Finding] = field(default_factory=list)


def protein_coverage(
    outlines_um: np.ndarray, matrix_px_to_um: np.ndarray, shape_yx: tuple[int, int]
) -> np.ndarray:
    """Classify each cell outline as inside, partly inside or outside the protein image.

    The outlines are moved into the protein image's pixel frame, where the image is the
    rectangle [0, width] × [0, height]. An outline whose bounding box lies within it is
    ``inside``; one whose bounding box misses it is ``outside``; the rest are ``partial``.

    Parameters
    ----------
    outlines_um
        Cell outlines in reference µm.
    matrix_px_to_um
        Affine matrix from protein pixels to reference µm.
    shape_yx
        (height, width) of the protein image in pixels.

    Returns
    -------
    numpy.ndarray
        One of ``"inside"``, ``"partial"``, ``"outside"`` per outline.
    """
    outlines_px = transform_geometries(outlines_um, invert_affine(matrix_px_to_um))
    bounds = shapely.bounds(outlines_px)  # (minx, miny, maxx, maxy) per outline
    h, w = shape_yx
    inside = (bounds[:, 0] >= 0) & (bounds[:, 1] >= 0) & (bounds[:, 2] <= w) & (bounds[:, 3] <= h)
    outside = (bounds[:, 2] <= 0) | (bounds[:, 3] <= 0) | (bounds[:, 0] >= w) | (bounds[:, 1] >= h)
    return np.where(inside, "inside", np.where(outside, "outside", "partial"))


def check_cell_ids(
    sample_id: str,
    data: CellData,
    protein: tuple[np.ndarray, tuple[int, int]] | None,
    settings: IdsQcConfig,
) -> IdCheckResult:
    """Build the cell table of one sample and run the identity and coordinate checks.

    Parameters
    ----------
    sample_id
        Sample ID.
    data
        Cell IDs, outlines and the platform's centroids, from the sample's cell source.
    protein
        For a sample with a protein image: the affine matrix from protein pixels to µm of
        the reference frame (from the placement check) and the image's (height, width) in
        pixels. None without a protein image: the coverage check is then left out and
        ``protein_coverage`` is ``"no protein image"``.
    settings
        Thresholds.

    Returns
    -------
    IdCheckResult
        The cell table, summary and findings.
    """
    findings: list[Finding] = []

    def add(level: str, message: str) -> None:
        findings.append(Finding(level, "cell_ids", message, sample_id))

    table_ids = np.asarray(data.cell_ids, dtype=str)
    outlines = data.cell_boundaries
    outline_ids = outlines.index.astype(str).to_numpy()

    dup_table, dup_outlines = duplicated_ids(table_ids), duplicated_ids(outline_ids)
    if dup_table or dup_outlines:
        add(
            "fail",
            f"{len(dup_table)} duplicated cell IDs in the count table and {len(dup_outlines)} "
            f"among the outlines (first: {(dup_table + dup_outlines)[:3]})",
        )

    # Polygon centroids and areas of the outlines, then aligned to the table's cell order.
    geoms = outlines.geometry.to_numpy()
    centroids = polygon_centroids(geoms)
    per_outline = pd.DataFrame(
        {
            "centroid_x_um": centroids[:, 0],
            "centroid_y_um": centroids[:, 1],
            "cell_area_um2": shapely.area(geoms),
            "protein_coverage": (
                protein_coverage(geoms, *protein) if protein is not None else NO_PROTEIN
            ),
        },
        index=pd.Index(outline_ids, name="cell_id"),
    )
    # Degenerate outlines (no area, see read_boundaries) cannot be measured.
    degenerate = (
        outlines["degenerate"].to_numpy() if "degenerate" in outlines else shapely.is_empty(geoms)
    )
    per_outline.loc[degenerate, "protein_coverage"] = "degenerate outline"
    per_outline = per_outline[~per_outline.index.duplicated()]
    aligned = per_outline.reindex(table_ids)
    has_outline = aligned["centroid_x_um"].notna().to_numpy()
    n_degenerate_nuclei = (
        int(data.nucleus_boundaries["degenerate"].sum())
        if data.nucleus_boundaries is not None and "degenerate" in data.nucleus_boundaries
        else 0
    )
    # Hash-based set difference (np.setdiff1d is quadratic for string IDs).
    orphans = pd.Index(outline_ids).difference(pd.Index(table_ids))

    if data.nucleus_boundaries is not None:
        n_nuclei = data.nucleus_boundaries["cell_id"].astype(str).value_counts().reindex(table_ids)
        n_nuclei = n_nuclei.fillna(0).astype(int).to_numpy()
    else:
        n_nuclei = np.full(len(table_ids), -1)  # unknown

    # Without the platform's own centroids (a cell source that gives none) the offset check
    # has nothing to compare and is left out.
    platform = (np.asarray(data.platform_centroids, dtype=np.float64)
                if data.platform_centroids is not None
                else np.full((len(table_ids), 2), np.nan))  # fmt: skip
    offset_xy = platform - aligned[["centroid_x_um", "centroid_y_um"]].to_numpy()
    offset = np.hypot(offset_xy[:, 0], offset_xy[:, 1])

    cells = pd.DataFrame(
        {
            "sample_id": sample_id,
            "cell_id": table_ids,
            "cell_key": make_cell_keys(sample_id, table_ids),
            "centroid_x_um": aligned["centroid_x_um"].to_numpy(),
            "centroid_y_um": aligned["centroid_y_um"].to_numpy(),
            "platform_centroid_x_um": platform[:, 0],
            "platform_centroid_y_um": platform[:, 1],
            "centroid_offset_um": offset,
            "cell_area_um2": aligned["cell_area_um2"].to_numpy(),
            "n_nuclei": n_nuclei,
            "has_outline": has_outline,
            "protein_coverage": aligned["protein_coverage"].fillna("no outline").to_numpy(),
        }
    )[list(CELL_TABLE_COLUMNS)]

    # Summary statistics. The offsets are summarized over cells with an outline and a
    # platform centroid.
    valid = has_outline & np.isfinite(offset)
    coverage = cells["protein_coverage"].value_counts()
    summary = {
        "n_cells": len(cells),
        "n_with_outline": int(has_outline.sum()),
        "n_without_outline": int((~has_outline).sum()),
        "n_degenerate_outlines": int(degenerate.sum()),
        "n_degenerate_nuclei": n_degenerate_nuclei,
        "n_outlines_without_cell": len(orphans),
        "n_duplicated_ids": len(dup_table) + len(dup_outlines),
        "n_without_nucleus": int((n_nuclei == 0).sum()),
        "n_multinucleate": int((n_nuclei > 1).sum()),
        "offset_median_um": float(np.median(offset[valid])) if valid.any() else None,
        "offset_p95_um": float(np.percentile(offset[valid], 95)) if valid.any() else None,
        "offset_max_um": float(offset[valid].max()) if valid.any() else None,
        "offset_mean_dx_um": float(offset_xy[valid, 0].mean()) if valid.any() else None,
        "offset_mean_dy_um": float(offset_xy[valid, 1].mean()) if valid.any() else None,
        "n_inside": int(coverage.get("inside", 0)),
        "n_partial": int(coverage.get("partial", 0)),
        "n_outside": int(coverage.get("outside", 0)),
    }

    # Findings, with the thresholds used.
    n_missing = summary["n_without_outline"] - summary["n_degenerate_outlines"]
    if n_missing > 0:
        add("warn", f"{n_missing} cells in the count table have no outline")
    if summary["n_degenerate_outlines"] or n_degenerate_nuclei:
        add(
            "info",
            f"{summary['n_degenerate_outlines']} cell outlines and {n_degenerate_nuclei} nucleus "
            "outlines are degenerate (no area); these cells are left out of coordinate checks "
            "and cannot be quantified",
        )
    if summary["n_outlines_without_cell"]:
        add("warn", f"{summary['n_outlines_without_cell']} outlines have no row in the count table")
    median = summary["offset_median_um"]
    if median is not None:
        text = (
            f"median distance between platform and polygon centroids is {median:.3f} µm "
            f"(mean dx {summary['offset_mean_dx_um']:+.3f}, "
            f"dy {summary['offset_mean_dy_um']:+.3f} µm; "
            f"warn above {settings.centroid_offset_warn_um} µm, fail above "
            f"{settings.centroid_offset_fail_um} µm)"
        )
        if median > settings.centroid_offset_fail_um:
            add("fail", text + ": coordinates or IDs do not match")
        elif median > settings.centroid_offset_warn_um:
            add("warn", text)
        else:
            add("pass", text)
    if protein is not None:
        outside_fraction = (summary["n_partial"] + summary["n_outside"]) / max(
            summary["n_with_outline"], 1
        )
        summary["fraction_partial_or_outside"] = outside_fraction
        text = (
            f"{summary['n_partial']} cells partly and {summary['n_outside']} fully outside the "
            f"protein image ({outside_fraction:.2%}; warn above "
            f"{settings.outside_image_warn_fraction:.0%})"
        )
        add("warn" if outside_fraction > settings.outside_image_warn_fraction else "pass", text)
    else:
        # No protein image: the coverage counts do not apply.
        for key in ("n_inside", "n_partial", "n_outside"):
            summary[key] = None
        summary["fraction_partial_or_outside"] = None
    if not (dup_table or dup_outlines):
        add("pass", f"{summary['n_cells']} cells, all with unique IDs")

    return IdCheckResult(sample_id, cells, summary, findings)
