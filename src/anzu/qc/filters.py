"""Cell filters: RNA quality and protein outliers, with what each filter removes.

Filters never remove cells from the data. They add pass/fail columns to the per-cell QC
table (``tables/cells_qc.parquet``), and the later steps use the cells that pass all of
them (``keep``). Every threshold is a setting, and the report shows how many cells each
filter removes per sample.

A sample without transcriptomics has no RNA filters, and one without a protein image no
protein filters.

RNA filters (per cell, from the Xenium cell table):

- ``pass_rna_counts``: at least ``rna.filters.min_counts`` gene counts;
- ``pass_rna_genes``: at least ``rna.filters.min_genes`` genes detected;
- ``pass_rna_controls`` (optional): control probe plus control codeword counts at most
  ``rna.filters.max_control_fraction`` of all counts.

Protein filters (per sample, on the whole-cell means of the quantification step):

- ``pass_protein_measured``: the cell has protein pixels (it lies at least partly inside the
  protein image) and is not zero in every channel (zero everywhere means the cell lies in the
  zero-filled area outside the scanned region);
- ``pass_protein_intensity``: total intensity (sum of the cell means over all channels except
  the nuclear channel and excluded channels) not in the top
  ``protein.filters.top_intensity_percent`` or bottom ``bottom_intensity_percent`` of the
  sample;
- ``pass_protein_zscore`` (optional): the sum of per-protein z-scores not in the top
  ``sum_zscore_top_percent`` of the sample. Each protein is standardized across the cells of
  its own sample (not each cell across proteins: that would make every cell's sum zero).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from anndata import AnnData

from anzu.config import ProteinFilterConfig, RnaFilterConfig
from anzu.findings import Finding
from anzu.ids import make_cell_keys

#: Filter columns in the order they are applied and reported.
RNA_FILTERS: tuple[str, ...] = ("pass_rna_counts", "pass_rna_genes", "pass_rna_controls")
PROTEIN_FILTERS: tuple[str, ...] = (
    "pass_protein_measured", "pass_protein_intensity", "pass_protein_zscore",
)  # fmt: skip


@dataclass
class FilterResult:
    """Per-cell QC values and filter results of one sample.

    Parameters
    ----------
    sample_id
        Sample ID.
    cells
        One row per cell: identity, QC values and one boolean column per filter, plus
        ``keep`` (passes every filter).
    summary
        Cells per sample, removed per filter, and kept.
    findings
        Findings of the filters.
    """

    sample_id: str
    cells: pd.DataFrame
    summary: dict = field(default_factory=dict)
    findings: list[Finding] = field(default_factory=list)


def rna_qc(table: AnnData, settings: RnaFilterConfig) -> pd.DataFrame:
    """RNA QC values and filters per cell.

    Parameters
    ----------
    table
        Xenium cell table (genes in ``X``, Xenium's per-cell counts in ``obs``).
    settings
        RNA filter thresholds.

    Returns
    -------
    pandas.DataFrame
        Indexed by cell ID: ``rna_counts`` (gene counts), ``rna_genes`` (genes detected),
        ``control_probe_counts``, ``control_codeword_counts``, ``control_fraction``,
        ``cell_area_um2`` (Xenium's area) and the RNA filter columns.
    """
    x = table.X
    counts = np.asarray(x.sum(axis=1)).ravel()
    genes = np.asarray((x > 0).sum(axis=1)).ravel()
    obs = table.obs
    probe = obs.get("control_probe_counts", pd.Series(0, index=obs.index)).to_numpy(float)
    codeword = obs.get("control_codeword_counts", pd.Series(0, index=obs.index)).to_numpy(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        control_fraction = (probe + codeword) / (counts + probe + codeword)
    frame = pd.DataFrame(
        {
            "rna_counts": counts,
            "rna_genes": genes,
            "control_probe_counts": probe,
            "control_codeword_counts": codeword,
            "control_fraction": control_fraction,
            "cell_area_um2": obs["cell_area"].to_numpy(float) if "cell_area" in obs else np.nan,
        },
        index=pd.Index(obs["cell_id"].astype(str).to_numpy(), name="cell_id"),
    )
    frame["pass_rna_counts"] = frame["rna_counts"] >= settings.min_counts
    frame["pass_rna_genes"] = frame["rna_genes"] >= settings.min_genes
    if settings.max_control_fraction is None:
        frame["pass_rna_controls"] = True
    else:
        frame["pass_rna_controls"] = ~(frame["control_fraction"] > settings.max_control_fraction)
    return frame


def protein_qc(
    means: pd.DataFrame, channels: list[str], settings: ProteinFilterConfig
) -> pd.DataFrame:
    """Protein outlier filters per cell, for one sample.

    Parameters
    ----------
    means
        Whole-cell means of one sample, indexed by cell ID, one column per channel.
    channels
        Channels that enter the total intensity and the z-scores.
    settings
        Protein filter thresholds.

    Returns
    -------
    pandas.DataFrame
        Indexed by cell ID: ``protein_total_intensity``, ``protein_sum_z`` and the protein
        filter columns.
    """
    values = means[channels].to_numpy(float)
    measured = np.isfinite(values).all(axis=1) if channels else np.zeros(len(means), bool)
    # A cell whose mean is exactly zero in every channel (the nuclear channel included) lies in
    # the zero-filled area outside the scanned region, the same "no data" rule the channel check
    # uses. Such cells are identical to one another, which also breaks the neighbor bandwidths of
    # weighted nearest neighbors (WNN) later on, so they count as not measured.
    every = means.select_dtypes("number").to_numpy(float)
    measured &= ~(np.nan_to_num(every) == 0).all(axis=1)
    total = np.where(measured, np.nansum(values, axis=1), np.nan)

    # Per-protein z-scores across the measured cells of this sample, summed per cell.
    v = values[measured]
    with np.errstate(invalid="ignore", divide="ignore"):
        sd = v.std(axis=0)
        z = (v - v.mean(axis=0)) / np.where(sd > 0, sd, np.nan)
    sum_z = np.full(len(means), np.nan)
    sum_z[measured] = np.nansum(z, axis=1)

    frame = pd.DataFrame(
        {"protein_total_intensity": total, "protein_sum_z": sum_z}, index=means.index
    )
    frame["pass_protein_measured"] = measured
    ok = measured.copy()
    if measured.any():
        lo, hi = np.percentile(
            total[measured],
            [settings.bottom_intensity_percent, 100 - settings.top_intensity_percent],
        )
        # Keep the boundaries themselves only when no cells are to be cut on that side.
        above = total > hi if settings.top_intensity_percent > 0 else np.zeros_like(ok)
        below = total < lo if settings.bottom_intensity_percent > 0 else np.zeros_like(ok)
        ok = measured & ~above & ~below
    frame["pass_protein_intensity"] = ok
    if settings.sum_zscore_top_percent is None or not measured.any():
        frame["pass_protein_zscore"] = measured
    else:
        cut = np.percentile(sum_z[measured], 100 - settings.sum_zscore_top_percent)
        frame["pass_protein_zscore"] = measured & ~(sum_z > cut)
    return frame


def apply_filters(
    sample_id: str,
    table: AnnData | None,
    means: pd.DataFrame | None,
    channels: list[str],
    rna_settings: RnaFilterConfig,
    protein_settings: ProteinFilterConfig,
    has_protein: bool = True,
    cell_area_um2: pd.Series | None = None,
) -> FilterResult:
    """Compute every QC value and filter for the cells of one sample.

    Parameters
    ----------
    sample_id
        Sample ID.
    table
        Xenium cell table, or None for a sample without transcriptomics.
    means
        Whole-cell protein means of this sample indexed by cell ID (None if the
        quantification has not been run; protein filters are then skipped).
    channels
        Channels for the protein filters.
    rna_settings, protein_settings
        Filter thresholds.
    has_protein
        Whether the sample has a protein image. Without one the protein filters do not
        apply, so ``keep`` uses the RNA filters only (a cell must pass the filters
        of every modality its own sample has) and no warning is given.
    cell_area_um2
        Area of every cell's outline in µm², indexed by cell ID. Needed without ``table``: it
        then names the cells.

    Returns
    -------
    FilterResult
        Per-cell table, summary and findings.
    """
    if table is not None:
        cells = rna_qc(table, rna_settings)
    else:
        cells = pd.DataFrame(
            {"cell_area_um2": cell_area_um2.to_numpy(float)},
            index=pd.Index(cell_area_um2.index.astype(str), name="cell_id"),
        )
    findings: list[Finding] = []
    if means is not None:
        protein = protein_qc(means, channels, protein_settings)
        cells = cells.join(protein, how="left")
        for column in PROTEIN_FILTERS:
            cells[column] = cells[column].fillna(False).astype(bool)
    elif has_protein:
        findings.append(
            Finding(
                "warn",
                "filters",
                "no quantification found; protein filters skipped (run anzu quantify)",
                sample_id,
            )
        )
    filters = [c for c in (*RNA_FILTERS, *PROTEIN_FILTERS) if c in cells]
    cells["keep"] = cells[filters].all(axis=1)
    cells = cells.reset_index()
    cells.insert(0, "sample_id", sample_id)
    cells.insert(0, "cell_key", make_cell_keys(sample_id, cells["cell_id"]))

    n = len(cells)
    removed = {c: int((~cells[c]).sum()) for c in filters}
    # Removed only by this filter: shows how much each filter adds on top of the others.
    only = {
        c: int((~cells[c] & cells[[o for o in filters if o != c]].all(axis=1)).sum())
        for c in filters
    }
    kept = int(cells["keep"].sum())
    summary = {"n_cells": n, "n_kept": kept, "removed": removed, "removed_only_by": only}
    for c in filters:
        findings.append(
            Finding(
                "info",
                "filters",
                f"{c}: removes {removed[c]:,} of {n:,} cells "
                f"({removed[c] / n:.1%}; {only[c]:,} by this filter alone)",
                sample_id,
            )
        )
    findings.append(
        Finding(
            "pass" if kept else "fail",
            "filters",
            f"{kept:,} of {n:,} cells ({kept / n:.1%}) pass every filter",
            sample_id,
        )
    )
    return FilterResult(sample_id, cells, summary, findings)
